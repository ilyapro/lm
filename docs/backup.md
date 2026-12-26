# Living Memory S3 backup

The existing ae loop goal `daily-living-memory-backup` is the sole owner of real
uploads and external reconciliation. Its schedule is 03:00 Asia/Novosibirsk,
stored in `~/p/ae/projects/ae/state/goals/daily-living-memory-backup/loop_schedule`.
The ordinary command, with no arguments, is:

```sh
python3 /home/sfx/p/lm/scripts/backup_living_memory_s3.py
```

The command owns snapshot creation, replacement, verification and remote
cleanup under `~/.local/state/living-memory-backup/backup.lock`. Invoke the
command directly: no generated wrapper, imported `run()`, second lock owner or
post-success remote verification is required. A verified FINAL is not replaced
again merely because a later cleanup/listing failed.

Credentials live only in `~/.config/living-memory/s3cmd-backup.conf` (mode 0600).
The bucket and configuration must already exist. Admission checks require the
bucket's private owner-only ACL, no bucket policy, disabled versioning, and an
inventory containing only FINAL (or no objects for the first backup), with no
incomplete multipart uploads. Unknown objects, unavailable bucket metadata and
failed listings block admission; they are never permission to delete, overwrite
or repeat an unknown upload. All created objects use `--acl-private`, and
downloaded objects' privacy is checked. The existing FINAL needs no readable
metadata or content: it is not inspected before replacement.

Metadata reads use the installed s3cmd Python transport directly, in a bounded
subprocess, instead of parsing `s3cmd info` display text. Versioning admission
requires HTTP 200 with an empty `VersioningConfiguration`; enabled, suspended,
denied, malformed and unavailable responses block backup. Only HTTP 404 with
`NoSuchBucketPolicy` confirms no policy. Every privacy check still requires
exactly the owner's `sfx: FULL_CONTROL` grant, with its canonical ID matching
the ACL owner, and its own bucket-policy read.

Download verification checks ACL/policy and verifies the bytes directly; no
HEAD metadata is used. The command does not query requester-pays, ownership
controls, public-access-block, lifecycle or CORS. Location discovery needed by
signing and endpoint redirects remain in s3cmd's transport. With a configured
region and no redirects, the ordinary replacement path uses seven metadata
reads: one versioning, three ACL and three policy checks.

The script snapshots the live SQLite database through the SQLite backup API with
a read-only source connection. It neither replaces the working database nor
stops Living Memory. It checks snapshot integrity and compresses it with gzip.
It never copies, downloads or verifies an older backup: the fresh local snapshot
is the source for every attempt and can simply be uploaded again after failure.

The new snapshot is uploaded to `.incoming.sqlite3.gz`, downloaded, checked for
both archive and SQLite SHA-256, and checked with `integrity_check`. Only then
is it copied privately to `s3://lm-private-backup-sfx/global.sqlite3.gz` (FINAL).
The same checks, including privacy and an actual download, verify FINAL. If
replacement or final verification fails, the checked staging object remains for
the next scheduled attempt; no old version is restored.

`status.json` in the state directory is private and atomically persisted, with
file and directory fsync. It retains `last_success`, SQLite `sha256`, `bytes`,
archive `archive_sha256`, `last_attempt`, `last_error`, and the current `result`.
The prior success is historical: after a failed or unknown replacement it does
not by itself identify the current remote bytes. Read `result`, `cleanup`, and
any retained `transaction` together.

A verified FINAL is recorded **before** cleanup. Remote cleanup deletes staging,
lists multipart uploads once, aborts only uploads for this operation's staging
key and checks the remaining object inventory. Completion requires exactly FINAL
after success. The command does not repeat its multipart or FINAL verification
after completion. A cleanup read failure preserves the verified result and does
not claim that cleanup completed.

| Exit | Meaning |
| --- | --- |
| `0` | FINAL verified and remote cleanup complete. This can also complete cleanup of an earlier verified attempt; check `last_success`. |
| `1` | No new verified result or admission/lock failure. After replacement, checked staging remains for a later attempt. A busy lock leaves status unchanged. |
| `2` | FINAL verified; cleanup unverified. Success/checksums remain valid facts of this attempt. |
| `3` | UNKNOWN mutation or interrupted/unresolved transaction. If `result=verified`, only cleanup is unresolved; the verified result remains recorded. |

Before each remote mutation, the script persists `transaction.pending` with its
operation and target (and upload ID for an abort). It clears that intent only
with a confirmed response or successful reconciliation on a later scheduled
invocation. Transport errors, timeouts and crashes can leave an applied effect
with no confirmed response. Failed mutations retain the intent and copies.
General mutation retries in s3cmd remain disabled.

TCP connection and TLS establishment use a 15-second socket timeout, preserving
any shorter configured timeout. After connection setup the original socket
timeout is restored for transfers. DNS and the complete child process remain
bounded by the operation's outer deadline. Before sending a mutation request,
failed connection setup can make eight attempts with pauses of 3, 9, 27, 81,
243, 729 and 2187 seconds. Read retries own their connection failures, so these budgets do not
multiply. Responses lost after a request was sent require reconciliation.

Metadata, object/multipart listings and verification downloads make at most eight
attempts on recognized transient network failures or HTTP 408, 429, 500, 502,
503 and 504. The same powers-of-three pauses apply. Each attempt
starts a fresh subprocess and connection; a partial verification download is
removed before retrying into its private temporary file. Access denials,
unclassified failures, invalid responses, privacy and checksum failures are not
retried. The final failure retains its typed transport diagnostic.

Each metadata/listing attempt has a 120-second limit; each download has a
3600-second limit. Thus an exhausted metadata/listing read can take up to
4239 seconds including pauses. Uploads, copies, deletes and multipart aborts
are never replayed by this read-retry policy; their pending effects go through
the scheduled recovery checks. Child limits for uploads/copies are 7089 seconds
and for deletes/aborts 3609 seconds: the ordinary deadline plus 3279 seconds of
backoff and seven extra TCP/TLS setup attempts of up to 30 seconds each. This
reserves one complete retry budget; repeated failures across several parts can
still exhaust the whole-command deadline and leave pending recovery work.

Within a staging multipart upload, each part can make eight attempts on the same
recognized transient failures, with the same powers-of-three pauses. The part owns its
connection retry budget. Failed connections are closed before another attempt.
The child retains that part's immutable bytes in memory (normally 15 MiB, at most
64 MiB) and retries the same upload ID and part number. The existing s3cmd
uploader still signs requests, checks responses and assembles the completed
upload. [S3 UploadPart semantics](https://docs.aws.amazon.com/AmazonS3/latest/userguide/mpuoverview.html)
replace an existing part with the same number; an accepted part whose reply was
lost therefore receives identical bytes. Later parts use a zero-based private
buffer, preserving the original part's data despite its offset in the archive.

This part retry never starts another multipart upload, repeats completion,
copies FINAL or resumes an old upload using a newly generated snapshot. Small
single-request uploads and multipart initiation/completion retain pending-state
reconciliation after uncertain responses. Exhausting the part attempts or the
whole-transfer deadline also leaves pending state for scheduled recovery.

Transport failures add `transport` to the `last_error`, `cleanup_error` or
`recovery_error` record. The human-readable `message` includes the same safe
cause. `transport.operation` identifies the command (or `metadata` check),
`exit_code` is present when the child exited, and `chain` contains at most eight
exception entries, outermost first. Each entry contains only a local `class`
(at most 64 ASCII identifier characters), optional signed 32-bit integer `errno`
and optional integer HTTP `status` (100–599). For example:

```json
{"operation":"put","exit_code":2,"chain":[{"class":"S3UploadError"},{"class":"TimeoutError","errno":110}]}
```

The installed s3cmd CLI runs inside the existing bounded subprocess. Observers
on its request/upload/multipart/download methods retain the escaping exception
chain before CLI error handling discards it. Signing and redirects stay in
s3cmd; the child adds only bounded connection and staging-part retries.
A separate private descriptor carries only this typed
data; raw stderr, exception messages/arguments, URIs, headers, bodies,
configuration and credentials are never included in the diagnostic. The parent
validates its shape and bounds before recording it.

An empty `chain` and `cause unavailable` mean no valid diagnostic was received;
exit 2 alone never establishes a timeout. A root class alone establishes no
underlying cause: s3cmd can erase the HTTP status when replacing a transfer's
503 error. Available `__cause__` takes precedence over `__context__`, including
context suppressed from displayed tracebacks. Cycles and chains beyond eight
entries stop collection. `TimeoutExpired` identifies the whole-subprocess
deadline; `TimeoutError` identifies an observed library exception. Neither
localizes a network/server phase or diagnoses an earlier attempt. Typed causes
classify transient read failures; they never authorize mutation replay or
establish a fresh backup.

The next ordinary invocation reconciles an interrupted operation under the same
lock. It checks bucket privacy/versioning, object inventory and multipart uploads
before changing anything. Only FINAL and the staging key are admitted. Recovery
never reads the old FINAL.

If complete staging exists, recovery verifies its privacy, hashes and SQLite
integrity, copies it to FINAL and verifies FINAL before committing success. If
staging is absent, recovery aborts the currently listed staging uploads, cleans
up and takes one fresh snapshot in the same scheduled invocation. It never
resumes old multipart parts using bytes from a different snapshot.

A committed verified result resumes only cleanup, preserving its success time.
For interrupted deletes or aborts, fresh inventory establishes what remains; an
already absent target is not deleted or aborted again. Cleanup without a pending
mutation uses its durable checkpoints without downloading FINAL again. After
cleanup of an unsuccessful attempt, the invocation proceeds with a fresh backup.

Reads that exhaust their retry budget defer recovery until the next scheduled
invocation and record `recovery_error`. Mismatched staging contents, foreign
objects or uploads, and unreadable or unrecognized state preserve the retained
copies and require investigation. There is no separate recovery poller or
controller, and no manual status reset is needed for a reconciled timeout.

The standalone script requires no LM service reload. Its offline regression is
private source alongside the script:

```sh
scripts/test.sh scripts/test_backup_living_memory_s3.py
```

It executes the real `__main__`/lock/status path with disposable SQLite files and
fake S3 transport. It forbids network and non-fixture SQLite access and uses no
production credentials. Metadata scenarios pass raw HTTP responses through the
installed s3cmd request/signing/error handling, including rejected 403/5xx and
malformed responses, confirmed absence, redirects and region discovery.
Transfer scenarios execute the installed CLI and upload/multipart/download/
request exception paths with fake HTTP, distinguishing timeout, connection,
HTTP and unavailable causes. A socket-forbidden real subprocess checks the
diagnostic descriptor. Sensitive fixture messages stay out of status and
reported output. Scheduled recovery scenarios cover applied and unapplied
mutations, partial uploads, repeated interruptions, unavailable evidence and
verified-result preservation. Success scenarios forbid reads of the previous
FINAL. Read-retry cases verify the eight-attempt
budget, powers-of-three pauses, partial download removal and permanent-error refusal.
Multipart cases exercise the installed uploader's connection/send/response
failures, immutable bytes, repeated part identity and exhausted attempts;
unknown initiation/completion/copy/delete requests are not replayed. The tests
need the installed `S3` Python package, as do the
transport subprocesses.
This proves local semantics; the existing loop confirms
fresh real backup bytes during its next ordinary work.

To recover after losing local data, stop the Living Memory service on the
replacement host, download `global.sqlite3.gz` from the bucket using the private
S3 configuration, unpack it, check the SQLite file's SHA-256 against a verified
matching record in `status.json` if available, run `PRAGMA integrity_check`, and
place it at `~/.local/share/living-memory/global.sqlite3` with the service user's
ownership. Remove any old `global.sqlite3-wal` and
`global.sqlite3-shm` on the replacement host before starting the service. Never
copy WAL files from an unrelated DB.
