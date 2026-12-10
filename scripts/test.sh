#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
DEPS_DIR="${LIVING_MEMORY_DEPS_DIR:-${ROOT_DIR}/.cache/python-deps}"

# The suite owns its temporary root. Postsession receipts reject absolute paths
# longer than the privacy guard allows, and host runtimes export TMPDIR values
# far past that bound, so inherit neither the length nor the cleanup contract.
TEST_TMP_ROOT="$(mktemp -d /tmp/lm-check.XXXXXXXX)"
declare -A ACTIVE_PIDS=()
CLEANING_UP=0

_descendants_of_active() {
    local roots="" pid
    for pid in "${!ACTIVE_PIDS[@]}"; do
        roots="${roots:+${roots},}${pid}"
    done
    [[ -n "${roots}" ]] || return 0
    ps -eo pid=,ppid= 2>/dev/null | awk -v roots="${roots}" '
        BEGIN {
            n = split(roots, arr, ",")
            for (i = 1; i <= n; i++) want[arr[i]] = 1
        }
        { ppid[$1] = $2; pids[++cnt] = $1 }
        END {
            changed = 1
            while (changed) {
                changed = 0
                for (i = 1; i <= cnt; i++) {
                    p = pids[i]
                    if (!(p in want) && (ppid[p] in want)) {
                        want[p] = 1
                        changed = 1
                    }
                }
            }
            for (p in want) print p
        }
    '
}

_terminate_children() {
    local pid deadline alive
    local -a targets=()
    if (( ${#ACTIVE_PIDS[@]} == 0 )); then
        return 0
    fi
    mapfile -t targets < <(_descendants_of_active)
    for pid in "${targets[@]}"; do
        kill -TERM -- "${pid}" 2>/dev/null || true
    done
    deadline=$(( SECONDS + 3 ))
    while (( SECONDS < deadline )); do
        alive=0
        for pid in "${targets[@]}"; do
            if kill -0 -- "${pid}" 2>/dev/null; then
                alive=1
                break
            fi
        done
        (( alive == 0 )) && break
        sleep 0.1
    done
    mapfile -t targets < <(_descendants_of_active)
    for pid in "${targets[@]}"; do
        kill -KILL -- "${pid}" 2>/dev/null || true
    done
    for pid in "${!ACTIVE_PIDS[@]}"; do
        wait -- "${pid}" 2>/dev/null || true
    done
    ACTIVE_PIDS=()
}

_cleanup() {
    (( CLEANING_UP )) && return 0
    CLEANING_UP=1
    _terminate_children
    rm -rf -- "${TEST_TMP_ROOT}" 2>/dev/null || true
}
trap _cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
export TMPDIR="${TEST_TMP_ROOT}"

"${SCRIPT_DIR}/setup-python.sh"

export PYTHONPATH="${ROOT_DIR}/src:${DEPS_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

# Default to the lightweight hash embedding backend so the suite does not load
# torch/sentence-transformers — that real-model load makes the full suite
# exceed the merge gate's test timeout. Tests that exercise the real model path
# clear this var themselves. Override by exporting it explicitly.
export LIVING_MEMORY_EMBEDDING_BACKEND="${LIVING_MEMORY_EMBEDDING_BACKEND:-hash}"

_resolve_jobs() {
    if [[ -n "${LM_TEST_JOBS:-}" ]]; then
        if [[ ! "${LM_TEST_JOBS}" =~ ^[1-9][0-9]*$ ]]; then
            echo "LM_TEST_JOBS must be a positive integer, got: ${LM_TEST_JOBS}" >&2
            exit 2
        fi
        printf '%s\n' "${LM_TEST_JOBS}"
        return 0
    fi
    local cores jobs
    cores="$(nproc 2>/dev/null || echo 4)"
    if (( cores <= 1 )); then
        jobs=1
    else
        jobs=$(( cores / 2 ))
        (( jobs < 2 )) && jobs=2
        (( jobs > 8 )) && jobs=8
    fi
    printf '%s\n' "${jobs}"
}

# Only allow pure output/formatting flags in sharded mode. Any explicit test
# path/nodeid, selector, debugger, fail-fast, cache, plugin, or unknown option
# passes straight through to a single pytest invocation unchanged.
SHARD_USER_ARGS=()
SHARD_HAS_VERBOSE=0
SHARD_HAS_REPORTCHARS=0

_parse_shardable_args() {
    SHARD_USER_ARGS=()
    SHARD_HAS_VERBOSE=0
    SHARD_HAS_REPORTCHARS=0
    local arg next
    while (( $# > 0 )); do
        arg="$1"
        shift
        case "${arg}" in
            -q|--quiet)
                ;;
            -v|-vv|-vvv|--verbose)
                SHARD_HAS_VERBOSE=1
                SHARD_USER_ARGS+=("${arg}")
                ;;
            --no-header|--disable-warnings|--disable-pytest-warnings)
                SHARD_USER_ARGS+=("${arg}")
                ;;
            --tb=auto|--tb=long|--tb=short|--tb=line|--tb=native|--tb=no)
                SHARD_USER_ARGS+=("${arg}")
                ;;
            --tb)
                (( $# > 0 )) || return 1
                next="$1"
                shift
                case "${next}" in
                    auto|long|short|line|native|no) SHARD_USER_ARGS+=(--tb "${next}") ;;
                    *) return 1 ;;
                esac
                ;;
            --color=yes|--color=no|--color=auto)
                SHARD_USER_ARGS+=("${arg}")
                ;;
            --color)
                (( $# > 0 )) || return 1
                next="$1"
                shift
                case "${next}" in
                    yes|no|auto) SHARD_USER_ARGS+=(--color "${next}") ;;
                    *) return 1 ;;
                esac
                ;;
            --show-capture=no|--show-capture=stdout|--show-capture=stderr|--show-capture=log|--show-capture=all)
                SHARD_USER_ARGS+=("${arg}")
                ;;
            --show-capture)
                (( $# > 0 )) || return 1
                next="$1"
                shift
                case "${next}" in
                    no|stdout|stderr|log|all) SHARD_USER_ARGS+=(--show-capture "${next}") ;;
                    *) return 1 ;;
                esac
                ;;
            -r?*)
                if [[ "${arg}" =~ ^-r[a-zA-Z]+$ ]]; then
                    SHARD_HAS_REPORTCHARS=1
                    SHARD_USER_ARGS+=("${arg}")
                else
                    return 1
                fi
                ;;
            -r)
                (( $# > 0 )) || return 1
                next="$1"
                shift
                if [[ "${next}" =~ ^[a-zA-Z]+$ ]]; then
                    SHARD_HAS_REPORTCHARS=1
                    SHARD_USER_ARGS+=(-r "${next}")
                else
                    return 1
                fi
                ;;
            -W?*)
                SHARD_USER_ARGS+=("${arg}")
                ;;
            -W)
                (( $# > 0 )) || return 1
                SHARD_USER_ARGS+=(-W "$1")
                shift
                ;;
            *)
                return 1
                ;;
        esac
    done
    return 0
}

JOBS="$(_resolve_jobs)"

if (( JOBS <= 1 )) \
    || [[ ! -d "${ROOT_DIR}/tests" ]] \
    || [[ "$(pwd -P)" != "$(cd "${ROOT_DIR}" && pwd -P)" ]] \
    || ! _parse_shardable_args "$@"; then
    "${PYTHON_BIN}" -m pytest "$@"
    exit $?
fi

# Collect all node IDs once. pyproject.toml sets addopts="-q", so override
# addopts when collecting; otherwise adding -q becomes -qq (file counts only).
collect_start=$SECONDS
collect_log="${TEST_TMP_ROOT}/collect.log"
ids_file="${TEST_TMP_ROOT}/ids.txt"
"${PYTHON_BIN}" -m pytest -p no:cacheprovider -o addopts= --co -q </dev/null >"${collect_log}" 2>&1 &
collect_pid=$!
ACTIVE_PIDS["${collect_pid}"]=1
collect_rc=0
wait -- "${collect_pid}" || collect_rc=$?
unset "ACTIVE_PIDS[${collect_pid}]"
collect_sec=$(( SECONDS - collect_start ))

if (( collect_rc != 0 )); then
    cat "${collect_log}"
    exit "${collect_rc}"
fi

grep -E '^[^[:space:]]+\.py::' "${collect_log}" >"${ids_file}" || true
total_ids="$(wc -l < "${ids_file}")"
if (( total_ids == 0 )); then
    cat "${collect_log}"
    exit 1
fi
if (( total_ids == 1 )); then
    "${PYTHON_BIN}" -m pytest "$@"
    exit $?
fi

# Group tests by file when enough files exist so module/session-scoped fixtures
# (including real-encoder subprocess fixtures) run once instead of once per shard,
# while balancing file groups largest-first across shards.
shards="$(
    "${PYTHON_BIN}" - "${ids_file}" "${TEST_TMP_ROOT}" "${JOBS}" <<'PY'
from collections import OrderedDict
import pathlib
import sys

ids_path, out_dir, jobs_s = sys.argv[1], sys.argv[2], sys.argv[3]
jobs = int(jobs_s)
ids = [line for line in pathlib.Path(ids_path).read_text(encoding="utf-8").splitlines() if line]
by_file: OrderedDict[str, list[str]] = OrderedDict()
for nodeid in ids:
    by_file.setdefault(nodeid.split("::", 1)[0], []).append(nodeid)

if len(by_file) >= jobs:
    shards_n = min(jobs * 2, len(by_file))
    buckets: list[list[str]] = [[] for _ in range(shards_n)]
    loads = [0] * shards_n
    for _fname, group in sorted(by_file.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        idx = min(range(shards_n), key=lambda i: (loads[i], i))
        buckets[idx].extend(group)
        loads[idx] += len(group)
else:
    shards_n = min(jobs * 2, len(ids))
    buckets = [[] for _ in range(shards_n)]
    for pos, nodeid in enumerate(ids):
        buckets[pos % shards_n].append(nodeid)

out = pathlib.Path(out_dir)
for i, bucket in enumerate(buckets):
    (out / f"shard{i}").write_text("\n".join(bucket) + "\n", encoding="utf-8")
print(shards_n)
PY
)"

shard_pytest_args=(-p no:cacheprovider -o addopts=)
if (( ! SHARD_HAS_VERBOSE )); then
    shard_pytest_args+=(-q)
fi
if (( ! SHARD_HAS_REPORTCHARS )); then
    shard_pytest_args+=(-rfEX)
fi
if (( ${#SHARD_USER_ARGS[@]} > 0 )); then
    shard_pytest_args+=("${SHARD_USER_ARGS[@]}")
fi

# Cap BLAS/OpenMP thread pools per worker so parallel shards do not oversubscribe CPU cores.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"

echo "pytest: ${total_ids} tests, ${shards} shards, ${JOBS} workers (collected in ${collect_sec}s)"

run_start=$SECONDS
declare -A PID_TO_SHARD=()
declare -a SHARD_RCS=()

_reap_one() {
    local done_pid="" shard_rc=0 idx
    wait -n -p done_pid || shard_rc=$?
    if [[ -n "${done_pid}" ]]; then
        idx="${PID_TO_SHARD[${done_pid}]}"
        SHARD_RCS["${idx}"]="${shard_rc}"
        unset "ACTIVE_PIDS[${done_pid}]"
        unset "PID_TO_SHARD[${done_pid}]"
    fi
}

for (( i = 0; i < shards; i++ )); do
    while (( ${#ACTIVE_PIDS[@]} >= JOBS )); do
        _reap_one
    done
    shard_tmp="${TEST_TMP_ROOT}/s${i}"
    mkdir -p "${shard_tmp}"
    env TMPDIR="${shard_tmp}" \
        "${PYTHON_BIN}" -m pytest "${shard_pytest_args[@]}" "@${TEST_TMP_ROOT}/shard${i}" \
        </dev/null >"${TEST_TMP_ROOT}/log${i}" 2>&1 &
    pid=$!
    ACTIVE_PIDS["${pid}"]=1
    PID_TO_SHARD["${pid}"]="${i}"
done

while (( ${#ACTIVE_PIDS[@]} > 0 )); do
    _reap_one
done

elapsed=$(( SECONDS - run_start ))
total_elapsed=$(( SECONDS - collect_start ))

rc=0
failed_ids=()
for (( i = 0; i < shards; i++ )); do
    shard_rc="${SHARD_RCS[${i}]:-1}"
    if (( shard_rc == 0 )); then
        continue
    fi
    (( rc == 0 )) && rc="${shard_rc}"
    echo "--- pytest shard ${i}/${shards} FAILED (rc=${shard_rc}) ---"
    cat "${TEST_TMP_ROOT}/log${i}"
    before_failed="${#failed_ids[@]}"
    mapfile -t -O "${before_failed}" failed_ids < <(
        sed -E 's/\x1b\[[0-9;]*[[:alpha:]]//g' "${TEST_TMP_ROOT}/log${i}" \
            | awk '/^(FAILED|ERROR|XPASS)[[:space:]]+/ { sub(/^(FAILED|ERROR|XPASS)[[:space:]]+/, ""); sub(/[[:space:]]+-[[:space:]].*$/, ""); print }'
    )
    if (( ${#failed_ids[@]} == before_failed )); then
        failed_ids+=("shard-${i} (rc=${shard_rc})")
    fi
done

summary="$(
    for (( i = 0; i < shards; i++ )); do
        sed -E 's/\x1b\[[0-9;]*[[:alpha:]]//g' "${TEST_TMP_ROOT}/log${i}" \
            | tail -n 10 \
            | grep -E '[0-9]+(\.[0-9]+)?s( \([0-9:]+\))?( =+)?$' \
            | tail -n 1 || true
    done \
        | { grep -oE '[0-9]+ (passed|failed|skipped|errors?|xfailed|xpassed)' || true; } \
        | awk '
            {
                key = ($2 == "error") ? "errors" : $2
                totals[key] += $1
            }
            END {
                order[1] = "passed"
                order[2] = "failed"
                order[3] = "skipped"
                order[4] = "errors"
                order[5] = "xfailed"
                order[6] = "xpassed"
                sep = ""
                for (i = 1; i <= 6; i++) {
                    k = order[i]
                    if (totals[k] > 0) {
                        printf "%s%d %s", sep, totals[k], k
                        sep = ", "
                    }
                }
            }
        '
)"

if [[ -n "${summary}" ]]; then
    echo "pytest: ${summary} in ${total_elapsed}s (run ${elapsed}s, collect ${collect_sec}s; ${shards} shards, ${JOBS} workers)"
else
    echo "pytest: completed in ${total_elapsed}s (run ${elapsed}s, collect ${collect_sec}s; ${shards} shards, ${JOBS} workers)"
fi

if (( rc != 0 && ${#failed_ids[@]} > 0 )); then
    echo "pytest FAILED:"
    printf '  %s\n' "${failed_ids[@]}" | sort -u
fi

exit "${rc}"
