"""Exercise the delivery observer against an isolated HTTP MCP service."""

from __future__ import annotations

import hashlib
import json
import modulefinder
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import pytest

from living_memory.server import create_mcp_server


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/observe_live_task_recall.py"
DEPS_DIR = Path(
    os.environ.get("LIVING_MEMORY_DEPS_DIR") or ROOT / ".cache" / "python-deps"
)
PRIVATE_QUERY = "alabaster-queue-73921"


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _isolated_env(source: Path) -> dict[str, str]:
    """Put the selected code root first without dropping the dependency target.

    The service and observer are real child interpreters: replacing PYTHONPATH
    with the code root alone hides fastmcp/pydantic from the checkout cache.
    """

    env = os.environ.copy()
    root_src = (ROOT / "src").resolve()
    parts = [str(source.resolve())]
    inherited = [
        part for part in env.get("PYTHONPATH", "").split(os.pathsep)
        if part and Path(part).resolve() != root_src and part not in parts
    ]
    parts.extend(inherited)
    if DEPS_DIR.is_dir():
        env.setdefault("LIVING_MEMORY_DEPS_DIR", str(DEPS_DIR))
        if str(DEPS_DIR) not in parts:
            parts.append(str(DEPS_DIR))
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
        cwd=repo, text=True,
    ).strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


def _init_source_repo(repo: Path, source_root: Path = ROOT) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    shutil.copytree(
        source_root / "src/living_memory",
        repo / "src/living_memory",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copyfile(source_root / "pyproject.toml", repo / "pyproject.toml")
    return repo


def _different_server_source(serving: str) -> str:
    other = serving.replace(
        "return bool(expected) and secrets.compare_digest(",
        "return (bool(expected) is True) and secrets.compare_digest(",
    )
    assert other != serving
    return other


def _wait_for_process_clock_past(repo: Path) -> None:
    """Wait until new /proc start timestamps strictly exceed snapshot file times.

    /proc/stat btime is floored to whole seconds while file mtime/ctime use the
    wall clock, so a child spawned right after copying sources can otherwise
    appear older than the files it loads.
    """

    paths = [repo / "pyproject.toml", *(repo / "src/living_memory").rglob("*.py")]
    newest_ns = max(
        max(stat.st_mtime_ns, stat.st_ctime_ns)
        for stat in (path.stat() for path in paths)
    )
    boot_seconds = next(
        int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
        if line.startswith("btime ")
    )
    ticks_per_sec = os.sysconf("SC_CLK_TCK")
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        clock_ns = boot_seconds * 1_000_000_000 + (
            (int(uptime * ticks_per_sec) - 1) * 1_000_000_000 // ticks_per_sec
        )
        if clock_ns > newest_ns:
            return
        remaining = (newest_ns - clock_ns) / 1_000_000_000
        time.sleep(min(max(remaining, 0.01), 0.1))
    raise AssertionError("process start clock did not advance past snapshot timestamps")


@pytest.fixture(scope="module")
def published_repo(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path | str]:
    """Own one isolated Git publication of the working sources under test."""

    repo = _init_source_repo(tmp_path_factory.mktemp("published-repo"))
    commit = _commit(repo, "published snapshot")
    _wait_for_process_clock_past(repo)
    return {"root": repo, "commit": commit}


@pytest.fixture
def isolated_reader(tmp_path: Path, request, monkeypatch, published_repo: dict[str, Path | str]):
    pytest.importorskip("fastmcp")
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_BACKEND", "hash")
    database = tmp_path / "isolated.sqlite3"
    mcp = create_mcp_server(database)
    node = mcp.memory_store.append_trace(
        "The integrated release comparison includes the accepted queue outcome.",
        {"scope": "project:test", "task": PRIVATE_QUERY, "agent": "fixture"},
    )
    mcp.memory_store.close()
    port = _port()
    repo_root = Path(published_repo["root"])
    source = repo_root / "src"
    if getattr(request, "param", None) == "changed-functions":
        source = tmp_path / "changed-src"
        shutil.copytree(
            repo_root / "src/living_memory",
            source / "living_memory",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        server = source / "living_memory/server.py"
        server.write_text(_different_server_source(server.read_text()))
    env = _isolated_env(source)
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "hash"
    env["LM_AUTH_TOKEN"] = "isolated-delivery-fixture-token"
    command = [sys.executable, "-m", "living_memory.server"]
    if getattr(request, "param", None) == "interned-functions":
        # The candidate verifier starts its own interpreter from the same
        # published sources. Give only the service a different, benign
        # string representation before its loaded-code snapshot is taken.
        bootstrap = (
            "import marshal, sys\n"
            "from types import CodeType\n"
            "from living_memory import embeddings\n"
            "from living_memory.server import main\n"
            "def rewrite_value(item, interned):\n"
            "    if isinstance(item, CodeType):\n"
            "        return item.replace(co_consts=tuple(\n"
            "            rewrite_value(value, interned) for value in item.co_consts))\n"
            "    if isinstance(item, tuple):\n"
            "        return tuple(rewrite_value(value, interned) for value in item)\n"
            "    if isinstance(item, str):\n"
            "        return sys.intern(item) if interned else item.encode().decode()\n"
            "    return item\n"
            "original = embeddings._looks_like_path.__code__\n"
            "original_bytes = marshal.dumps(original)\n"
            "interned = rewrite_value(original, True)\n"
            "plain = rewrite_value(original, False)\n"
            "replacement = interned if marshal.dumps(interned) != original_bytes else plain\n"
            "assert marshal.dumps(replacement) != original_bytes\n"
            "embeddings._looks_like_path.__code__ = replacement\n"
            "raise SystemExit(main())\n"
        )
        command = [sys.executable, "-c", bootstrap]
    command.extend(["--db", str(database), "--transport", "http",
                    "--host", "127.0.0.1", "--port", str(port)])
    with (tmp_path / "service.log").open("wb") as log:
        process = subprocess.Popen(
            command, cwd=tmp_path, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            health = None
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                        health = json.load(response)
                    break
                except OSError:
                    time.sleep(0.1)
            assert health is not None, "isolated service did not start"
            yield {
                "port": port,
                "health": health,
                "node_id": node.id,
                "env": env,
                "repo": repo_root,
                "commit": str(published_repo["commit"]),
            }
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)


def _invoke(reader: dict, cases_file: Path, output: Path, *, stale: bool = False,
            native: bool = False, commit: str | None = None,
            scope: str | None = None):
    health = reader["health"]
    command = [
        sys.executable, str(SCRIPT), "--port", str(reader["port"]),
        "--cases-file", str(cases_file), "--output", str(output),
        "--prior-boot-id", health["boot_id"] if stale else "previous-boot",
        "--prior-digest", health["code_identity"]["digest"] if stale else "0" * 64,
        "--prior-scheme", health["code_identity"]["scheme"],
        "--env-file", str(cases_file.parent / "absent-env"),
    ]
    if scope is not None:
        command.extend(["--scope", scope])
    if native:
        command.extend([
            "--native-completion", "--installed-root", str(reader["repo"]),
            "--published-commit", commit or reader["commit"],
            "--loaded-path", "src/living_memory/storage.py",
        ])
    return subprocess.run(command, env=reader["env"], text=True, capture_output=True, timeout=90)


def test_fresh_read_only_observation_has_no_private_values(
    isolated_reader: dict, tmp_path: Path
) -> None:
    cases_file = tmp_path / "private-cases.json"
    cases_file.write_text(json.dumps({"queries": [
        {"query": PRIVATE_QUERY, "expected_node_id": isolated_reader["node_id"]},
        {"query": PRIVATE_QUERY + " integrated release comparison",
         "expected_node_id": isolated_reader["node_id"]},
    ]}))
    output = tmp_path / "receipt.json"
    result = _invoke(isolated_reader, cases_file, output, scope="project:test")
    assert result.returncode == 0, result.stderr
    receipt = json.loads(output.read_text())
    assert receipt["ok"] is True
    assert receipt["boot_id"] == isolated_reader["health"]["boot_id"]
    assert receipt["code_identity"] == isolated_reader["health"]["code_identity"]
    assert receipt["unscoped_recall"] is False
    assert all(case["found"] and case["rank"] <= 6 for case in receipt["cases"])
    emitted = result.stdout + result.stderr + output.read_text()
    assert PRIVATE_QUERY not in emitted
    assert isolated_reader["node_id"] not in emitted


def test_stale_reader_and_failed_case_are_safe(
    isolated_reader: dict, tmp_path: Path
) -> None:
    cases_file = tmp_path / "private-cases.json"
    cases_file.write_text(json.dumps({"queries": [
        {"query": PRIVATE_QUERY, "expected_node_id": isolated_reader["node_id"]},
    ]}))
    output = tmp_path / "receipt.json"
    stale = _invoke(isolated_reader, cases_file, output, stale=True)
    assert stale.returncode == 2
    assert not output.exists()
    cases_file.write_text(json.dumps({"queries": [
        {"query": PRIVATE_QUERY, "expected_node_id": "private-absent-node"},
    ]}))
    missed = _invoke(isolated_reader, cases_file, output)
    assert missed.returncode == 1
    assert json.loads(output.read_text())["ok"] is False
    assert "private-absent-node" not in missed.stdout + missed.stderr + output.read_text()


def test_private_case_file_inside_git_is_rejected(tmp_path: Path) -> None:
    command = [
        sys.executable, str(SCRIPT), "--cases-file", str(__file__),
        "--output", str(tmp_path / "receipt.json"),
        "--prior-boot-id", "old", "--prior-digest", "0" * 64,
        "--prior-scheme", "python-loaded-functions-sha256-v2",
    ]
    result = subprocess.run(command, text=True, capture_output=True, timeout=10)
    assert result.returncode == 2
    assert not (tmp_path / "receipt.json").exists()
    assert "CANNOT CHECK" in result.stderr


def test_native_projection_binds_process_published_code_and_fresh_public_response(
    isolated_reader: dict, tmp_path: Path,
) -> None:
    cases = tmp_path / "native-private.json"
    cases.write_text(json.dumps({"queries": [
        {"query": PRIVATE_QUERY, "expected_node_id": isolated_reader["node_id"]},
    ]}))
    output = tmp_path / "native-receipt.json"
    result = _invoke(isolated_reader, cases, output, native=True)
    assert result.returncode == 0, result.stderr
    observation = json.loads(result.stdout)
    assert observation == json.loads(output.read_text())
    assert observation["behavior_passed"] is True
    assert observation["loaded_commit"] == isolated_reader["commit"]
    loaded = observation["loaded_bytes"]
    # Discover the consumer's imports independently from the observer's AST
    # traversal. Limiting the search path excludes third-party dependencies.
    finder = modulefinder.ModuleFinder(path=[str(ROOT / "src")])
    for module in ("living_memory.server", "living_memory.storage", "living_memory.retrieval"):
        finder.import_hook(module)
    paths = {Path(module.__file__) for module in finder.modules.values() if module.__file__}
    paths.add(ROOT / "pyproject.toml")
    assert loaded == {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    process = json.loads(observation["start_identity"])
    assert process["pid"] == observation["pid"]
    assert Path(f"/proc/{process['pid']}").exists()
    assert json.loads(observation["observer_identity"])["boot_id"] == process["boot_id"]
    assert len(observation["response_sha256"]) == 64
    assert observation["source_binding"]["candidate_digest"] == observation["code_identity"]["digest"]
    assert observation["source_binding"]["installed_import_matches"] is True
    emitted = result.stdout + result.stderr + output.read_text()
    assert PRIVATE_QUERY not in emitted
    assert isolated_reader["node_id"] not in emitted
    assert isolated_reader["env"]["LM_AUTH_TOKEN"] not in emitted
    wrong = _invoke(isolated_reader, cases, tmp_path / "wrong.json", native=True, commit="0" * 40)
    assert wrong.returncode == 2
    assert not (tmp_path / "wrong.json").exists()


@pytest.mark.parametrize("isolated_reader", ["interned-functions"], indirect=True)
def test_native_projection_accepts_interned_service_and_separate_candidate(
    isolated_reader: dict, tmp_path: Path,
) -> None:
    cases = tmp_path / "native-private.json"
    cases.write_text(json.dumps({"queries": [
        {"query": PRIVATE_QUERY, "expected_node_id": isolated_reader["node_id"]},
    ]}))
    output = tmp_path / "native-receipt.json"
    result = _invoke(isolated_reader, cases, output, native=True)
    assert result.returncode == 0, result.stderr
    observation = json.loads(output.read_text())
    assert observation["source_binding"]["candidate_digest"] == observation["code_identity"]["digest"]
    assert observation["code_identity"]["scheme"] == "python-loaded-functions-sha256-v2"


@pytest.mark.parametrize("isolated_reader", ["changed-functions"], indirect=True)
def test_native_projection_rejects_foreign_loaded_code(
    isolated_reader: dict, tmp_path: Path,
) -> None:
    cases = tmp_path / "native-private.json"
    cases.write_text(json.dumps({"queries": [
        {"query": PRIVATE_QUERY, "expected_node_id": isolated_reader["node_id"]},
    ]}))
    output = tmp_path / "native-receipt.json"
    result = _invoke(isolated_reader, cases, output, native=True)
    assert result.returncode == 2
    assert not output.exists()
    assert "CANNOT CHECK" in result.stderr


def _compare(
    reader,
    installed_root: Path | None = None,
    *,
    port: int | None = None,
    repository: Path | None = None,
    revision: str | None = None,
    contribution: str | None = None,
):
    repository = repository or reader["repo"]
    installed_root = installed_root or reader["repo"]
    revision = revision or (
        reader["commit"] if repository == reader["repo"] else _git(repository, "rev-parse", "HEAD")
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "compare", "--port", str(port or reader["port"]),
         "--candidate-root", str(repository), "--published-commit", revision,
         "--installed-root", str(installed_root),
         *(["--contribution", contribution] if contribution is not None else [])],
        env=reader["env"], text=True, capture_output=True, timeout=90,
    )
    report = json.loads(result.stdout)
    assert report["recall"] == "not_run"
    return result.returncode, report


def test_compare_candidate_reports_disk_and_process_independently(isolated_reader, tmp_path):
    code, report = _compare(isolated_reader)
    assert code == 0, report
    assert report["process"]["candidate_digest"] == isolated_reader["health"]["code_identity"]["digest"]
    assert report["disk"]["status"] == report["process"]["status"] == "match"

    shutil.copytree(
        isolated_reader["repo"] / "src/living_memory",
        tmp_path / "src/living_memory",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    changed = "src/living_memory/models.py"
    (tmp_path / changed).write_text("# changed")
    extra = "src/living_memory/extra.py"
    (tmp_path / extra).touch()
    code, report = _compare(isolated_reader, tmp_path)
    assert code == 1
    assert report["process"]["status"] == "match"
    assert report["disk"]["status"] == "mismatch"
    assert set(report["disk"]["different_paths"]) == {"pyproject.toml", changed, extra}

    code, report = _compare(isolated_reader, port=_port())
    assert code == 2
    assert report["disk"]["status"] == "match"
    assert report["process"]["status"] == "unknown"


@pytest.mark.parametrize("isolated_reader", ["changed-functions"], indirect=True)
def test_compare_candidate_detects_different_serving_functions(isolated_reader):
    code, report = _compare(isolated_reader)
    assert code == 1
    assert report["disk"]["status"] == "match"
    assert report["process"]["status"] == "mismatch"
    assert report["process"]["service_digest"] == isolated_reader["health"]["code_identity"]["digest"]


def test_compare_contribution_in_successor(isolated_reader, tmp_path):
    # Keep the reader's database and logs outside the example repository.
    repo = _init_source_repo(tmp_path / "repo", isolated_reader["repo"])
    models = "src/living_memory/models.py"
    current = (repo / models).read_bytes()
    (repo / models).write_bytes(current + b"\n# before delivery\n")
    server = repo / "src/living_memory/server.py"
    serving = server.read_text()
    other = _different_server_source(serving)
    server.write_text(other)
    base = _commit(repo, "base")
    (repo / models).write_bytes(current)
    tip = _commit(repo, "own delivery")
    server.write_text(serving)
    published = _commit(repo, "independent change to covered functions")

    def compare(revision, span=f"{base}..{tip}"):
        return _compare(isolated_reader, repo, repository=repo, revision=revision,
                        contribution=span)

    code, report = compare(published)
    assert code == 0, report
    assert report["disk"]["status"] == report["process"]["status"] == "match"
    assert report["contribution"]["paths"] == [models]
    assert report["contribution"]["status"] == "match"

    _git(repo, "revert", "--no-edit", tip)
    code, report = compare(_git(repo, "rev-parse", "HEAD"))
    assert code == 1, report
    assert report["contribution"]["different_paths"] == [models]
    assert report["disk"]["status"] == report["process"]["status"] == "match"

    _git(repo, "checkout", "-q", "-b", "next", published)
    server.write_text(other)
    successor = _commit(repo, "next release while the reader still serves the previous one")
    code, report = compare(successor)
    assert code == 1, report
    assert report["contribution"]["status"] == report["disk"]["status"] == "match"
    assert report["process"]["status"] == "mismatch"
