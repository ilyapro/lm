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


def _load_observer(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import observe_live_task_recall as observer
    return observer


def test_installed_inventory_rule_matches_for_compare_and_native(tmp_path: Path, monkeypatch) -> None:
    observer = _load_observer(monkeypatch)
    root = tmp_path / "checkout"
    pkg = root / "src/living_memory"
    pkg.mkdir(parents=True)
    source = {
        "src/living_memory/server.py": b"x = 1\n",
        "src/living_memory/__init__.py": b"",
        "pyproject.toml": b"[project]\nname = 'lm'\n",
    }
    for relative, data in source.items():
        (root / relative).write_bytes(data)

    late_proc = {"pid": os.getpid(), "start_ticks": str(int(1e12)), "boot_id": "fixture"}
    early_proc = {"pid": os.getpid(), "start_ticks": "0", "boot_id": "fixture"}

    assert observer._disk_comparison(root, source) == {
        "status": "match", "different_paths": [], "candidate_files": 3,
    }
    state = observer._installed_sources(root, source, late_proc)
    assert set(state) == set(source)

    # Timestamps only constrain native _installed_sources, not _disk_comparison.
    assert observer._disk_comparison(root, source)["status"] == "match"
    with pytest.raises(observer.ObservationError):
        observer._installed_sources(root, source, early_proc)

    # Extra .py file (top-level or nested) fails both compare and native.
    extra = pkg / "extra.py"
    extra.write_bytes(b"extra = True\n")
    assert observer._disk_comparison(root, source) == {
        "status": "mismatch", "different_paths": ["src/living_memory/extra.py"], "candidate_files": 3,
    }
    with pytest.raises(observer.ObservationError):
        observer._installed_sources(root, source, late_proc)
    extra.unlink()

    nested = pkg / "sub/extra.py"
    nested.parent.mkdir()
    nested.write_bytes(b"nested = True\n")
    assert observer._disk_comparison(root, source)["different_paths"] == ["src/living_memory/sub/extra.py"]
    with pytest.raises(observer.ObservationError):
        observer._installed_sources(root, source, late_proc)
    shutil.rmtree(nested.parent)

    # Symlinked source file with identical target bytes is still rejected without following.
    outside = tmp_path / "outside.py"
    outside.write_bytes(source["src/living_memory/server.py"])
    server_path = pkg / "server.py"
    server_path.unlink()
    server_path.symlink_to(outside)
    assert observer._disk_comparison(root, source) == {
        "status": "mismatch", "different_paths": ["src/living_memory/server.py"], "candidate_files": 3,
    }
    with pytest.raises(observer.ObservationError):
        observer._installed_sources(root, source, late_proc)
    server_path.unlink()
    server_path.write_bytes(source["src/living_memory/server.py"])

    # Symlinked pyproject.toml is rejected as mismatch/error without following.
    outside_toml = tmp_path / "outside.toml"
    outside_toml.write_bytes(source["pyproject.toml"])
    toml_path = root / "pyproject.toml"
    toml_path.unlink()
    toml_path.symlink_to(outside_toml)
    assert observer._disk_comparison(root, source) == {
        "status": "mismatch", "different_paths": ["pyproject.toml"], "candidate_files": 3,
    }
    with pytest.raises(observer.ObservationError):
        observer._installed_sources(root, source, late_proc)
    toml_path.unlink()
    toml_path.write_bytes(source["pyproject.toml"])

    # Linked directory inside package raises ObservationError (unknown in compare, error in native).
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    linked_dir = pkg / "linked"
    linked_dir.symlink_to(outside_dir)
    with pytest.raises(observer.ObservationError):
        observer._disk_comparison(root, source)
    with pytest.raises(observer.ObservationError):
        observer._installed_sources(root, source, late_proc)
    linked_dir.unlink()

    # Symlinked package root raises ObservationError.
    linked_root = tmp_path / "linked-checkout"
    (linked_root / "src").mkdir(parents=True)
    (linked_root / "src/living_memory").symlink_to(pkg)
    (linked_root / "pyproject.toml").write_bytes(source["pyproject.toml"])
    with pytest.raises(observer.ObservationError):
        observer._disk_comparison(linked_root, source)
    with pytest.raises(observer.ObservationError):
        observer._installed_sources(linked_root, source, late_proc)


def test_installed_inventory_handles_fifo_and_replacements_in_bounded_child(tmp_path: Path) -> None:
    child_code = """
import os, signal, sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import observe_live_task_recall as obs

signal.alarm(2)
base = Path(sys.argv[2])
source = {
    "src/living_memory/server.py": b"x = 1\\n",
    "src/living_memory/__init__.py": b"",
    "pyproject.toml": b"[project]\\nname = 'lm'\\n",
}
proc = {"pid": os.getpid(), "start_ticks": str(int(1e12)), "boot_id": "fixture"}

def make_checkout(name: str) -> Path:
    root = base / name
    (root / "src/living_memory").mkdir(parents=True)
    for rel, data in source.items():
        (root / rel).write_bytes(data)
    return root

# 1. Static writerless FIFO replacing server.py and pyproject.toml.
fifo_root = make_checkout("fifo")
(fifo_root / "src/living_memory/server.py").unlink()
os.mkfifo(fifo_root / "src/living_memory/server.py")
disk = obs._disk_comparison(fifo_root, source)
assert disk == {"status": "mismatch", "different_paths": ["src/living_memory/server.py"], "candidate_files": 3}, disk
try:
    obs._installed_sources(fifo_root, source, proc)
except obs.ObservationError:
    pass
else:
    raise AssertionError("FIFO server.py was accepted")

# 2. Race: regular file replaced by writerless FIFO between lstat and open.
race_fifo = make_checkout("race-fifo")
real_open = os.open
swapped = False
def swap_to_fifo(path, flags, mode=0o777, *, dir_fd=None):
    global swapped
    if path == "server.py" and not swapped:
        swapped = True
        target = race_fifo / "src/living_memory/server.py"
        tmp_fifo = race_fifo / "src/living_memory/.fifo-swap"
        os.mkfifo(tmp_fifo)
        os.replace(tmp_fifo, target)
    return real_open(path, flags, mode, dir_fd=dir_fd)

os.open = swap_to_fifo
try:
    disk = obs._disk_comparison(race_fifo, source)
    assert disk == {"status": "mismatch", "different_paths": ["src/living_memory/server.py"], "candidate_files": 3}, disk
finally:
    os.open = real_open

# 3. Race: regular file replaced by symlink between lstat and open.
race_link = make_checkout("race-link")
outside = base / "outside.py"
outside.write_bytes(source["src/living_memory/server.py"])
swapped = False
def swap_to_link(path, flags, mode=0o777, *, dir_fd=None):
    global swapped
    if path == "server.py" and not swapped:
        swapped = True
        target = race_link / "src/living_memory/server.py"
        tmp_link = race_link / "src/living_memory/.link-swap"
        tmp_link.symlink_to(outside)
        os.replace(tmp_link, target)
    return real_open(path, flags, mode, dir_fd=dir_fd)

os.open = swap_to_link
try:
    disk = obs._disk_comparison(race_link, source)
    assert disk == {"status": "mismatch", "different_paths": ["src/living_memory/server.py"], "candidate_files": 3}, disk
finally:
    os.open = real_open

# 4. Race: regular file atomically replaced during read (after open, before post-read lstat).
race_replace = make_checkout("race-replace")
real_read = os.read
replaced = False
def replace_during_read(fd, length):
    global replaced
    data = real_read(fd, length)
    if not replaced and data == source["src/living_memory/server.py"]:
        replaced = True
        tmp_file = race_replace / "src/living_memory/.new-server.py"
        tmp_file.write_bytes(b"x = 2\\n")
        os.replace(tmp_file, race_replace / "src/living_memory/server.py")
    return data

os.read = replace_during_read
try:
    try:
        obs._disk_comparison(race_replace, source)
    except obs.ObservationError:
        pass
    else:
        raise AssertionError("mid-read replacement was not rejected")
finally:
    os.read = real_read

# 5. Race: opened src/living_memory directory renamed right before scandir,
#    expected bytes written only into the detached directory.
race_pkg = make_checkout("race-pkg")
pkg_dir = race_pkg / "src/living_memory"
(pkg_dir / "server.py").write_bytes(b"wrong\\n")
assert obs._disk_comparison(race_pkg, source)["status"] == "mismatch"
real_scandir = os.scandir
pkg_swapped = False
def swap_package_dir(fd):
    global pkg_swapped
    if not pkg_swapped and isinstance(fd, int) and os.path.samestat(os.fstat(fd), pkg_dir.stat()):
        pkg_swapped = True
        pkg_dir.rename(race_pkg / "detached-pkg")
        (race_pkg / "detached-pkg/server.py").write_bytes(source["src/living_memory/server.py"])
        pkg_dir.mkdir()
        (pkg_dir / "server.py").write_bytes(b"changed\\n")
    return real_scandir(fd)

os.scandir = swap_package_dir
try:
    try:
        obs._disk_comparison(race_pkg, source)
    except obs.ObservationError:
        pass
    else:
        raise AssertionError("swapped package directory was falsely accepted")
finally:
    os.scandir = real_scandir
assert obs._disk_comparison(race_pkg, source)["status"] == "mismatch"

# 6. Race: opened nested subdirectory renamed right before scandir.
nested_source = {**source, "src/living_memory/sub/mod.py": b"y = 1\\n"}
race_sub = make_checkout("race-sub")
sub_dir = race_sub / "src/living_memory/sub"
sub_dir.mkdir()
(sub_dir / "mod.py").write_bytes(b"wrong\\n")
sub_swapped = False
def swap_sub_dir(fd):
    global sub_swapped
    if not sub_swapped and isinstance(fd, int) and os.path.samestat(os.fstat(fd), sub_dir.stat()):
        sub_swapped = True
        sub_dir.rename(race_sub / "detached-sub")
        (race_sub / "detached-sub/mod.py").write_bytes(nested_source["src/living_memory/sub/mod.py"])
        sub_dir.mkdir()
        (sub_dir / "mod.py").write_bytes(b"changed\\n")
    return real_scandir(fd)

os.scandir = swap_sub_dir
try:
    try:
        obs._installed_sources(race_sub, nested_source, proc)
    except obs.ObservationError:
        pass
    else:
        raise AssertionError("swapped nested directory was falsely accepted")
finally:
    os.scandir = real_scandir

print("OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", child_code, str(ROOT / "scripts"), str(tmp_path)],
        env=_isolated_env(ROOT / "src"),
        text=True, capture_output=True, timeout=15,
    )
    assert result.returncode == 0, f"stdout={result.stdout!r} stderr={result.stderr!r}"
    assert result.stdout.strip() == "OK"


def test_native_projection_rejects_extra_installed_source(
    isolated_reader: dict, tmp_path: Path,
) -> None:
    cases = tmp_path / "native-private.json"
    cases.write_text(json.dumps({"queries": [
        {"query": PRIVATE_QUERY, "expected_node_id": isolated_reader["node_id"]},
    ]}))
    extra = isolated_reader["repo"] / "src/living_memory/extra.py"
    output = tmp_path / "extra-receipt.json"
    extra.write_text("extra = True\n")
    try:
        code, report = _compare(isolated_reader)
        assert code == 1, report
        assert report["disk"]["status"] == "mismatch"
        assert report["disk"]["different_paths"] == ["src/living_memory/extra.py"]
        assert report["process"]["status"] == "match"

        result = _invoke(isolated_reader, cases, output, native=True)
        assert result.returncode == 2
        assert not output.exists()
        assert "CANNOT CHECK" in result.stderr
        emitted = result.stdout + result.stderr
        assert PRIVATE_QUERY not in emitted
        assert isolated_reader["env"]["LM_AUTH_TOKEN"] not in emitted
    finally:
        extra.unlink(missing_ok=True)


def test_compare_reports_unknown_for_linked_package_while_preserving_process(
    isolated_reader: dict, tmp_path: Path,
) -> None:
    installed = tmp_path / "linked-install"
    (installed / "src").mkdir(parents=True)
    (installed / "src/living_memory").symlink_to(isolated_reader["repo"] / "src/living_memory")
    shutil.copyfile(isolated_reader["repo"] / "pyproject.toml", installed / "pyproject.toml")

    code, report = _compare(isolated_reader, installed)
    assert code == 2, report
    assert report["disk"] == {"status": "unknown", "reason": "installed sources unavailable"}
    assert report["process"]["status"] == "match"


def test_published_sources_batched_matches_git_show_and_preserves_errors(
    published_repo: dict[str, Path | str], tmp_path: Path, monkeypatch,
) -> None:
    observer = _load_observer(monkeypatch)
    repo = Path(published_repo["root"])
    commit = str(published_repo["commit"])

    calls: list[tuple[str, ...]] = []
    real_git = observer._git

    def counting_git(root, *args, **kwargs):
        calls.append(args)
        return real_git(root, *args, **kwargs)

    monkeypatch.setattr(observer, "_git", counting_git)
    batched = observer._published_sources(repo, commit)
    assert len(calls) == 3, calls
    assert len(batched) >= 3

    monkeypatch.setattr(observer, "_git", real_git)
    for path, content in batched.items():
        expected = subprocess.check_output(
            ["git", "--no-replace-objects", "-C", str(repo), "show", f"{commit}:{path}"],
        )
        assert content == expected, path

    # Duplicate empty blobs (two empty __init__.py) and nested package modules.
    small = tmp_path / "small"
    (small / "src/living_memory/sub").mkdir(parents=True)
    (small / "src/living_memory/__init__.py").write_bytes(b"")
    (small / "src/living_memory/sub/__init__.py").write_bytes(b"")
    (small / "src/living_memory/server.py").write_bytes(b"a = 1\n")
    (small / "pyproject.toml").write_bytes(b"[project]\nname = 'lm'\n")
    _git(small, "init", "-q")
    good_commit = _commit(small, "good")
    loaded = observer._published_sources(small, good_commit)
    assert loaded == {
        "src/living_memory/__init__.py": b"",
        "src/living_memory/sub/__init__.py": b"",
        "src/living_memory/server.py": b"a = 1\n",
        "pyproject.toml": b"[project]\nname = 'lm'\n",
    }

    # Missing pyproject.toml or pyproject.toml replaced by a directory raises ObservationError.
    (small / "pyproject.toml").unlink()
    missing_toml = _commit(small, "no toml")
    with pytest.raises(observer.ObservationError):
        observer._published_sources(small, missing_toml)

    (small / "pyproject.toml").mkdir()
    (small / "pyproject.toml/nested.txt").write_text("not a file")
    dir_toml = _commit(small, "dir toml")
    with pytest.raises(observer.ObservationError):
        observer._published_sources(small, dir_toml)

    # Non-commit object ID (tree) is rejected.
    tree_oid = _git(small, "rev-parse", f"{good_commit}^{{tree}}")
    with pytest.raises((observer.ObservationError, subprocess.CalledProcessError)):
        observer._published_sources(small, tree_oid)
