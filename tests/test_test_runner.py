"""Contract tests for scripts/test.sh and scripts/check.sh parallel sharding."""

from __future__ import annotations

import json
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _ready_deps_dir() -> Path | None:
    candidates = []
    if env_dir := os.environ.get("LIVING_MEMORY_DEPS_DIR"):
        candidates.append(Path(env_dir))
    candidates.append(ROOT / ".cache" / "python-deps")
    for path in candidates:
        if (path / ".living-memory-deps-ready").is_file():
            return path
    return None


class RunnerFixture:
    def __init__(self, tmp_path: Path) -> None:
        self.root = tmp_path / "repo"
        self.scripts = self.root / "scripts"
        self.tests = self.root / "tests"
        self.log = tmp_path / "events.jsonl"
        self.scripts.mkdir(parents=True)
        self.tests.mkdir(parents=True)
        (self.root / "src").mkdir()

        shutil.copy2(ROOT / "scripts" / "test.sh", self.scripts / "test.sh")
        shutil.copy2(ROOT / "scripts" / "check.sh", self.scripts / "check.sh")
        shutil.copy2(ROOT / "pyproject.toml", self.root / "pyproject.toml")

        self.env = dict(os.environ)
        self.env["PYTHON"] = sys.executable
        self.env["RUNNER_LOG"] = str(self.log)
        self.env.pop("LM_TEST_JOBS", None)

        deps = _ready_deps_dir()
        if deps is not None:
            shutil.copy2(ROOT / "scripts" / "setup-python.sh", self.scripts / "setup-python.sh")
            self.env["LIVING_MEMORY_DEPS_DIR"] = str(deps)
        else:
            stub = self.scripts / "setup-python.sh"
            stub.write_text("#!/usr/bin/env bash\nexit 0\n")
            stub.chmod(0o755)
            self.env["PYTHONPATH"] = os.pathsep.join(
                str(Path(p).resolve()) for p in sys.path if p
            )

    def write_test(self, name: str, content: str) -> Path:
        path = self.tests / name
        path.write_text(content, encoding="utf-8")
        return path

    def run(
        self,
        *args: str,
        script: str = "test.sh",
        extra_env: dict[str, str] | None = None,
        timeout: int = 30,
    ) -> subprocess.CompletedProcess[str]:
        env = dict(self.env)
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            ["bash", str(self.scripts / script), *args],
            cwd=self.root,
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout,
        )

    def events(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [
            json.loads(line)
            for line in self.log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


@pytest.fixture
def runner(tmp_path: Path) -> RunnerFixture:
    fx = RunnerFixture(tmp_path)
    fx.write_test(
        "test_alpha.py",
        """
import json, os, tempfile, pytest

def _record(request):
    with open(os.environ["RUNNER_LOG"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "nodeid": request.node.nodeid,
            "pid": os.getpid(),
            "tmpdir": os.environ.get("TMPDIR"),
            "tempdir": tempfile.gettempdir(),
            "backend": os.environ.get("LIVING_MEMORY_EMBEDDING_BACKEND"),
            "tokenizer": os.environ.get("LIVING_MEMORY_CHUNK_TOKENIZER"),
        }) + "\\n")

def test_a_one(request):
    _record(request)

def test_a_two(request):
    _record(request)

@pytest.mark.parametrize("label", ["with space", '{"k": null}'])
def test_a_param(request, label):
    _record(request)
    assert label
""",
    )
    fx.write_test(
        "test_beta.py",
        """
import json, os, tempfile, pytest

@pytest.fixture(scope="module")
def module_token():
    with open(os.environ["RUNNER_LOG"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"event": "module_fixture", "pid": os.getpid()}) + "\\n")
    return "shared"

def _record(request):
    with open(os.environ["RUNNER_LOG"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "nodeid": request.node.nodeid,
            "pid": os.getpid(),
            "tmpdir": os.environ.get("TMPDIR"),
            "tempdir": tempfile.gettempdir(),
        }) + "\\n")

def test_b_one(request, module_token):
    assert module_token == "shared"
    _record(request)

def test_b_two(request, module_token):
    assert module_token == "shared"
    _record(request)

@pytest.mark.skip(reason="intentional skip")
def test_b_skip():
    assert False
""",
    )
    fx.write_test(
        "test_gamma.py",
        """
import json, os, tempfile

def test_g_one(request):
    with open(os.environ["RUNNER_LOG"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "nodeid": request.node.nodeid,
            "pid": os.getpid(),
            "tmpdir": os.environ.get("TMPDIR"),
            "tempdir": tempfile.gettempdir(),
        }) + "\\n")
""",
    )
    fx.write_test(
        "test_delta.py",
        """
import json, os, tempfile

def test_d_one(request):
    with open(os.environ["RUNNER_LOG"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "nodeid": request.node.nodeid,
            "pid": os.getpid(),
            "tmpdir": os.environ.get("TMPDIR"),
            "tempdir": tempfile.gettempdir(),
        }) + "\\n")
""",
    )
    return fx


@pytest.mark.parametrize(
    "args,extra_env,expected_count",
    [
        (["tests/test_alpha.py"], {"LM_TEST_JOBS": "2"}, 4),
        (["tests/test_alpha.py::test_a_one"], {"LM_TEST_JOBS": "2"}, 1),
        (["-k", "test_a_one"], {"LM_TEST_JOBS": "2"}, 1),
        (["-x"], {"LM_TEST_JOBS": "2"}, 8),
        ([], {"LM_TEST_JOBS": "1"}, 8),
    ],
    ids=["explicit-file", "explicit-nodeid", "keyword-selector", "exitfirst", "jobs-1"],
)
def test_passthrough_for_focused_and_serial_invocations(
    runner: RunnerFixture,
    args: list[str],
    extra_env: dict[str, str],
    expected_count: int,
) -> None:
    proc = runner.run(*args, extra_env=extra_env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "shards," not in proc.stdout

    events = [ev for ev in runner.events() if "nodeid" in ev]
    assert len(events) == expected_count
    pids = {ev["pid"] for ev in events}
    assert len(pids) == 1
    tmpdir = Path(events[0]["tmpdir"])
    assert tmpdir.parent == Path("/tmp")
    assert not tmpdir.exists()


@pytest.mark.parametrize("args", [["--collect-only", "-q"], ["--version"]])
def test_passthrough_for_control_flags(runner: RunnerFixture, args: list[str]) -> None:
    proc = runner.run(*args, extra_env={"LM_TEST_JOBS": "2"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "shards," not in proc.stdout
    assert runner.events() == []


@pytest.mark.parametrize("script", ["test.sh", "check.sh"])
def test_parallel_shards_run_all_tests_with_isolated_short_tmpdirs(
    runner: RunnerFixture, tmp_path: Path, script: str
) -> None:
    long_tmp = tmp_path / ("inherited-" + "x" * 190)
    long_tmp.mkdir()
    assert len(str(long_tmp)) > 200

    proc = runner.run(
        "-q",
        script=script,
        extra_env={
            "LM_TEST_JOBS": "2",
            "TMPDIR": str(long_tmp),
            "LIVING_MEMORY_EMBEDDING_BACKEND": "offline",
            "LIVING_MEMORY_CHUNK_TOKENIZER": "model",
        },
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "pytest: 9 tests, 4 shards, 2 workers" in proc.stdout
    assert "8 passed, 1 skipped" in proc.stdout

    all_events = runner.events()
    module_inits = [ev for ev in all_events if ev.get("event") == "module_fixture"]
    assert len(module_inits) == 1

    events = [ev for ev in all_events if "nodeid" in ev]
    nodeids = [ev["nodeid"] for ev in events]
    assert len(nodeids) == 8
    assert len(set(nodeids)) == 8
    assert 'tests/test_alpha.py::test_a_param[{"k": null}]' in nodeids
    assert "tests/test_alpha.py::test_a_param[with space]" in nodeids

    tmpdirs = {Path(ev["tmpdir"]) for ev in events}
    assert len(tmpdirs) == 4
    roots = {path.parent for path in tmpdirs}
    assert len(roots) == 1
    (tmp_root,) = roots
    assert tmp_root.parent == Path("/tmp")
    assert not tmp_root.exists()
    for ev in events:
        assert len(ev["tmpdir"]) <= 64
        assert ev["tmpdir"] == ev["tempdir"]
        assert ev["tmpdir"] != str(long_tmp)
        if script == "check.sh" and "backend" in ev:
            assert (ev["backend"], ev["tokenizer"]) == ("hash", None)


def test_failed_shard_exits_nonzero_and_prints_failed_test_id(runner: RunnerFixture) -> None:
    runner.write_test(
        "test_fail.py",
        """
def test_boom():
    assert False, "expected_boom_marker"
""",
    )
    proc = runner.run("-q", extra_env={"LM_TEST_JOBS": "2"})
    assert proc.returncode == 1
    assert "expected_boom_marker" in proc.stdout
    assert "tests/test_fail.py::test_boom" in proc.stdout
    assert "1 failed" in proc.stdout
    assert "8 passed" in proc.stdout
    assert "pytest FAILED:" in proc.stdout

    events = [ev for ev in runner.events() if "nodeid" in ev]
    assert len(events) == 8
    tmp_root = Path(events[0]["tmpdir"]).parent
    assert not tmp_root.exists()


def test_collection_error_exits_nonzero_with_output(runner: RunnerFixture) -> None:
    runner.write_test("test_broken.py", "def test_bad(:\n    pass\n")
    proc = runner.run("-q", extra_env={"LM_TEST_JOBS": "2"})
    assert proc.returncode != 0
    assert "test_broken.py" in proc.stdout or "SyntaxError" in proc.stdout


@pytest.mark.parametrize("bad_jobs", ["0", "-2", "abc"])
def test_invalid_lm_test_jobs_fails_fast(runner: RunnerFixture, bad_jobs: str) -> None:
    proc = runner.run("-q", extra_env={"LM_TEST_JOBS": bad_jobs})
    assert proc.returncode == 2
    assert "LM_TEST_JOBS" in proc.stderr


def _pid_alive_or_zombie(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def test_signal_terminates_shards_and_grandchildren_without_zombies_or_tmp_leaks(
    tmp_path: Path,
) -> None:
    fx = RunnerFixture(tmp_path)
    fx.write_test(
        "test_slow.py",
        """
import json, os, pathlib, subprocess, sys, time, pytest

@pytest.mark.parametrize("idx", [0, 1, 2, 3])
def test_hold(idx):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        tmpdir = pathlib.Path(os.environ["TMPDIR"])
        with open(os.environ["RUNNER_LOG"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "idx": idx,
                "pid": os.getpid(),
                "child_pid": child.pid,
                "tmp_root": str(tmpdir.parent),
            }) + "\\n")
        time.sleep(60)
    finally:
        child.terminate()
""",
    )

    env = dict(fx.env)
    env["LM_TEST_JOBS"] = "2"
    proc = subprocess.Popen(
        ["bash", str(fx.scripts / "test.sh"), "-q"],
        cwd=fx.root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            events = fx.events()
            if len(events) >= 2:
                break
            assert proc.poll() is None, proc.communicate()
            time.sleep(0.05)
        events = fx.events()
        assert len(events) >= 2, f"Expected 2 active shards before signal, got {events}"

        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=10)
        assert proc.returncode != 0, stdout + stderr
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # Give the OS a brief moment to finish reaping terminated processes.
    wait_deadline = time.monotonic() + 3.0
    events = fx.events()
    tracked_pids = {ev["pid"] for ev in events} | {ev["child_pid"] for ev in events}
    while time.monotonic() < wait_deadline:
        if not any(_pid_alive_or_zombie(pid) for pid in tracked_pids):
            break
        time.sleep(0.05)

    survivors = [pid for pid in tracked_pids if _pid_alive_or_zombie(pid)]
    assert survivors == [], f"Orphan or zombie processes survived SIGTERM: {survivors}"

    for ev in events:
        assert not Path(ev["tmp_root"]).exists()
