"""Dependency preparation borrows ready caches and owns installation targets.

The gate also owns the temporary root and the child environment it hands to
pytest, so the checks below exercise those contracts from the same scripts.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MARKER = ".living-memory-deps-ready"
CONSUMER = """
if __name__ == '__main__':
    import fastmcp, json, os, pathlib, sys, tempfile
    with open(os.environ['SETUP_TEST_LOG'], 'a') as log:
        log.write(json.dumps({'consumer': __file__, 'deps': fastmcp.__file__,
                              'backend': os.environ.get('LIVING_MEMORY_EMBEDDING_BACKEND'),
                              'tokenizer': os.environ.get('LIVING_MEMORY_CHUNK_TOKENIZER'),
                              'pythonpath': os.environ.get('PYTHONPATH'),
                              'tmpdir': os.environ.get('TMPDIR'),
                              'tempdir': tempfile.gettempdir(),
                              'args': sys.argv[1:]}) + '\\n')
"""


class Setup:
    def __init__(self, root: Path):
        self.root = root / "candidate"
        self.main = root / "main" / ".cache" / "python-deps"
        self.deps = self.root / ".cache" / "python-deps"
        self.log = root / "calls.jsonl"
        scripts = self.root / "scripts"
        scripts.mkdir(parents=True)
        for name in ("setup-python.sh", "check.sh", "test.sh", "server.sh"):
            shutil.copy2(ROOT / "scripts" / name, scripts / name)
        spec = b'[project]\nname = "setup-fixture"\nversion = "0.0.0"\n'
        (self.root / "pyproject.toml").write_bytes(spec)
        self.fingerprint = "target-v1:" + hashlib.sha256(spec).hexdigest()
        package = self.root / "src" / "living_memory"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "server.py").write_text(CONSUMER)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        git = bin_dir / "git"
        git.write_text('#!/bin/sh\nprintf "%s\\n" "$SETUP_TEST_COMMON_GIT"\n')
        git.chmod(0o755)
        python = bin_dir / "python"
        python.write_text(
            f"#!{sys.executable}\n"
            "import json, os, pathlib, sys, time, zipfile\n"
            "if sys.argv[1:3] == ['-m', 'pip']:\n"
            "    target = pathlib.Path(sys.argv[sys.argv.index('--target') + 1])\n"
            "    with open(os.environ['SETUP_TEST_LOG'], 'a') as log:\n"
            "        log.write(json.dumps({'target': str(target), 'resolved': str(target.resolve())}) + '\\n')\n"
            "    if os.environ.get('SETUP_TEST_WHEELS'):\n"
            "        wheels = sorted(pathlib.Path(os.environ['SETUP_TEST_WHEELS']).glob('*.whl'))\n"
            "        target.mkdir(parents=True, exist_ok=True)\n"
            "        for wheel in wheels:\n"
            "            with zipfile.ZipFile(wheel) as archive:\n"
            "                archive.extractall(target)\n"
            "        sys.exit(0)\n"
            "    if os.environ.get('SETUP_TEST_FAIL') == 'pip':\n"
            "        sys.exit(1)\n"
            "    time.sleep(float(os.environ.get('SETUP_TEST_DELAY', '0')))\n"
            "    target.mkdir(parents=True, exist_ok=True)\n"
            "    broken = os.environ.get('SETUP_TEST_FAIL') == 'imports'\n"
            "    (target / 'fastmcp.py').write_text('raise ImportError(\"unusable\")' if broken else '')\n"
            f"    (target / 'pytest.py').write_text({CONSUMER!r})\n"
            "    (target / 'sentence_transformers.py').write_text(\n"
            "        'raise ImportError(\"encoder unavailable\")' if os.environ.get('SETUP_TEST_FAIL') == 'encoder' else '')\n"
            "else:\n"
            "    os.execv(sys.executable, [sys.executable, '-S', *sys.argv[1:]])\n"
        )
        python.chmod(0o755)
        self.env = {
            "PATH": f"{bin_dir}{os.pathsep}{os.defpath}",
            "HOME": str(root),
            "PYTHON": str(python),
            "SETUP_TEST_LOG": str(self.log),
            "SETUP_TEST_COMMON_GIT": str(root / "main" / ".git"),
        }

    def cache(self, path: Path, state: str = "ready") -> None:
        path.mkdir(parents=True)
        (path / "fastmcp.py").write_text(
            'raise ImportError("unusable")' if state == "imports" else ""
        )
        (path / "pytest.py").write_text(CONSUMER)
        # Readiness must not load the encoder on the compatible fast path.
        (path / "sentence_transformers.py").write_text('raise AssertionError("encoder loaded on reuse")')
        (path / "sentinel").write_text("owned by this cache")
        if state != "unmarked":
            (path / MARKER).write_text(
                ("different-spec" if state == "mismatch" else
                 self.fingerprint.removeprefix("target-v1:") if state == "legacy" else
                 self.fingerprint) + "\n"
            )

    def link(self) -> None:
        self.deps.parent.mkdir(parents=True)
        self.deps.symlink_to(self.main, target_is_directory=True)

    def run(self, script: str = "setup-python.sh", *args: str, ok: bool = True) -> None:
        result = subprocess.run(
            ["bash", str(self.root / "scripts" / script), *args],
            cwd=self.root, env=self.env, text=True, capture_output=True, timeout=20,
        )
        assert (result.returncode == 0) == ok, result.stdout + result.stderr

    def calls(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def assert_install(self, target: Path) -> None:
        installs = [call for call in self.calls() if "target" in call]
        assert len(installs) == 1
        stage = Path(installs[0]["target"])
        assert stage.parent == target.parent
        assert stage.name.startswith(target.name + ".tmp.")
        assert installs[0]["resolved"] == str(stage)
        assert not stage.exists()


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    return Setup(tmp_path)


def snapshot(path: Path) -> dict:
    return {
        str(p.relative_to(path)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in path.rglob("*") if p.is_file()
    }


def wheels(path: Path, version: str) -> None:
    """Small offline wheels reproduce pip's append-only ``--target`` upgrade."""
    path.mkdir()
    modules = {
        "fastmcp": "",
        "pytest": CONSUMER,
        "huggingface_hub": f"__version__ = {version!r}\n",
        "transformers": (
            "from importlib.metadata import version\n"
            f"if version('huggingface_hub') != {version!r}:\n"
            "    raise ImportError('hub metadata does not match the installed encoder')\n"
        ),
        "sentence_transformers": "import transformers\n",
    }
    for name, source in modules.items():
        info = f"{name}-{version}.dist-info"
        files = {
            f"{name}/__init__.py": source,
            f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
            f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: setup-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        }
        if name == "transformers" and version == "1.0":
            files["transformers/removed_module.py"] = ""
        files[f"{info}/RECORD"] = "".join(f"{name},,\n" for name in files) + f"{info}/RECORD,,\n"
        with zipfile.ZipFile(path / f"{name}-{version}-py3-none-any.whl", "w") as wheel:
            for name, content in files.items():
                wheel.writestr(name, content)


def test_upgrade_replaces_the_environment_seen_by_server(setup: Setup, tmp_path: Path) -> None:
    for version in ("1.0", "2.0"):
        wheel_dir = tmp_path / version
        wheels(wheel_dir, version)
        setup.env["SETUP_TEST_WHEELS"] = str(wheel_dir)
        with (setup.root / "pyproject.toml").open("a") as spec:
            spec.write(f"# dependency set {version}\n")
        setup.run()

    server = setup.root / "src" / "living_memory" / "server.py"
    server.write_text(
        "from importlib.metadata import distributions, version\n"
        "from pathlib import Path\n"
        "import os, sentence_transformers, transformers\n"
        "target = Path(os.environ['SETUP_TEST_TARGET'])\n"
        "assert version('huggingface_hub') == '2.0'\n"
        "assert sorted((d.metadata['Name'], d.version) for d in distributions(path=[str(target)])) == "
        "[(name, '2.0') for name in ['fastmcp', 'huggingface_hub', 'pytest', 'sentence_transformers', 'transformers']]\n"
        "assert not (target / 'transformers' / 'removed_module.py').exists()\n"
        + CONSUMER
    )
    setup.env["SETUP_TEST_TARGET"] = str(setup.deps)
    setup.env["PYTHONDONTWRITEBYTECODE"] = "1"
    before = snapshot(setup.deps)
    setup.run("server.sh")
    setup.run()
    assert snapshot(setup.deps) == before
    assert len([call for call in setup.calls() if "target" in call]) == 2


@pytest.mark.parametrize("cache", ["new-link", "existing-link", "local"])
def test_ready_cache_is_reused_without_writes(setup: Setup, cache: str) -> None:
    target = setup.deps if cache == "local" else setup.main
    setup.cache(target)
    if cache == "existing-link":
        setup.link()
    before = snapshot(target)

    setup.run()
    setup.run()

    assert setup.calls() == []
    assert setup.deps.resolve() == target
    assert snapshot(target) == before


@pytest.mark.parametrize("linked", [False, True], ids=["new", "existing-link"])
@pytest.mark.parametrize("state", ["mismatch", "imports", "unmarked", "legacy"])
def test_unusable_shared_cache_is_preserved(setup: Setup, linked: bool, state: str) -> None:
    setup.cache(setup.main, state)
    before = snapshot(setup.main)
    if linked:
        setup.link()

    setup.run()
    setup.run()

    assert not setup.deps.is_symlink()
    setup.assert_install(setup.deps)
    assert (setup.deps / MARKER).read_text() == setup.fingerprint + "\n"
    assert snapshot(setup.main) == before


def test_dangling_borrowed_link_becomes_local(setup: Setup) -> None:
    setup.link()
    setup.run()
    assert not setup.main.exists()
    assert not setup.deps.is_symlink()
    setup.assert_install(setup.deps)


@pytest.mark.parametrize("linked", [False, True], ids=["directory", "symlink"])
@pytest.mark.parametrize("state", ["ready", "mismatch"])
def test_explicit_override_owns_selected_target(setup: Setup, linked: bool, state: str) -> None:
    setup.cache(setup.main)
    before = snapshot(setup.main)
    selected = setup.root / "selected"
    target = setup.root / "override-target" if linked else selected
    setup.cache(target, state)
    if linked:
        selected.symlink_to(target, target_is_directory=True)
    setup.env["LIVING_MEMORY_DEPS_DIR"] = str(selected)

    setup.run()
    setup.run()

    if state == "ready":
        assert setup.calls() == []
    else:
        setup.assert_install(target)
        assert not (target / "sentinel").exists()
    assert selected.is_symlink() == linked
    assert not setup.deps.exists()
    assert (target / MARKER).read_text() == setup.fingerprint + "\n"
    assert snapshot(setup.main) == before


@pytest.mark.parametrize("script", ["test.sh", "server.sh"])
@pytest.mark.parametrize("override", [False, True])
def test_consumers_use_installed_directory(setup: Setup, script: str, override: bool) -> None:
    setup.cache(setup.main, "mismatch")
    before = snapshot(setup.main)
    setup.link()
    selected = setup.root / "selected" if override else setup.deps
    if override:
        setup.env["LIVING_MEMORY_DEPS_DIR"] = str(selected)

    setup.run(script, "consumer-argument")

    _, consumer = setup.calls()
    setup.assert_install(selected)
    assert consumer["deps"] == str(selected / "fastmcp.py")
    assert consumer["pythonpath"].split(os.pathsep)[:2] == [
        str(setup.root / "src"), str(selected),
    ]
    assert consumer["args"] == ["consumer-argument"]
    assert snapshot(setup.main) == before


def test_test_profile_owns_a_short_temporary_root(setup: Setup) -> None:
    selected = setup.root / "selected"
    setup.cache(selected)
    setup.env["LIVING_MEMORY_DEPS_DIR"] = str(selected)
    inherited = setup.root / ("inherited-tmp-" + "x" * 170)
    inherited.mkdir()
    setup.env["TMPDIR"] = str(inherited)
    assert len(setup.env["TMPDIR"]) > 200

    setup.run("test.sh")

    consumer, = setup.calls()
    owned = Path(consumer["tmpdir"])
    assert owned.parent == Path("/tmp")
    assert owned != inherited
    assert len(str(owned)) <= 64
    assert consumer["tempdir"] == str(owned)
    assert not owned.exists()


@pytest.mark.parametrize("script,backend,tokenizer", [
    ("check.sh", "hash", None),
    ("test.sh", "offline", "model"),
])
def test_test_profile_reaches_pytest(setup: Setup, script, backend, tokenizer) -> None:
    setup.env.update(LIVING_MEMORY_EMBEDDING_BACKEND="offline", LIVING_MEMORY_CHUNK_TOKENIZER="model")
    selected = setup.root / "selected"
    setup.cache(selected)
    setup.env["LIVING_MEMORY_DEPS_DIR"] = str(selected)

    setup.run(script)

    consumer, = setup.calls()
    assert (consumer["backend"], consumer["tokenizer"]) == (backend, tokenizer)
    assert consumer["deps"] == str(selected / "fastmcp.py")


@pytest.mark.parametrize("failure", ["pip", "imports", "encoder"])
@pytest.mark.parametrize("script", ["setup-python.sh", "server.sh"])
def test_failed_local_preparation_leaves_borrowed_cache_intact(setup: Setup, failure: str, script: str) -> None:
    setup.cache(setup.main, "mismatch")
    setup.link()
    before = snapshot(setup.main)
    setup.env["SETUP_TEST_FAIL"] = failure

    setup.run(script, ok=False)

    assert not setup.deps.is_symlink()
    assert not (setup.deps / MARKER).exists()
    assert snapshot(setup.main) == before
    assert all("consumer" not in call for call in setup.calls())


@pytest.mark.parametrize("failure", ["pip", "imports", "encoder"])
def test_failed_rebuild_removes_readiness_and_preserves_old_payload(setup: Setup, failure: str) -> None:
    setup.cache(setup.deps, "imports")
    setup.env["SETUP_TEST_FAIL"] = failure

    setup.run(ok=False)

    assert not (setup.deps / MARKER).exists()
    assert (setup.deps / "sentinel").read_text() == "owned by this cache"
    assert list(setup.deps.parent.glob("python-deps.tmp.*")) == []


def test_concurrent_preparation_reuses_the_completed_target(setup: Setup) -> None:
    setup.env["SETUP_TEST_DELAY"] = "0.2"
    processes = [
        subprocess.Popen(
            ["bash", str(setup.root / "scripts" / "setup-python.sh")],
            cwd=setup.root, env=setup.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        for _ in range(2)
    ]
    for process in processes:
        output = process.communicate(timeout=20)
        assert process.returncode == 0, output
    setup.assert_install(setup.deps)
    assert (setup.deps / MARKER).read_text() == setup.fingerprint + "\n"


def test_failed_publication_restores_payload_without_readiness(setup: Setup) -> None:
    setup.cache(setup.deps, "mismatch")
    mv = Path(setup.env["PYTHON"]).parent / "mv"
    mv.write_text(
        '#!/bin/sh\ncase "$3" in\n'
        '  *.previous) ;;\n  *.tmp.*) exit 1 ;;\nesac\n'
        f'exec {shutil.which("mv")} "$@"\n'
    )
    mv.chmod(0o755)

    setup.run(ok=False)

    assert not (setup.deps / MARKER).exists()
    assert (setup.deps / "sentinel").read_text() == "owned by this cache"
    assert list(setup.deps.parent.glob("python-deps.tmp.*")) == []


@pytest.mark.parametrize("consumer", ["conftest", "living_memory"])
@pytest.mark.parametrize("override", ["unset", "empty", "selected"])
def test_checkout_imports_use_selected_directory(tmp_path: Path, consumer: str, override: str) -> None:
    shutil.copy2(ROOT / "conftest.py", tmp_path / "conftest.py")
    if consumer == "living_memory":
        bootstrap = ROOT / "living_memory" / "__init__.py"
        if not bootstrap.is_file():
            pytest.skip("This src-layout checkout has no import bootstrap")
        package = tmp_path / "living_memory"
        package.mkdir()
        shutil.copy2(bootstrap, package / "__init__.py")
    (tmp_path / "src").symlink_to(ROOT / "src", target_is_directory=True)
    default = tmp_path / ".cache" / "python-deps"
    selected = tmp_path / "selected"
    for directory in (default, selected):
        directory.mkdir(parents=True)
        (directory / "setup_dependency_probe.py").write_text("")
    env = dict(os.environ)
    env.pop("LIVING_MEMORY_DEPS_DIR", None)
    if override != "unset":
        env["LIVING_MEMORY_DEPS_DIR"] = str(selected) if override == "selected" else ""
    env["PYTHONPATH"] = os.pathsep.join(str(Path(p).resolve()) for p in sys.path if p)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "hash"
    result = subprocess.run(
        [sys.executable, "-c", f"import {consumer}; import setup_dependency_probe as probe; print(probe.__file__)"],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    expected = selected if override == "selected" else default
    assert result.stdout.strip() == str(expected / "setup_dependency_probe.py")
