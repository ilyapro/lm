"""Tests for LocalEmbeddingModel CPU thread bounding and dimension lookup."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import warnings

import pytest

from living_memory import embeddings
from living_memory.embeddings import (
    DEFAULT_EMBEDDING_CPU_THREADS,
    DEFAULT_EMBEDDING_INTEROP_THREADS,
    LocalEmbeddingModel,
    _configure_embedding_cpu_threads,
    _model_embedding_dimension,
    configure_default_cpu_thread_env,
)


_THREAD_ENV_VARS = (
    "LIVING_MEMORY_EMBEDDING_THREADS",
    "LIVING_MEMORY_EMBEDDING_INTEROP_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "TORCH_NUM_INTEROP_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TOKENIZERS_PARALLELISM",
)


class _FakeTorch:
    def __init__(
        self,
        initial_threads: int,
        initial_interop_threads: int = 16,
        *,
        interop_locked: bool = False,
    ) -> None:
        self.threads = initial_threads
        self.interop_threads = initial_interop_threads
        self.interop_locked = interop_locked
        self.set_calls: list[int] = []
        self.interop_set_calls: list[int] = []

    def get_num_threads(self) -> int:
        return self.threads

    def set_num_threads(self, count: int) -> None:
        self.set_calls.append(count)
        self.threads = count

    def get_num_interop_threads(self) -> int:
        return self.interop_threads

    def set_num_interop_threads(self, count: int) -> None:
        self.interop_set_calls.append(count)
        if self.interop_locked:
            raise RuntimeError("cannot set number of interop threads after parallel work has started")
        self.interop_threads = count
        self.interop_locked = True


def _clear_thread_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _THREAD_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(embeddings, "_APPLIED_DEFAULT_THREAD_ENV", {})


def _install_fake_model_loader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_torch: _FakeTorch,
    observed: list[tuple[int, str | None]],
) -> Path:
    model_dir = tmp_path / "local-model"
    model_dir.mkdir(exist_ok=True)

    class FakeSentenceTransformer:
        def __init__(self, _model_name: str) -> None:
            observed.append((fake_torch.get_num_threads(), os.environ.get("TOKENIZERS_PARALLELISM")))

        def get_embedding_dimension(self) -> int:
            return 4

        def encode(self, _text: str, normalize_embeddings: bool = True) -> list[float]:
            assert normalize_embeddings is True
            return [1.0, 0.0, 0.0, 0.0]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=FakeSentenceTransformer),
    )
    monkeypatch.delenv("LIVING_MEMORY_EMBEDDING_BACKEND", raising=False)
    monkeypatch.setattr(embeddings, "_MODEL_CACHE", {})
    return model_dir


def test_hash_backend_never_imports_torch_or_sentence_transformers() -> None:
    env = dict(os.environ)
    for name in _THREAD_ENV_VARS:
        env.pop(name, None)
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "hash"

    code = (
        "import os, sys\n"
        "from living_memory.embeddings import LocalEmbeddingModel\n"
        "model = LocalEmbeddingModel()\n"
        "vec = model.embed('hash backend must not import torch')\n"
        "assert len(vec) == 384\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'sentence_transformers' not in sys.modules\n"
        "assert 'TOKENIZERS_PARALLELISM' not in os.environ\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_default_bounds_torch_threads_before_model_load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_thread_env(monkeypatch)
    fake_torch = _FakeTorch(initial_threads=8)
    observed: list[tuple[int, str | None]] = []
    model_dir = _install_fake_model_loader(monkeypatch, tmp_path, fake_torch, observed)

    model = LocalEmbeddingModel(model_name=str(model_dir))
    vector = model.embed("bounded default threads")

    assert len(vector) == 4
    assert fake_torch.set_calls == [DEFAULT_EMBEDDING_CPU_THREADS]
    assert fake_torch.get_num_threads() == DEFAULT_EMBEDDING_CPU_THREADS
    assert fake_torch.interop_set_calls == [DEFAULT_EMBEDDING_INTEROP_THREADS]
    assert fake_torch.get_num_interop_threads() == DEFAULT_EMBEDDING_INTEROP_THREADS
    assert observed == [(DEFAULT_EMBEDDING_CPU_THREADS, "false")]
    assert os.environ.get("TOKENIZERS_PARALLELISM") == "false"
    assert os.environ.get("OPENBLAS_NUM_THREADS") == str(DEFAULT_EMBEDDING_CPU_THREADS)
    assert os.environ.get("OMP_NUM_THREADS") == str(DEFAULT_EMBEDDING_CPU_THREADS)
    assert os.environ.get("MKL_NUM_THREADS") == str(DEFAULT_EMBEDDING_CPU_THREADS)


def test_default_does_not_raise_single_thread_host_above_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_thread_env(monkeypatch)
    fake_torch = _FakeTorch(initial_threads=1, initial_interop_threads=1)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    _configure_embedding_cpu_threads()

    assert fake_torch.set_calls == []
    assert fake_torch.get_num_threads() == 1
    assert fake_torch.interop_set_calls == []
    assert fake_torch.get_num_interop_threads() == 1


def test_interop_threads_capped_even_when_omp_set_and_tolerates_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_thread_env(monkeypatch)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    fake_torch = _FakeTorch(initial_threads=2, initial_interop_threads=16)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    # First call bounds interop threads to 1 even though OMP_NUM_THREADS=2 is operator-managed.
    _configure_embedding_cpu_threads()
    assert fake_torch.set_calls == []
    assert fake_torch.interop_set_calls == [DEFAULT_EMBEDDING_INTEROP_THREADS]
    assert fake_torch.get_num_interop_threads() == DEFAULT_EMBEDDING_INTEROP_THREADS

    # Second call is a no-op because interop threads are already at target.
    _configure_embedding_cpu_threads()
    assert fake_torch.interop_set_calls == [DEFAULT_EMBEDDING_INTEROP_THREADS]

    # When PyTorch already started parallel work, RuntimeError is swallowed cleanly.
    locked_torch = _FakeTorch(initial_threads=2, initial_interop_threads=16, interop_locked=True)
    monkeypatch.setitem(sys.modules, "torch", locked_torch)
    _configure_embedding_cpu_threads()
    assert locked_torch.interop_set_calls == [DEFAULT_EMBEDDING_INTEROP_THREADS]
    assert locked_torch.get_num_interop_threads() == 16


@pytest.mark.parametrize(
    "env_var",
    ("LIVING_MEMORY_EMBEDDING_INTEROP_THREADS", "TORCH_NUM_INTEROP_THREADS"),
)
def test_explicit_interop_thread_override_is_respected(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
) -> None:
    _clear_thread_env(monkeypatch)
    monkeypatch.setenv(env_var, "3")
    fake_torch = _FakeTorch(initial_threads=8, initial_interop_threads=16)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    _configure_embedding_cpu_threads()

    assert fake_torch.interop_set_calls == [3]
    assert fake_torch.get_num_interop_threads() == 3


def test_configure_default_cpu_thread_env_seeds_defaults_and_respects_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_thread_env(monkeypatch)
    assert configure_default_cpu_thread_env() == DEFAULT_EMBEDDING_CPU_THREADS
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        assert os.environ.get(var) == str(DEFAULT_EMBEDDING_CPU_THREADS)

    # Operator env var prevents seeding defaults.
    _clear_thread_env(monkeypatch)
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    assert configure_default_cpu_thread_env() is None
    assert os.environ.get("OMP_NUM_THREADS") == "6"
    assert "OPENBLAS_NUM_THREADS" not in os.environ
    assert "MKL_NUM_THREADS" not in os.environ


def test_early_import_bounds_openblas_threads_before_numpy() -> None:
    """Importing living_memory before numpy must keep OpenBLAS worker threads bounded."""

    env = dict(os.environ)
    for name in _THREAD_ENV_VARS:
        env.pop(name, None)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")

    code = (
        "import os, sys\n"
        "def _threads():\n"
        "    if sys.platform != 'linux':\n"
        "        return None\n"
        "    for line in open('/proc/self/status'):\n"
        "        if line.startswith('Threads:'):\n"
        "            return int(line.split()[1])\n"
        "    return None\n"
        "import living_memory.server\n"
        "import numpy as np\n"
        "assert os.environ.get('OPENBLAS_NUM_THREADS') == '2'\n"
        "assert os.environ.get('OMP_NUM_THREADS') == '2'\n"
        "assert os.environ.get('MKL_NUM_THREADS') == '2'\n"
        "t = _threads()\n"
        "if t is not None:\n"
        "    assert t <= 4, f'expected bounded threads after living_memory.server + numpy import, got {t}'\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


@pytest.mark.parametrize(
    "env_var",
    ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "OPENBLAS_NUM_THREADS"),
)
def test_operator_thread_env_vars_are_respected_and_not_overwritten(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env_var: str,
) -> None:
    _clear_thread_env(monkeypatch)
    monkeypatch.setenv(env_var, "6")
    fake_torch = _FakeTorch(initial_threads=6)
    observed: list[tuple[int, str | None]] = []
    model_dir = _install_fake_model_loader(monkeypatch, tmp_path, fake_torch, observed)

    LocalEmbeddingModel(model_name=str(model_dir)).warmup()

    assert fake_torch.set_calls == []
    assert fake_torch.get_num_threads() == 6
    assert observed == [(6, "false")]
    assert os.environ.get(env_var) == "6"


def test_explicit_living_memory_embedding_threads_override_applies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_thread_env(monkeypatch)
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_THREADS", "3")
    fake_torch = _FakeTorch(initial_threads=8)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    _configure_embedding_cpu_threads()

    assert fake_torch.set_calls == [3]
    assert fake_torch.get_num_threads() == 3
    assert os.environ.get("OMP_NUM_THREADS") == "8"


@pytest.mark.parametrize("bad_value", ("abc", "0", "-2", "2.5"))
def test_invalid_living_memory_embedding_threads_warns_and_falls_back_to_default(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    bad_value: str,
) -> None:
    _clear_thread_env(monkeypatch)
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_THREADS", bad_value)
    fake_torch = _FakeTorch(initial_threads=8)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with caplog.at_level(logging.WARNING, logger="living_memory.embeddings"):
        _configure_embedding_cpu_threads()

    assert fake_torch.set_calls == [DEFAULT_EMBEDDING_CPU_THREADS]
    assert fake_torch.get_num_threads() == DEFAULT_EMBEDDING_CPU_THREADS
    assert any("LIVING_MEMORY_EMBEDDING_THREADS" in record.message for record in caplog.records)


def test_tokenizers_parallelism_preserves_explicit_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_thread_env(monkeypatch)
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    fake_torch = _FakeTorch(initial_threads=8)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    _configure_embedding_cpu_threads()

    assert os.environ.get("TOKENIZERS_PARALLELISM") == "true"


def test_blas_thread_policy_caps_openblas_and_respects_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    from living_memory import embeddings as emb_module

    class _FakeLib:
        def __init__(self, api: str, num_threads: int) -> None:
            self.user_api = api
            self.num_threads = num_threads
            self.set_calls: list[int] = []

        def set_num_threads(self, count: int) -> None:
            self.set_calls.append(count)
            self.num_threads = count

    blas_lib = _FakeLib("blas", 16)
    omp_lib = _FakeLib("openmp", 16)

    class _FakeController:
        def __init__(self) -> None:
            self.lib_controllers = [blas_lib, omp_lib]

    fake_tp = types.SimpleNamespace(ThreadpoolController=_FakeController)
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_tp)

    _clear_thread_env(monkeypatch)
    monkeypatch.setattr(emb_module, "_BLAS_THREADS_CONFIGURED", False)
    emb_module._configure_blas_cpu_threads()
    assert blas_lib.num_threads == DEFAULT_EMBEDDING_CPU_THREADS
    assert omp_lib.num_threads == 16

    # Operator env var prevents capping.
    blas_lib.num_threads = 8
    blas_lib.set_calls.clear()
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")
    monkeypatch.setattr(emb_module, "_BLAS_THREADS_CONFIGURED", False)
    emb_module._configure_blas_cpu_threads()
    assert blas_lib.set_calls == []
    assert blas_lib.num_threads == 8

    # Explicit LIVING_MEMORY_EMBEDDING_THREADS applies.
    monkeypatch.setenv("LIVING_MEMORY_EMBEDDING_THREADS", "4")
    monkeypatch.setattr(emb_module, "_BLAS_THREADS_CONFIGURED", False)
    emb_module._configure_blas_cpu_threads()
    assert blas_lib.num_threads == 4

    # trim_process_heap is safe to call repeatedly.
    emb_module.trim_process_heap()


def test_model_embedding_dimension_prefers_new_api_without_future_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_thread_env(monkeypatch)
    model_dir = tmp_path / "modern-model"
    model_dir.mkdir()
    calls: list[str] = []

    class ModernModel:
        def __init__(self, _model_name: str) -> None:
            pass

        def get_embedding_dimension(self) -> int:
            calls.append("new")
            return 12

        def get_sentence_embedding_dimension(self) -> int:
            warnings.warn("deprecated", FutureWarning, stacklevel=2)
            calls.append("legacy")
            return 12

        def encode(self, _text: str, normalize_embeddings: bool = True) -> list[float]:
            assert normalize_embeddings is True
            return [1.0] + [0.0] * 11

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=ModernModel),
    )
    monkeypatch.delenv("LIVING_MEMORY_EMBEDDING_BACKEND", raising=False)
    monkeypatch.setattr(embeddings, "_MODEL_CACHE", {})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        first = LocalEmbeddingModel(model_name=str(model_dir))
        first.warmup()
        second = LocalEmbeddingModel(model_name=str(model_dir))
        second.warmup()

    assert first.dimensions == 12
    assert second.dimensions == 12
    assert calls == ["new", "new"]
    assert [w for w in caught if issubclass(w.category, FutureWarning)] == []


def test_model_embedding_dimension_falls_back_to_legacy_method() -> None:
    class LegacyModel:
        def get_sentence_embedding_dimension(self) -> int:
            return 7

    class EmptyModel:
        pass

    assert _model_embedding_dimension(LegacyModel()) == 7
    assert _model_embedding_dimension(EmptyModel()) is None


def test_real_local_model_bounds_torch_threads_without_future_warning() -> None:
    """Verify real torch/SentenceTransformer behavior in an isolated subprocess."""

    env = dict(os.environ)
    for name in _THREAD_ENV_VARS:
        env.pop(name, None)
    env["LIVING_MEMORY_EMBEDDING_BACKEND"] = "auto"

    code = (
        "import os, sys, warnings\n"
        "from living_memory.embeddings import (\n"
        "    DEFAULT_EMBEDDING_CPU_THREADS,\n"
        "    DEFAULT_EMBEDDING_INTEROP_THREADS,\n"
        "    LocalEmbeddingModel,\n"
        "    _resolve_local_model_source,\n"
        "    _sentence_transformers_installed,\n"
        ")\n"
        "if not _sentence_transformers_installed() or _resolve_local_model_source(LocalEmbeddingModel().model_name) is None:\n"
        "    sys.exit(77)\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always', FutureWarning)\n"
        "    first = LocalEmbeddingModel()\n"
        "    vec = first.embed('check default thread bound and warnings')\n"
        "    second = LocalEmbeddingModel()\n"
        "    second.warmup()\n"
        "import torch\n"
        "assert len(vec) == 384\n"
        "assert torch.get_num_threads() <= DEFAULT_EMBEDDING_CPU_THREADS, torch.get_num_threads()\n"
        "assert torch.get_num_interop_threads() <= DEFAULT_EMBEDDING_INTEROP_THREADS, torch.get_num_interop_threads()\n"
        "assert os.environ.get('TOKENIZERS_PARALLELISM') == 'false'\n"
        "future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]\n"
        "assert not future_warnings, [str(w.message) for w in future_warnings]\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode == 77:
        pytest.skip("local sentence-transformers model is not installed in this environment")
    assert completed.returncode == 0, completed.stderr or completed.stdout
