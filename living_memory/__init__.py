"""Checkout-local bootstrap for the src-layout living_memory package."""

import os
from pathlib import Path
import sys

_repo_root = Path(__file__).resolve().parent.parent
_src_dir = _repo_root / "src"
_src_package = _src_dir / "living_memory"
_src_init = _src_package / "__init__.py"

if _src_package.exists():
    __path__[:] = [str(_src_package)]

_src_str = str(_src_dir)
_src_abs = os.path.abspath(_src_str)
_src_in_path = any(
    entry and os.path.abspath(entry) == _src_abs for entry in sys.path
)
if _src_dir.exists() and not _src_in_path:
    sys.path.insert(0, _src_str)

_deps_env = os.environ.get("LIVING_MEMORY_DEPS_DIR")
if _deps_env:
    _deps_dir = Path(_deps_env)
elif not _src_in_path:
    _deps_dir = _repo_root / ".cache" / "python-deps"
else:
    _deps_dir = None

if _deps_dir is not None and _deps_dir.exists():
    _deps_str = str(_deps_dir)
    _deps_abs = os.path.abspath(_deps_str)
    _insert_at = next(
        (
            i + 1
            for i, entry in enumerate(sys.path)
            if entry and os.path.abspath(entry) == _src_abs
        ),
        0,
    )
    _deps_idx = next(
        (
            i
            for i, entry in enumerate(sys.path)
            if entry and os.path.abspath(entry) == _deps_abs
        ),
        None,
    )
    if _deps_idx is None:
        sys.path.insert(_insert_at, _deps_str)
    elif _deps_env and _deps_idx > _insert_at:
        sys.path.insert(_insert_at, sys.path.pop(_deps_idx))

_code = compile(_src_init.read_bytes(), str(_src_init), "exec", dont_inherit=True)
for _name in (
    "os",
    "Path",
    "sys",
    "_repo_root",
    "_src_dir",
    "_src_package",
    "_src_init",
    "_src_str",
    "_src_abs",
    "_src_in_path",
    "_deps_env",
    "_deps_dir",
    "_deps_str",
    "_deps_abs",
    "_insert_at",
    "_deps_idx",
):
    globals().pop(_name, None)
del _name
exec(_code, globals())
del _code
