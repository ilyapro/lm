"""Checkout-local bootstrap for the src-layout living_memory package."""


def _bootstrap():
    import os
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parent.parent
    src = str(root / "src")
    package = root / "src" / "living_memory"
    __path__[:] = [str(package)]

    override = os.environ.get("LIVING_MEMORY_DEPS_DIR")
    deps = os.path.abspath(override or root / ".cache" / "python-deps")
    paths = [os.path.abspath(p) for p in sys.path]
    if src not in paths:
        sys.path.insert(0, src)
        paths.insert(0, src)
    # PYTHONPATH=src:dependencies is self-contained, src alone needs the cache.
    supplied = [os.path.abspath(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    if (override or src not in supplied[:-1]) and os.path.isdir(deps):
        position = paths.index(src) + 1
        if deps not in paths:
            sys.path.insert(position, deps)
        elif override and paths.index(deps) > position:
            sys.path.insert(position, sys.path.pop(paths.index(deps)))

    init = package / "__init__.py"
    exec(compile(init.read_bytes(), str(init), "exec", dont_inherit=True), globals())


_bootstrap()
del _bootstrap
