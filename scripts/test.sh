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
_cleanup() {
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

"${PYTHON_BIN}" -m pytest "$@"
