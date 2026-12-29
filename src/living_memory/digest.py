"""Bind literal selections to their direct inputs, independently of access stats."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from typing import Any

from .models import Node
from .scope import ScopePlan
from .storage import MemoryStore
from .source_text import PASSAGE_SEPARATOR


def _version(*fields: Any) -> str:
    return hashlib.blake2s(json.dumps(fields, separators=(",", ":")).encode(), digest_size=16).hexdigest()


def _source_version(node: Node | dict[str, Any]) -> str:
    def field(name: str) -> Any:
        return getattr(node, name) if isinstance(node, Node) else node[name]

    return _version(field("id"), field("scope"), field("level"), field("content"),
                    field("provenance").get("digest_version"))


def record_selections(
    provenance: dict[str, Any], scope: str, content: str, members: Sequence[Node],
    source_ids: Sequence[str], selections: Sequence[tuple[int, str, int]],
) -> None:
    """Store exclusive output ends and input offsets against the writer's ordered ids."""
    if not selections:
        provenance.pop("digest_version", None)
        provenance.pop("digest_spans", None)
        return
    slots = {key: i for i, key in enumerate(source_ids)}
    selected = {key for _, key, _ in selections}
    versions = {node.id: _source_version(node) for node in members if node.id in selected}
    spans = [[end, slots[key], offset, versions[key]] for end, key, offset in selections]
    provenance.update(digest_spans=spans, digest_version=_version(scope, content, spans))


def _passage_reference(
    digest: Node, version: str, passage: str, start: int | None,
) -> tuple[str, int, str] | None:
    """Resolve one occurrence inside one copied range. Never replay a historical choice."""
    spans = digest.provenance.get("digest_spans")
    if (not isinstance(spans, list) or version != digest.provenance.get("digest_version")
            or version != _version(digest.scope, digest.content, spans)):
        return None
    if start is None:
        start = digest.content.find(passage)
        if digest.content.find(passage, start + 1) >= 0:
            return None
    if start < 0 or not digest.content.startswith(passage, start):
        return None
    sources = digest.materializer_sources
    left = 0
    for end, slot, offset, source_version in spans:
        if left <= start and start + len(passage) <= end and 0 <= slot < len(sources):
            return sources[slot], offset + start - left, source_version
        left = end + len(PASSAGE_SEPARATOR)
    return None


def passage_source(
    store: MemoryStore, plan: ScopePlan, node_id: str, version: str, passage: str, start: int | None,
) -> tuple[dict[str, Any], int] | None:
    """Read only the digest and its selected input within the caller's snapshot."""
    def admitted(key: str) -> bool:
        return not plan.restricted or plan.allows(store.get_node_scopes([key]).get(key, ""))

    if not admitted(node_id):
        return None
    digest = store.get_nodes([node_id], include_embedding=False).get(node_id)
    if not digest:
        return None
    ref = _passage_reference(digest, version, passage, start)
    if ref is None:
        return None
    key, offset, expected = ref
    if not admitted(key):
        return None
    source = store.get_node_knowledge([key], history=False).get(key)
    if not source or _source_version(source) != expected or not source["content"].startswith(passage, offset):
        return None
    return source, offset
