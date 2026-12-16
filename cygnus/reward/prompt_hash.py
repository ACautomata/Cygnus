"""Canonical-JSON SHA-256 hashing for versioned scoring requests.

One collaborator owns the hash shape shared by the reflective rubric, the
confidence request paths, and the arm's template provenance: canonical JSON
with sorted-free insertion order, ``ensure_ascii=False``, compact separators,
UTF-8 encoding, and SHA-256 hex digest. The digest is byte-identical to the
previous module-level helpers.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from cygnus.reward.rubric import ChatTurn


class RequestPromptHash:
    """Hashes a complete message list or a rubric payload canonically."""

    def messages(self, messages: Sequence[ChatTurn]) -> str:
        """Hash a complete message list, including the system context."""
        return self.payload(
            [
                {"role": turn.role, "content": turn.content}
                for turn in messages
            ]
        )

    def payload(self, payload: Any) -> str:
        """Hash one JSON-serializable payload with the canonical encoding."""
        canonical = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
