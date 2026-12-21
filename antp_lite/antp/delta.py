"""ANTP-Lite versioned delta engine (Section V-C, Fig. 6).

Maintains a versioned conversation context C^(v) at both client and server:
- Operations: APPEND, REPLACE, DROP, INTENT, SNAPSHOT, BACKFILL
- Applies deltas only when base == local_version
- Buffers out-of-order future deltas for a short reorder window (tau_r)
- Triggers CONTROL-class RESYNC when a version gap persists; restores via SNAPSHOT
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class DeltaOp:
    base_version: int
    new_version: int
    op: str  # APPEND | REPLACE | DROP | INTENT | SNAPSHOT | BACKFILL
    args: Dict[str, Any] = field(default_factory=dict)

    def to_bytes(self) -> bytes:
        return json.dumps(
            {
                "base": self.base_version,
                "ver": self.new_version,
                "op": self.op,
                "args": self.args,
            },
            separators=(",", ":"),
        ).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> "DeltaOp":
        obj = json.loads(data.decode("utf-8"))
        return cls(
            base_version=int(obj["base"]),
            new_version=int(obj["ver"]),
            op=str(obj["op"]),
            args=dict(obj.get("args", {})),
        )


class ContextStore:
    """Client-side authoritative versioned context that produces compact deltas."""

    def __init__(self, initial_turns: Optional[List[str]] = None) -> None:
        self.turns: List[str] = list(initial_turns) if initial_turns else []
        self.version: int = len(self.turns)

    def append(self, text: str) -> DeltaOp:
        base = self.version
        self.turns.append(text)
        self.version += 1
        return DeltaOp(base, self.version, "APPEND", {"text": text})

    def replace(self, start: int, end: int, text: str) -> DeltaOp:
        base = self.version
        self.turns[start:end] = [text]
        self.version += 1
        return DeltaOp(base, self.version, "REPLACE", {"span": [start, end], "text": text})

    def drop(self, start: int, end: int) -> DeltaOp:
        base = self.version
        del self.turns[start:end]
        self.version += 1
        return DeltaOp(base, self.version, "DROP", {"span": [start, end]})

    def snapshot_op(self) -> DeltaOp:
        return DeltaOp(
            base_version=0,
            new_version=self.version,
            op="SNAPSHOT",
            args={"turns": list(self.turns)},
        )

    def full_context_bytes(self) -> int:
        return len(json.dumps({"turns": self.turns}, separators=(",", ":")).encode("utf-8"))


class ContextReplica:
    """Server-side replica of the conversation context with gap buffering & resync."""

    def __init__(self, initial_turns: Optional[List[str]] = None, reorder_window_s: float = 0.25) -> None:
        self.turns: List[Any] = list(initial_turns) if initial_turns else []
        self.version: int = len(self.turns)
        self.pending: Dict[int, DeltaOp] = {}
        self.reorder_window_s = reorder_window_s
        self.gap_detected_at: Optional[float] = None
        self.resync_count: int = 0
        self.applied_count: int = 0
        self.duplicate_count: int = 0
        self.backfill_count: int = 0

    def on_delta(self, delta: DeltaOp, now: Optional[float] = None) -> str:
        """Process an incoming DeltaOp.

        Returns one of: 'applied', 'duplicate', 'buffered', 'snapshot_applied', 'backfilled'.
        """
        t = time.monotonic() if now is None else now

        if delta.op == "SNAPSHOT":
            self.turns = list(delta.args.get("turns", []))
            self.version = delta.new_version
            self.gap_detected_at = None
            self._flush_pending()
            return "snapshot_applied"

        if delta.op == "BACKFILL":
            target_ver = int(delta.args.get("target_ver", -1))
            exact_text = str(delta.args.get("text", ""))
            for idx, turn in enumerate(self.turns):
                if isinstance(turn, dict) and turn.get("kind") == "intent" and turn.get("ver") == target_ver:
                    self.turns[idx] = exact_text
                    self.backfill_count += 1
                    return "backfilled"
            return "duplicate"

        if delta.base_version == self.version:
            self._apply(delta)
            self.version = delta.new_version
            self.applied_count += 1
            self._flush_pending()
            if not self.pending:
                self.gap_detected_at = None
            return "applied"

        if delta.base_version < self.version:
            self.duplicate_count += 1
            return "duplicate"

        # base_version > self.version: gap detected
        self.pending[delta.base_version] = delta
        if self.gap_detected_at is None:
            self.gap_detected_at = t
        return "buffered"

    def needs_resync(self, now: Optional[float] = None) -> bool:
        """True if a version gap has persisted longer than tau_r."""
        if not self.pending or self.gap_detected_at is None:
            return False
        t = time.monotonic() if now is None else now
        return (t - self.gap_detected_at) >= self.reorder_window_s

    def mark_resync_sent(self, now: Optional[float] = None) -> None:
        self.resync_count += 1
        self.gap_detected_at = time.monotonic() if now is None else now

    def _apply(self, delta: DeltaOp) -> None:
        if delta.op == "APPEND":
            self.turns.append(delta.args["text"])
        elif delta.op == "REPLACE":
            i, j = delta.args["span"]
            self.turns[i:j] = [delta.args["text"]]
        elif delta.op == "DROP":
            i, j = delta.args["span"]
            del self.turns[i:j]
        elif delta.op == "INTENT":
            self.turns.append(
                {
                    "kind": "intent",
                    "ver": delta.new_version,
                    "matched_idx": delta.args.get("matched_idx"),
                    "matched_chunk": delta.args.get("matched_chunk"),
                    "similarity": delta.args.get("similarity"),
                    "bytes": delta.args.get("vector_bytes", 384),
                }
            )
        else:
            raise ValueError(f"Unknown delta op: {delta.op}")

    def _flush_pending(self) -> None:
        while self.version in self.pending:
            nxt = self.pending.pop(self.version)
            self._apply(nxt)
            self.version = nxt.new_version
            self.applied_count += 1

    def plain_turns(self) -> List[str]:
        out: List[str] = []
        for t in self.turns:
            if isinstance(t, dict) and t.get("kind") == "intent":
                out.append(
                    f"[INTENT v{t['ver']} -> chunk #{t['matched_idx']} "
                    f"(cos={t['similarity']:.2f}): {t['matched_chunk']}]"
                )
            else:
                out.append(str(t))
        return out

    def state_summary(self) -> dict:
        return {
            "version": self.version,
            "turn_count": len(self.turns),
            "pending_bases": sorted(self.pending.keys()),
            "resync_count": self.resync_count,
            "applied_count": self.applied_count,
            "backfill_count": self.backfill_count,
            "turns": self.plain_turns(),
        }
