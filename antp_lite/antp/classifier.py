"""ANTP-Lite application-layer traffic classifier (Section V-B, Table V).

Conservative rule-first mapping:
- CONTROL (P0): tool_call, tool_result, cancel, ack, nack, resync, infer_start, infer_end
- DELTA   (P1): context_edit, snapshot
- BULK    (P2): history, log, attachment, backfill
- Unknown kinds default conservatively to CONTROL.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .frame import TrafficClass

DEFAULT_RULES: Dict[str, TrafficClass] = {
    # CONTROL (P0)
    "tool_call": TrafficClass.CONTROL,
    "tool_result": TrafficClass.CONTROL,
    "cancel": TrafficClass.CONTROL,
    "ack": TrafficClass.CONTROL,
    "nack": TrafficClass.CONTROL,
    "resync": TrafficClass.CONTROL,
    "infer_start": TrafficClass.CONTROL,
    "infer_end": TrafficClass.CONTROL,
    # DELTA (P1)
    "context_edit": TrafficClass.DELTA,
    "snapshot": TrafficClass.DELTA,
    # BULK (P2)
    "history": TrafficClass.BULK,
    "log": TrafficClass.BULK,
    "attachment": TrafficClass.BULK,
    "backfill": TrafficClass.BULK,
}


@dataclass(frozen=True)
class Classification:
    kind: str
    traffic_class: TrafficClass
    is_default_fallback: bool
    reason: str


class TrafficClassifier:
    """Maps agent message kinds to ANTP-Lite meaning-aware traffic classes."""

    def __init__(self, rules: Dict[str, TrafficClass] | None = None) -> None:
        self.rules: Dict[str, TrafficClass] = dict(DEFAULT_RULES)
        if rules:
            self.rules.update(rules)

    def classify(self, kind: str) -> TrafficClass:
        key = kind.strip().lower()
        return self.rules.get(key, TrafficClass.CONTROL)

    def classify_detailed(self, kind: str) -> Classification:
        key = kind.strip().lower()
        if key in self.rules:
            tc = self.rules[key]
            return Classification(
                kind=key,
                traffic_class=tc,
                is_default_fallback=False,
                reason=f"Rule table match: '{key}' -> {tc.name}",
            )
        return Classification(
            kind=key,
            traffic_class=TrafficClass.CONTROL,
            is_default_fallback=True,
            reason=f"Conservative fallback: unknown kind '{key}' -> CONTROL",
        )
