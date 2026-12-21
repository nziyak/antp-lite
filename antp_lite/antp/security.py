"""ANTP-Lite security primitives (Section VIII, Table XIII).

Provides:
- Truncated HMAC-SHA256 frame authentication (via frame.unpack_frame)
- Per-stream 64-wide sliding replay window bitmap (IPsec/DTLS style)
- Explicit attack-crafting utilities for unit tests and live security demos
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .frame import Frame, HEADER_SIZE, TAG_SIZE, TrafficClass, unpack_frame

DEFAULT_SESSION_KEY = b"antp-lite-cse476-demo-session-key!"


@dataclass
class ReplayCheckResult:
    accepted: bool
    reason: str
    seq: int
    highest_before: Optional[int]
    highest_after: Optional[int]


class ReplayWindow:
    """64-wide sliding anti-replay window using a single 64-bit bitmap per stream."""

    def __init__(self, width: int = 64) -> None:
        if width <= 0 or width > 128:
            raise ValueError("Replay window width must be in 1..128")
        self.width = width
        self._mask = (1 << width) - 1
        self.highest: Optional[int] = None
        self.bitmap: int = 0
        self.accepted_count: int = 0
        self.rejected_replays: int = 0
        self.rejected_too_old: int = 0

    def check_and_update(self, seq: int) -> ReplayCheckResult:
        """Validate sequence number against sliding window and record it if accepted."""
        before = self.highest
        if self.highest is None:
            self.highest = seq
            self.bitmap = 1
            self.accepted_count += 1
            return ReplayCheckResult(True, "initial", seq, before, self.highest)

        if seq > self.highest:
            shift = seq - self.highest
            if shift >= self.width:
                self.bitmap = 1
            else:
                self.bitmap = ((self.bitmap << shift) | 1) & self._mask
            self.highest = seq
            self.accepted_count += 1
            return ReplayCheckResult(True, "new_highest", seq, before, self.highest)

        diff = self.highest - seq
        if diff >= self.width:
            self.rejected_too_old += 1
            return ReplayCheckResult(False, "too_old", seq, before, self.highest)

        if (self.bitmap >> diff) & 1:
            self.rejected_replays += 1
            return ReplayCheckResult(False, "replay", seq, before, self.highest)

        self.bitmap |= 1 << diff
        self.accepted_count += 1
        return ReplayCheckResult(True, "late_valid", seq, before, self.highest)

    def snapshot(self) -> dict:
        """Return a JSON-serializable view of the 64-slot replay window."""
        if self.highest is None:
            return {
                "width": self.width,
                "highest": None,
                "bitmap_hex": "0x0",
                "slots": [],
                "accepted_count": self.accepted_count,
                "rejected_replays": self.rejected_replays,
                "rejected_too_old": self.rejected_too_old,
            }
        low = max(0, self.highest - self.width + 1)
        slots = []
        for s in range(low, self.highest + 1):
            diff = self.highest - s
            seen = bool((self.bitmap >> diff) & 1)
            slots.append({"seq": s, "seen": seen})
        return {
            "width": self.width,
            "highest": self.highest,
            "window_min": low,
            "bitmap_hex": hex(self.bitmap),
            "slots": slots,
            "accepted_count": self.accepted_count,
            "rejected_replays": self.rejected_replays,
            "rejected_too_old": self.rejected_too_old,
        }


class SecurityGuard:
    """Verifies HMAC-SHA256 tags and per-stream 64-wide anti-replay windows."""

    def __init__(self, key: bytes = DEFAULT_SESSION_KEY, window_width: int = 64) -> None:
        self.key = key
        self.window_width = window_width
        self.windows: Dict[int, ReplayWindow] = {}
        self.dropped_hmac: int = 0
        self.dropped_replay: int = 0
        self.dropped_too_old: int = 0
        self.accepted_frames: int = 0

    def get_window(self, stream_id: int) -> ReplayWindow:
        win = self.windows.get(stream_id)
        if win is None:
            win = ReplayWindow(self.window_width)
            self.windows[stream_id] = win
        return win

    def verify(self, datagram: bytes) -> Tuple[Optional[Frame], str]:
        """Verify HMAC tag first (constant time), then check anti-replay window.

        Returns (frame, status_reason). frame is None when rejected.
        """
        frame = unpack_frame(datagram, self.key)
        if frame is None:
            self.dropped_hmac += 1
            return None, "hmac_mismatch"

        win = self.get_window(frame.stream_id)
        res = win.check_and_update(frame.seq)
        if not res.accepted:
            if res.reason == "replay":
                self.dropped_replay += 1
            else:
                self.dropped_too_old += 1
            return None, res.reason

        self.accepted_frames += 1
        return frame, res.reason

    def stats(self) -> dict:
        return {
            "accepted_frames": self.accepted_frames,
            "dropped_hmac": self.dropped_hmac,
            "dropped_replay": self.dropped_replay,
            "dropped_too_old": self.dropped_too_old,
            "streams": {str(sid): w.snapshot() for sid, w in self.windows.items()},
        }


# --- Attack crafting helpers (Table XIII) ---

def attack_spoof_priority(datagram: bytes, target_class: TrafficClass = TrafficClass.CONTROL) -> bytes:
    """Flip the class bits in byte 0 without knowing the session key."""
    buf = bytearray(datagram)
    buf[0] = (buf[0] & ~0x0C) | ((int(target_class) & 0x03) << 2)
    return bytes(buf)


def attack_tamper_payload(datagram: bytes) -> bytes:
    """Flip one bit in the payload (or header if payload is empty) without updating HMAC."""
    buf = bytearray(datagram)
    idx = HEADER_SIZE if len(buf) > HEADER_SIZE + TAG_SIZE else 4
    buf[idx] ^= 0x01
    return bytes(buf)


def attack_forge_wrong_key(datagram: bytes) -> bytes:
    """Replace the 16-byte tag with a forged tag (attacker does not have K)."""
    buf = bytearray(datagram)
    for i in range(len(buf) - TAG_SIZE, len(buf)):
        buf[i] ^= 0xA5
    return bytes(buf)
