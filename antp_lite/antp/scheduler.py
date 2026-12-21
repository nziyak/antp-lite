"""ANTP-Lite strict-priority scheduler & per-class loss recovery (Section VI-C & VI-D).

Maintains:
- Three FIFO queues: QC (CONTROL, P0), QD (DELTA, P1), QB (BULK, P2)
- BULK pause state machine: NORMAL -> PAUSED -> BURST -> NORMAL (Fig. 9)
- Per-class reliability (Table X):
  - CONTROL: ACK tracked, fast retransmit on NACK or short RTO at head of QC
  - DELTA:   ACK tracked, retransmit on NACK or RTO at head of QD
  - BULK:    best effort, no retransmission, blocked while PAUSED or BURST
- RFC 6298-style EWMA RTT estimator from ACK-echoed timestamps
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Deque, Dict, List, Optional, Tuple

from .frame import OpCode, TrafficClass


class SenderState(str, Enum):
    NORMAL = "NORMAL"
    PAUSED = "PAUSED"
    BURST = "BURST"


@dataclass
class QueuedMessage:
    traffic_class: TrafficClass
    op: OpCode
    stream_id: int
    context_ver: int
    payload: bytes
    ack_requested: bool = True
    compressed: bool = False
    is_retransmit: bool = False
    orig_seq: Optional[int] = None
    enqueued_at: float = field(default_factory=time.monotonic)
    meta: Dict[str, object] = field(default_factory=dict)


@dataclass
class InFlightFrame:
    seq: int
    orig_seq: int
    msg: QueuedMessage
    sent_at: float
    rto_s: float
    retransmits: int = 0


class RTTEstimator:
    """EWMA smoothed RTT & RTTVAR estimator (RFC 6298)."""

    def __init__(self, initial_rtt_s: float = 0.10) -> None:
        self.srtt_s: float = initial_rtt_s
        self.rttvar_s: float = initial_rtt_s / 2.0
        self.initialized: bool = False
        self.samples_ms: Deque[float] = deque(maxlen=64)

    def update(self, rtt_s: float) -> None:
        rtt_s = max(0.001, rtt_s)
        self.samples_ms.append(rtt_s * 1000.0)
        if not self.initialized:
            self.srtt_s = rtt_s
            self.rttvar_s = rtt_s / 2.0
            self.initialized = True
        else:
            alpha = 1.0 / 8.0
            beta = 1.0 / 4.0
            self.rttvar_s = (1.0 - beta) * self.rttvar_s + beta * abs(self.srtt_s - rtt_s)
            self.srtt_s = (1.0 - alpha) * self.srtt_s + alpha * rtt_s

    def rto(self, traffic_class: TrafficClass) -> float:
        if traffic_class == TrafficClass.CONTROL:
            # Shorter RTO for urgent CONTROL frames (Section VI-D)
            return max(0.06, min(1.5, 1.35 * self.srtt_s + 2.0 * self.rttvar_s))
        return max(0.12, min(3.0, 2.0 * self.srtt_s + 4.0 * self.rttvar_s))


class PriorityScheduler:
    """Strict-priority scheduler with proactive BULK pause and meaning-aware reliability."""

    def __init__(self, pause_timeout_s: float = 0.6) -> None:
        self.queues: Dict[TrafficClass, Deque[QueuedMessage]] = {
            TrafficClass.CONTROL: deque(),
            TrafficClass.DELTA: deque(),
            TrafficClass.BULK: deque(),
        }
        self.state: SenderState = SenderState.NORMAL
        self.pause_started_at: Optional[float] = None
        self.pause_timeout_s = pause_timeout_s
        self.burst_in_flight: bool = False

        self.rtt = RTTEstimator()
        self.in_flight: Dict[int, InFlightFrame] = {}  # orig_seq -> InFlightFrame
        self.seq_to_orig: Dict[int, int] = {}          # wire_seq -> orig_seq
        self.next_seq: int = 1

        # Delivery / loss accounting
        self.sent_count: int = 0
        self.acked_count: int = 0
        self.retransmit_count: int = 0
        self.nack_count: int = 0
        self.bytes_sent_window: Deque[Tuple[float, int]] = deque(maxlen=256)
        self.bytes_acked_window: Deque[Tuple[float, int]] = deque(maxlen=256)
        self.total_paused_s: float = 0.0
        self._last_state_ts: float = time.monotonic()

    @property
    def is_bulk_paused(self) -> bool:
        return self.state in (SenderState.PAUSED, SenderState.BURST)

    def _accumulate_pause_time(self, now: float) -> None:
        if self.state == SenderState.PAUSED:
            self.total_paused_s += max(0.0, now - self._last_state_ts)
        self._last_state_ts = now

    def set_pause(self, pause: bool, now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else now
        self._accumulate_pause_time(t)
        if pause:
            if self.state == SenderState.NORMAL:
                self.state = SenderState.PAUSED
                self.pause_started_at = t
        else:
            if self.state == SenderState.PAUSED:
                self.state = SenderState.NORMAL
                self.pause_started_at = None

    def tick(self, now: Optional[float] = None) -> List[QueuedMessage]:
        """Check false-alarm pause timeout and RTO expirations for CONTROL/DELTA."""
        t = time.monotonic() if now is None else now
        self._accumulate_pause_time(t)

        # False-alarm pause timeout (Fig. 9)
        if (
            self.state == SenderState.PAUSED
            and self.pause_started_at is not None
            and (t - self.pause_started_at) >= self.pause_timeout_s
        ):
            self.state = SenderState.NORMAL
            self.pause_started_at = None

        # Check if BURST finished
        if (
            self.state == SenderState.BURST
            and not self.queues[TrafficClass.CONTROL]
            and not self.queues[TrafficClass.DELTA]
            and not self.in_flight
        ):
            self.burst_in_flight = False
            self.state = SenderState.NORMAL
            self.pause_started_at = None

        # Check RTO expirations -> re-enqueue at head of QC / QD
        requeued: List[QueuedMessage] = []
        for orig_seq, entry in list(self.in_flight.items()):
            if (t - entry.sent_at) >= entry.rto_s:
                if entry.retransmits >= 8:
                    # Give up after excessive retransmissions to avoid infinite loops
                    self.in_flight.pop(orig_seq, None)
                    continue
                entry.retransmits += 1
                entry.sent_at = t
                entry.rto_s = min(2.0, entry.rto_s * 1.5)
                retx_msg = QueuedMessage(
                    traffic_class=entry.msg.traffic_class,
                    op=entry.msg.op,
                    stream_id=entry.msg.stream_id,
                    context_ver=entry.msg.context_ver,
                    payload=entry.msg.payload,
                    ack_requested=True,
                    compressed=entry.msg.compressed,
                    is_retransmit=True,
                    orig_seq=orig_seq,
                    enqueued_at=t,
                    meta=dict(entry.msg.meta),
                )
                self.queues[entry.msg.traffic_class].appendleft(retx_msg)
                self.retransmit_count += 1
                requeued.append(retx_msg)
        return requeued

    def enqueue(self, msg: QueuedMessage, now: Optional[float] = None) -> bool:
        """Enqueue a message. BULK admission is rejected/held only when explicitly gated."""
        t = time.monotonic() if now is None else now
        self._accumulate_pause_time(t)
        if msg.traffic_class in (TrafficClass.CONTROL, TrafficClass.DELTA):
            self.burst_in_flight = True
            self.state = SenderState.BURST
            self.pause_started_at = None
        self.queues[msg.traffic_class].append(msg)
        return True

    def dequeue(self, now: Optional[float] = None) -> Optional[Tuple[int, QueuedMessage]]:
        """Dequeue next message in strict priority order (CONTROL > DELTA > BULK).

        Returns (assigned_wire_seq, msg) or None if nothing eligible can leave.
        BULK never leaves while PAUSED or BURST.
        """
        t = time.monotonic() if now is None else now
        self._accumulate_pause_time(t)

        chosen: Optional[QueuedMessage] = None
        if self.queues[TrafficClass.CONTROL]:
            chosen = self.queues[TrafficClass.CONTROL].popleft()
        elif self.queues[TrafficClass.DELTA]:
            chosen = self.queues[TrafficClass.DELTA].popleft()
        elif self.queues[TrafficClass.BULK] and not self.is_bulk_paused:
            chosen = self.queues[TrafficClass.BULK].popleft()

        if chosen is None:
            return None

        seq = self.next_seq
        self.next_seq += 1
        self.sent_count += 1
        wire_size = len(chosen.payload) + 34
        self.bytes_sent_window.append((t, wire_size))

        if chosen.traffic_class in (TrafficClass.CONTROL, TrafficClass.DELTA) and chosen.ack_requested:
            orig_seq = chosen.orig_seq if chosen.orig_seq is not None else seq
            self.seq_to_orig[seq] = orig_seq
            if orig_seq not in self.in_flight:
                self.in_flight[orig_seq] = InFlightFrame(
                    seq=seq,
                    orig_seq=orig_seq,
                    msg=chosen,
                    sent_at=t,
                    rto_s=self.rtt.rto(chosen.traffic_class),
                )
            else:
                self.in_flight[orig_seq].seq = seq
                self.in_flight[orig_seq].sent_at = t

        return seq, chosen

    def on_ack(self, acked_seq: int, echoed_ts_ms: int, now_ms: int, now: Optional[float] = None) -> Optional[InFlightFrame]:
        """Process an ACK frame, updating RTT and retiring the in-flight entry."""
        t = time.monotonic() if now is None else now
        if echoed_ts_ms > 0 and now_ms >= echoed_ts_ms:
            rtt_s = (now_ms - echoed_ts_ms) / 1000.0
            if 0.0005 <= rtt_s <= 10.0:
                self.rtt.update(rtt_s)

        orig_seq = self.seq_to_orig.pop(acked_seq, acked_seq)
        entry = self.in_flight.pop(orig_seq, None)
        if entry is not None:
            self.acked_count += 1
            self.bytes_acked_window.append((t, len(entry.msg.payload) + 34))

        if (
            self.state == SenderState.BURST
            and not self.queues[TrafficClass.CONTROL]
            and not self.queues[TrafficClass.DELTA]
            and not self.in_flight
        ):
            self.burst_in_flight = False
            self.state = SenderState.NORMAL
            self.pause_started_at = None
        return entry

    def on_nack(self, missing_seq: int, now: Optional[float] = None) -> bool:
        """Immediate fast-retransmit of a missing CONTROL or DELTA frame at head of its queue."""
        t = time.monotonic() if now is None else now
        self.nack_count += 1
        orig_seq = self.seq_to_orig.get(missing_seq, missing_seq)
        entry = self.in_flight.get(orig_seq)
        if entry is None:
            return False
        if entry.msg.traffic_class == TrafficClass.BULK:
            return False
        entry.retransmits += 1
        entry.sent_at = t
        retx_msg = QueuedMessage(
            traffic_class=entry.msg.traffic_class,
            op=entry.msg.op,
            stream_id=entry.msg.stream_id,
            context_ver=entry.msg.context_ver,
            payload=entry.msg.payload,
            ack_requested=True,
            compressed=entry.msg.compressed,
            is_retransmit=True,
            orig_seq=orig_seq,
            enqueued_at=t,
            meta=dict(entry.msg.meta),
        )
        self.queues[entry.msg.traffic_class].appendleft(retx_msg)
        self.retransmit_count += 1
        return True

    def queue_bytes(self) -> Dict[str, int]:
        return {
            "CONTROL": sum(len(m.payload) + 34 for m in self.queues[TrafficClass.CONTROL]),
            "DELTA": sum(len(m.payload) + 34 for m in self.queues[TrafficClass.DELTA]),
            "BULK": sum(len(m.payload) + 34 for m in self.queues[TrafficClass.BULK]),
        }

    def estimated_delivered_bps(self, window_s: float = 2.0, now: Optional[float] = None) -> float:
        t = time.monotonic() if now is None else now
        cutoff = t - window_s
        recent = [b for ts, b in self.bytes_acked_window if ts >= cutoff]
        if not recent:
            return 2_000_000.0
        return (sum(recent) * 8.0) / max(0.1, window_s)

    def estimated_loss_rate(self) -> float:
        denom = max(1, self.sent_count)
        return min(1.0, self.retransmit_count / denom)

    def stats(self) -> dict:
        qb = self.queue_bytes()
        return {
            "state": self.state.value,
            "bulk_paused": self.is_bulk_paused,
            "queue_bytes": qb,
            "queue_lengths": {
                "CONTROL": len(self.queues[TrafficClass.CONTROL]),
                "DELTA": len(self.queues[TrafficClass.DELTA]),
                "BULK": len(self.queues[TrafficClass.BULK]),
            },
            "in_flight": len(self.in_flight),
            "srtt_ms": round(self.rtt.srtt_s * 1000.0, 2),
            "rttvar_ms": round(self.rtt.rttvar_s * 1000.0, 2),
            "sent_count": self.sent_count,
            "acked_count": self.acked_count,
            "retransmit_count": self.retransmit_count,
            "nack_count": self.nack_count,
            "loss_rate": round(self.estimated_loss_rate(), 4),
            "total_paused_s": round(self.total_paused_s, 3),
        }
