"""Software emulated mobile link (Section IX, Table XIV).

Reproduces mobile link characteristics across all OSes without requiring root/tc netem:
- Good 4G:   RTT 40 ms,  loss 0.1%, rate 20 Mbit/s, 32 KB modem FIFO buffer
- Degraded:  RTT 150 ms, loss 2.0%, rate 2 Mbit/s,  32 KB modem FIFO buffer
- Cell edge: RTT 300 ms, loss 5.0%, rate 0.5 Mbit/s, 32 KB modem FIFO buffer
- Outage:    100% loss blackout for 3 s, then returns to Degraded

Models per-direction FIFO modem queueing (bufferbloat), serialization time (size / rate),
one-way propagation delay (RTT / 2), random packet loss, and on-demand outage injection.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import random
import time
from typing import Callable, Dict, Optional, Tuple


@dataclass(frozen=True)
class LinkProfile:
    name: str
    label: str
    rtt_ms: float
    loss_rate: float
    rate_mbps: float
    buffer_bytes: int = 32768
    outage_duration_s: float = 0.0

    @property
    def rate_bps(self) -> float:
        return self.rate_mbps * 1_000_000.0

    @property
    def rate_Bps(self) -> float:
        return self.rate_bps / 8.0

    @property
    def one_way_prop_s(self) -> float:
        return (self.rtt_ms / 1000.0) / 2.0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "rtt_ms": self.rtt_ms,
            "loss_rate": self.loss_rate,
            "rate_mbps": self.rate_mbps,
            "buffer_bytes": self.buffer_bytes,
            "outage_duration_s": self.outage_duration_s,
        }


PROFILES: Dict[str, LinkProfile] = {
    "good4g": LinkProfile(
        name="good4g",
        label="Good 4G (20 Mbps, 40 ms, 0.1% loss)",
        rtt_ms=40.0,
        loss_rate=0.001,
        rate_mbps=20.0,
        buffer_bytes=32768,
    ),
    "degraded": LinkProfile(
        name="degraded",
        label="Degraded (2 Mbps, 150 ms, 2% loss)",
        rtt_ms=150.0,
        loss_rate=0.02,
        rate_mbps=2.0,
        buffer_bytes=32768,
    ),
    "celledge": LinkProfile(
        name="celledge",
        label="Cell Edge (0.5 Mbps, 300 ms, 5% loss)",
        rtt_ms=300.0,
        loss_rate=0.05,
        rate_mbps=0.5,
        buffer_bytes=32768,
    ),
    "outage": LinkProfile(
        name="outage",
        label="3s Outage -> Degraded (2 Mbps, 150 ms, 2% loss)",
        rtt_ms=150.0,
        loss_rate=0.02,
        rate_mbps=2.0,
        buffer_bytes=32768,
        outage_duration_s=3.0,
    ),
}


class DirectionalPipe:
    """One direction of an emulated cellular link with a FIFO modem buffer."""

    def __init__(self, profile: LinkProfile, seed: int = 42) -> None:
        self.profile = profile
        self.rng = random.Random(seed)
        self.next_free_time: float = 0.0
        self.blackout_until: float = 0.0
        self.packets_in: int = 0
        self.packets_delivered: int = 0
        self.packets_dropped_loss: int = 0
        self.packets_dropped_buffer: int = 0
        self.packets_dropped_outage: int = 0
        self.bytes_in: int = 0
        self.bytes_delivered: int = 0
        self._drop_next_predicate: Optional[Callable[[bytes], bool]] = None
        self._drop_remaining: int = 0

    def set_profile(self, profile: LinkProfile) -> None:
        self.profile = profile

    def trigger_outage(self, duration_s: float = 3.0) -> float:
        now = time.monotonic()
        self.blackout_until = max(self.blackout_until, now + duration_s)
        return self.blackout_until

    def drop_next_matching(self, predicate: Callable[[bytes], bool], count: int = 1) -> None:
        """Drop the next `count` packets matching predicate (e.g. to demonstrate DELTA RESYNC)."""
        self._drop_next_predicate = predicate
        self._drop_remaining = max(1, count)

    def is_in_outage(self, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        return t < self.blackout_until

    def buffer_bytes_queued(self, now: Optional[float] = None) -> float:
        """Current bytes sitting in the lower-layer FIFO modem buffer."""
        t = time.monotonic() if now is None else now
        remaining_s = max(0.0, self.next_free_time - t)
        return min(float(self.profile.buffer_bytes), remaining_s * self.profile.rate_Bps)

    def drain_time_s(self, now: Optional[float] = None) -> float:
        t = time.monotonic() if now is None else now
        return max(0.0, self.next_free_time - t)

    def schedule_packet(self, data: bytes, allow_tail_drop: bool = True) -> Tuple[bool, float, str]:
        """Compute whether packet is delivered and its total delay (queue + tx + prop).

        Returns (delivered, total_delay_s, reason).
        """
        now = time.monotonic()
        size = len(data)
        self.packets_in += 1
        self.bytes_in += size

        if now < self.blackout_until:
            self.packets_dropped_outage += 1
            return False, 0.0, "outage"

        if self._drop_next_predicate is not None and self._drop_next_predicate(data):
            self._drop_remaining -= 1
            if self._drop_remaining <= 0:
                self._drop_next_predicate = None
            self.packets_dropped_loss += 1
            return False, 0.0, "injected_drop"

        if self.profile.loss_rate > 0.0 and self.rng.random() < self.profile.loss_rate:
            self.packets_dropped_loss += 1
            return False, 0.0, "random_loss"

        queued_now = self.buffer_bytes_queued(now)
        if allow_tail_drop and (queued_now + size) > self.profile.buffer_bytes * 1.25:
            self.packets_dropped_buffer += 1
            return False, 0.0, "buffer_overflow"

        start_tx = max(now, self.next_free_time)
        tx_time = size / max(1000.0, self.profile.rate_Bps)
        finish_tx = start_tx + tx_time
        self.next_free_time = finish_tx

        jitter = self.rng.uniform(-0.002, 0.002) if self.profile.rtt_ms >= 20 else 0.0
        deliver_at = finish_tx + max(0.001, self.profile.one_way_prop_s + jitter)
        total_delay = max(0.001, deliver_at - now)
        self.packets_delivered += 1
        self.bytes_delivered += size
        return True, total_delay, "ok"

    def stats(self) -> dict:
        now = time.monotonic()
        return {
            "buffer_bytes": round(self.buffer_bytes_queued(now), 1),
            "buffer_capacity": self.profile.buffer_bytes,
            "drain_time_ms": round(self.drain_time_s(now) * 1000.0, 1),
            "in_outage": self.is_in_outage(now),
            "outage_remaining_s": round(max(0.0, self.blackout_until - now), 2),
            "packets_in": self.packets_in,
            "packets_delivered": self.packets_delivered,
            "packets_dropped_loss": self.packets_dropped_loss,
            "packets_dropped_buffer": self.packets_dropped_buffer,
            "packets_dropped_outage": self.packets_dropped_outage,
            "bytes_in": self.bytes_in,
            "bytes_delivered": self.bytes_delivered,
        }


class EmulatedMobileLink:
    """Bidirectional emulated mobile link between client and server."""

    def __init__(self, profile_name: str = "degraded", seed: int = 42) -> None:
        self.profile = PROFILES[profile_name]
        self.uplink = DirectionalPipe(self.profile, seed=seed)
        self.downlink = DirectionalPipe(self.profile, seed=seed + 1000)

    def set_profile(self, profile_name: str) -> LinkProfile:
        self.profile = PROFILES[profile_name]
        self.uplink.set_profile(self.profile)
        self.downlink.set_profile(self.profile)
        return self.profile

    def trigger_outage(self, duration_s: float = 3.0) -> None:
        self.uplink.trigger_outage(duration_s)
        self.downlink.trigger_outage(duration_s)

    async def transmit_uplink(self, data: bytes, deliver_cb: Callable[[bytes], None]) -> str:
        ok, delay_s, reason = self.uplink.schedule_packet(data)
        if not ok:
            return reason

        async def _deliver() -> None:
            await asyncio.sleep(delay_s)
            deliver_cb(data)

        asyncio.create_task(_deliver())
        return reason

    async def transmit_downlink(self, data: bytes, deliver_cb: Callable[[bytes], None]) -> str:
        ok, delay_s, reason = self.downlink.schedule_packet(data)
        if not ok:
            return reason

        async def _deliver() -> None:
            await asyncio.sleep(delay_s)
            deliver_cb(data)

        asyncio.create_task(_deliver())
        return reason

    def stats(self) -> dict:
        return {
            "profile": self.profile.to_dict(),
            "uplink": self.uplink.stats(),
            "downlink": self.downlink.stats(),
        }
