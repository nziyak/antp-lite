"""Real asyncio UDP transport endpoints for ANTP-Lite client and server (Section X).

Both endpoints open real localhost UDP sockets (127.0.0.1) and exchange packed binary
ANTP-Lite frames (18 B header + payload + 16 B HMAC-SHA256 tag) routed through a UDP
proxy that enforces the EmulatedMobileLink (rate cap, 32 KB modem FIFO buffer, RTT,
packet loss, and 3 s outage blackouts).
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import json
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from .classifier import TrafficClassifier
from .delta import ContextReplica, ContextStore, DeltaOp
from .frame import (
    Frame,
    MAX_PAYLOAD_BYTES,
    OpCode,
    OVERHEAD_BYTES,
    TrafficClass,
    chunk_payload,
    inspect_header_unverified,
    pack_frame,
)
from .link_emulator import EmulatedMobileLink, PROFILES
from .predictor import MLBurstPredictor
from .scheduler import PriorityScheduler, QueuedMessage
from .security import DEFAULT_SESSION_KEY, SecurityGuard
from .semantic import SemanticCodec

DEFAULT_SHARED_MEMORY = [
    "User wants to book a high-speed train (YHT) from Gebze to Ankara tomorrow morning.",
    "Seat preference: window seat in a quiet carriage with power outlet and flexible refund.",
    "Passenger profile: student discount eligible, prefers direct trains between 08:00 and 11:00.",
    "Fallback option: if morning trains are full, consider afternoon departures or business class.",
    "Travel policy: keep ticket price under 800 TRY and send e-ticket summary to email.",
    "Previous search results: YHT-81004 (09:40 -> 13:25, 540 TRY), YHT-81006 (11:15 -> 15:00, 540 TRY).",
    "Booking confirmation workflow: verify seat availability, hold ticket, then confirm payment.",
]


def execute_agent_tool(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic tool executor representing the agent server (Section IV-D walkthrough)."""
    name = tool_name.strip().lower()
    if name == "search_trains":
        origin = args.get("from", "Gebze")
        dest = args.get("to", "Ankara")
        return {
            "tool": "search_trains",
            "status": "ok",
            "route": f"{origin} -> {dest}",
            "trains": [
                {"id": "YHT-81004", "dep": "09:40", "arr": "13:25", "price_try": 540, "window_seats": 4},
                {"id": "YHT-81006", "dep": "11:15", "arr": "15:00", "price_try": 540, "window_seats": 11},
                {"id": "YHT-81008", "dep": "14:20", "arr": "18:05", "price_try": 610, "window_seats": 7},
            ],
        }
    if name == "check_seat":
        train_id = args.get("train_id", "YHT-81004")
        pref = args.get("preference", "window")
        return {
            "tool": "check_seat",
            "status": "ok",
            "train_id": train_id,
            "seat": "Car 3 · 12A (Window, Quiet Zone)",
            "preference_matched": pref,
            "available": True,
        }
    if name == "hold_ticket":
        return {
            "tool": "hold_ticket",
            "status": "ok",
            "hold_id": "HLD-476-940A",
            "train_id": args.get("train_id", "YHT-81004"),
            "seat": args.get("seat", "3-12A"),
            "expires_in_s": 600,
        }
    if name == "confirm_booking":
        return {
            "tool": "confirm_booking",
            "status": "confirmed",
            "pnr": "GTU-YHT-2026",
            "train_id": args.get("train_id", "YHT-81004"),
            "seat": args.get("seat", "3-12A"),
            "price_try": 540,
        }
    return {
        "tool": tool_name,
        "status": "ok",
        "echo_args": args,
    }


def _now_ms() -> int:
    return int(time.monotonic() * 1000) & 0xFFFFFFFF


class _UDPProtocol(asyncio.DatagramProtocol):
    def __init__(self, on_datagram: Callable[[bytes, Tuple[str, int]], None]) -> None:
        self.on_datagram = on_datagram
        self.transport: Optional[asyncio.DatagramTransport] = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self.transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, addr: Tuple[str, int]) -> None:
        self.on_datagram(data, addr)


class UDPLinkProxy:
    """Real UDP forwarder sitting between client and server to enforce EmulatedMobileLink."""

    def __init__(self, link: EmulatedMobileLink, server_addr: Tuple[str, int]) -> None:
        self.link = link
        self.server_addr = server_addr
        self.client_addr: Optional[Tuple[str, int]] = None
        self.transport: Optional[asyncio.DatagramTransport] = None
        self.addr: Optional[Tuple[str, int]] = None
        self.events: Deque[dict] = deque(maxlen=200)

    async def start(self) -> Tuple[str, int]:
        loop = asyncio.get_running_loop()
        transport, _ = await loop.create_datagram_endpoint(
            lambda: _UDPProtocol(self._on_datagram),
            local_addr=("127.0.0.1", 0),
        )
        self.transport = transport  # type: ignore[assignment]
        self.addr = transport.get_extra_info("sockname")
        return self.addr  # type: ignore[return-value]

    def close(self) -> None:
        if self.transport is not None:
            self.transport.close()
            self.transport = None

    def _on_datagram(self, data: bytes, addr: Tuple[str, int]) -> None:
        if self.transport is None:
            return
        hdr = inspect_header_unverified(data)
        if addr == self.server_addr:
            if self.client_addr is None:
                return
            dest = self.client_addr
            asyncio.create_task(self._forward("downlink", data, dest, hdr))
        else:
            self.client_addr = addr
            asyncio.create_task(self._forward("uplink", data, self.server_addr, hdr))

    async def _forward(
        self, direction: str, data: bytes, dest: Tuple[str, int], hdr: Optional[dict]
    ) -> None:
        def _deliver(pkt: bytes) -> None:
            if self.transport is not None and not self.transport.is_closing():
                self.transport.sendto(pkt, dest)

        if direction == "uplink":
            reason = await self.link.transmit_uplink(data, _deliver)
        else:
            reason = await self.link.transmit_downlink(data, _deliver)

        if reason != "ok":
            self.events.append(
                {
                    "ts": round(time.time(), 3),
                    "direction": direction,
                    "status": f"dropped:{reason}",
                    "header": hdr,
                }
            )


class ANTPServer:
    """Real asyncio UDP ANTP-Lite server (security verify -> dispatch -> delta/semantic -> tool)."""

    def __init__(
        self,
        key: bytes = DEFAULT_SESSION_KEY,
        shared_memory: Optional[List[str]] = None,
        reorder_window_s: float = 0.20,
    ) -> None:
        self.key = key
        self.security = SecurityGuard(key=key, window_width=64)
        self.replica = ContextReplica(reorder_window_s=reorder_window_s)
        self.semantic = SemanticCodec(use_pretrained=False)
        self.semantic.ensure_memory_chunks(shared_memory or DEFAULT_SHARED_MEMORY)

        self.transport: Optional[asyncio.DatagramTransport] = None
        self.addr: Optional[Tuple[str, int]] = None
        self.server_seq: int = 10000
        self.expected_reliable_seq: Dict[int, int] = {}
        self.last_client_addr: Optional[Tuple[str, int]] = None
        self.logs: Deque[dict] = deque(maxlen=250)
        self._resync_task: Optional[asyncio.Task] = None

    async def start(self) -> Tuple[str, int]:
        loop = asyncio.get_running_loop()
        transport, _ = await loop.create_datagram_endpoint(
            lambda: _UDPProtocol(self._on_datagram),
            local_addr=("127.0.0.1", 0),
        )
        self.transport = transport  # type: ignore[assignment]
        self.addr = transport.get_extra_info("sockname")
        self._resync_task = asyncio.create_task(self._resync_loop())
        return self.addr  # type: ignore[return-value]

    def close(self) -> None:
        if self._resync_task is not None:
            self._resync_task.cancel()
            self._resync_task = None
        if self.transport is not None:
            self.transport.close()
            self.transport = None

    def _next_seq(self) -> int:
        s = self.server_seq
        self.server_seq += 1
        return s

    def _send_frame(
        self,
        addr: Tuple[str, int],
        cls: TrafficClass,
        op: OpCode,
        stream_id: int,
        payload: bytes,
        context_ver: int = 0,
        ts_ms: Optional[int] = None,
        ack: bool = False,
    ) -> bytes:
        seq = self._next_seq()
        raw = pack_frame(
            cls=cls,
            op=op,
            stream_id=stream_id,
            seq=seq,
            context_ver=context_ver,
            timestamp_ms=_now_ms() if ts_ms is None else ts_ms,
            payload=payload,
            key=self.key,
            ack=ack,
        )
        if self.transport is not None and not self.transport.is_closing():
            self.transport.sendto(raw, addr)
        return raw

    async def _resync_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(0.05)
                if self.last_client_addr is not None and self.replica.needs_resync():
                    self.replica.mark_resync_sent()
                    payload = json.dumps({"have_version": self.replica.version}).encode("utf-8")
                    self._send_frame(
                        self.last_client_addr,
                        TrafficClass.CONTROL,
                        OpCode.RESYNC,
                        stream_id=1,
                        payload=payload,
                        context_ver=self.replica.version,
                    )
                    self.logs.append(
                        {
                            "ts": round(time.time(), 3),
                            "side": "server",
                            "event": "resync_requested",
                            "detail": f"Gap persisted -> sent CONTROL RESYNC (have v{self.replica.version})",
                        }
                    )
        except asyncio.CancelledError:
            return

    def _on_datagram(self, data: bytes, addr: Tuple[str, int]) -> None:
        self.last_client_addr = addr
        raw_hdr = inspect_header_unverified(data)
        frame, status = self.security.verify(data)
        if frame is None:
            self.logs.append(
                {
                    "ts": round(time.time(), 3),
                    "side": "server",
                    "event": "security_drop",
                    "reason": status,
                    "header": raw_hdr,
                    "detail": f"Dropped datagram ({status}) before scheduling",
                }
            )
            return

        # Send ACK echoing client timestamp for RTT sampling when ACK requested
        if frame.ack_requested and frame.op not in (OpCode.ACK, OpCode.NACK):
            ack_payload = json.dumps({"ack_seq": frame.seq}).encode("utf-8")
            self._send_frame(
                addr,
                TrafficClass.CONTROL,
                OpCode.ACK,
                stream_id=frame.stream_id,
                payload=ack_payload,
                context_ver=self.replica.version,
                ts_ms=frame.timestamp_ms,
                ack=False,
            )

        # Gap detection for reliable classes -> immediate NACK
        if frame.traffic_class in (TrafficClass.CONTROL, TrafficClass.DELTA) and frame.op in (
            OpCode.DATA,
            OpCode.INTENT,
        ):
            exp = self.expected_reliable_seq.get(frame.stream_id)
            if exp is not None and frame.seq > exp:
                for missing in range(exp, min(frame.seq, exp + 4)):
                    nack_payload = json.dumps({"missing_seq": missing}).encode("utf-8")
                    self._send_frame(
                        addr,
                        TrafficClass.CONTROL,
                        OpCode.NACK,
                        stream_id=frame.stream_id,
                        payload=nack_payload,
                        ts_ms=frame.timestamp_ms,
                    )
            self.expected_reliable_seq[frame.stream_id] = max(
                frame.seq + 1, self.expected_reliable_seq.get(frame.stream_id, 0)
            )

        # Dispatch by traffic class
        if frame.traffic_class == TrafficClass.CONTROL:
            self._handle_control(frame, addr)
        elif frame.traffic_class == TrafficClass.DELTA:
            self._handle_delta(frame, addr)
        else:
            self._handle_bulk(frame)

    def _handle_control(self, frame: Frame, addr: Tuple[str, int]) -> None:
        if frame.op != OpCode.DATA:
            return
        try:
            body = json.loads(frame.payload.decode("utf-8"))
        except Exception:
            return
        kind = body.get("kind")
        if kind == "tool_call":
            call_id = body.get("call_id", str(frame.seq))
            tool_name = body.get("tool", "unknown")
            args = body.get("args", {})
            result = execute_agent_tool(tool_name, args)
            resp = json.dumps(
                {"kind": "tool_result", "call_id": call_id, "result": result},
                separators=(",", ":"),
            ).encode("utf-8")[:MAX_PAYLOAD_BYTES]
            self._send_frame(
                addr,
                TrafficClass.CONTROL,
                OpCode.DATA,
                stream_id=frame.stream_id,
                payload=resp,
                context_ver=self.replica.version,
                ts_ms=frame.timestamp_ms,
                ack=False,
            )
            self.logs.append(
                {
                    "ts": round(time.time(), 3),
                    "side": "server",
                    "event": "tool_executed",
                    "class": "CONTROL",
                    "seq": frame.seq,
                    "wire_size": frame.wire_size,
                    "detail": f"Executed CONTROL tool_call {tool_name}({args}) -> returned tool_result",
                }
            )

    def _handle_delta(self, frame: Frame, addr: Tuple[str, int]) -> None:
        if frame.op == OpCode.INTENT:
            idx, sim, matched_chunk = self.semantic.decode_intent(frame.payload)
            base_ver = max(0, frame.context_ver - 1)
            delta = DeltaOp(
                base_version=base_ver,
                new_version=frame.context_ver,
                op="INTENT",
                args={
                    "matched_idx": idx,
                    "matched_chunk": matched_chunk,
                    "similarity": round(sim, 3),
                    "vector_bytes": len(frame.payload),
                },
            )
            outcome = self.replica.on_delta(delta)
            self.logs.append(
                {
                    "ts": round(time.time(), 3),
                    "side": "server",
                    "event": f"intent_{outcome}",
                    "class": "DELTA",
                    "op": "INTENT",
                    "seq": frame.seq,
                    "ctx_ver": frame.context_ver,
                    "wire_size": frame.wire_size,
                    "detail": f"Decoded 384 B INTENT v{base_ver}->v{frame.context_ver} -> chunk #{idx} (cos={sim:.2f}) [{outcome}]",
                }
            )
            return

        try:
            delta = DeltaOp.from_bytes(frame.payload)
        except Exception:
            return
        outcome = self.replica.on_delta(delta)
        self.logs.append(
            {
                "ts": round(time.time(), 3),
                "side": "server",
                "event": f"delta_{outcome}",
                "class": "DELTA",
                "op": delta.op,
                "seq": frame.seq,
                "ctx_ver": delta.new_version,
                "wire_size": frame.wire_size,
                "detail": f"DELTA {delta.op} v{delta.base_version}->v{delta.new_version} [{outcome}]",
            }
        )

    def _handle_bulk(self, frame: Frame) -> None:
        try:
            obj = json.loads(frame.payload.decode("utf-8"))
            if isinstance(obj, dict) and obj.get("op") == "BACKFILL":
                delta = DeltaOp(
                    base_version=0,
                    new_version=self.replica.version,
                    op="BACKFILL",
                    args={"target_ver": obj.get("target_ver"), "text": obj.get("text", "")},
                )
                outcome = self.replica.on_delta(delta)
                self.logs.append(
                    {
                        "ts": round(time.time(), 3),
                        "side": "server",
                        "event": f"bulk_{outcome}",
                        "class": "BULK",
                        "seq": frame.seq,
                        "wire_size": frame.wire_size,
                        "detail": f"BULK backfill replaced INTENT v{obj.get('target_ver')} with exact text",
                    }
                )
                return
        except Exception:
            pass
        self.logs.append(
            {
                "ts": round(time.time(), 3),
                "side": "server",
                "event": "bulk_received",
                "class": "BULK",
                "seq": frame.seq,
                "wire_size": frame.wire_size,
                "detail": f"Received BULK frame seq={frame.seq} ({frame.wire_size} B)",
            }
        )


@dataclass
class StackConfig:
    name: str
    use_priority: bool = True
    use_predictor: bool = True
    use_delta: bool = True
    use_semantic: bool = True


ABLATIONS: Dict[str, StackConfig] = {
    "A0": StackConfig("A0", use_priority=True, use_predictor=False, use_delta=False, use_semantic=False),
    "A1": StackConfig("A1", use_priority=True, use_predictor=True, use_delta=False, use_semantic=False),
    "A2": StackConfig("A2", use_priority=True, use_predictor=False, use_delta=True, use_semantic=True),
    "A3": StackConfig("A3", use_priority=True, use_predictor=True, use_delta=True, use_semantic=True),
}


class ANTPClient:
    """Real asyncio UDP ANTP-Lite client implementing the full client stack (Fig. 3)."""

    def __init__(
        self,
        proxy_addr: Tuple[str, int],
        link: EmulatedMobileLink,
        key: bytes = DEFAULT_SESSION_KEY,
        ablation: str = "A3",
        theta: float = 0.35,
    ) -> None:
        self.proxy_addr = proxy_addr
        self.link = link
        self.key = key
        self.config = ABLATIONS[ablation]

        self.classifier = TrafficClassifier()
        self.context = ContextStore()
        self.semantic = SemanticCodec(use_pretrained=False)
        self.scheduler = PriorityScheduler()
        self.predictor = MLBurstPredictor(theta=theta)
        self.predictor.train_offline()
        self.predictor.force_link_hint(
            link.profile.rate_bps, link.profile.loss_rate, link.profile.rtt_ms
        )
        self.security = SecurityGuard(key=key, window_width=64)

        self.transport: Optional[asyncio.DatagramTransport] = None
        self._pump_task: Optional[asyncio.Task] = None
        self._pred_task: Optional[asyncio.Task] = None
        self._pending_calls: Dict[str, asyncio.Future] = {}
        self._call_counter: int = 0

        self.inference_started_at: Optional[float] = None
        self.frames_log: Deque[dict] = deque(maxlen=250)
        self.last_raw_datagram: Optional[bytes] = None
        self.total_control_delta_bytes: int = 0
        self.total_bulk_bytes: int = 0
        self.semantic_saved_bytes: int = 0
        self.resync_snapshots_sent: int = 0

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        transport, _ = await loop.create_datagram_endpoint(
            lambda: _UDPProtocol(self._on_datagram),
            local_addr=("127.0.0.1", 0),
        )
        self.transport = transport  # type: ignore[assignment]
        self._pump_task = asyncio.create_task(self._pump_loop())
        self._pred_task = asyncio.create_task(self._predictor_loop())

    def close(self) -> None:
        for t in (self._pump_task, self._pred_task):
            if t is not None:
                t.cancel()
        if self.transport is not None:
            self.transport.close()
            self.transport = None

    def set_ablation(self, ablation: str) -> None:
        self.config = ABLATIONS[ablation]
        if not self.config.use_predictor:
            self.scheduler.set_pause(False)

    def set_theta(self, theta: float) -> None:
        self.predictor.theta = max(0.05, min(0.95, float(theta)))

    def notify_inference_start(self) -> None:
        self.inference_started_at = time.monotonic()

    def notify_inference_end(self) -> float:
        if self.inference_started_at is None:
            return 0.0
        dur = time.monotonic() - self.inference_started_at
        self.inference_started_at = None
        self.predictor.record_inference_duration(dur)
        return dur

    async def _predictor_loop(self) -> None:
        """Runs every 50 ms (Section VI-E)."""
        try:
            while True:
                await asyncio.sleep(0.05)
                elapsed = (
                    (time.monotonic() - self.inference_started_at)
                    if self.inference_started_at is not None
                    else 0.0
                )
                qb = self.scheduler.queue_bytes()
                lower_buf = self.link.uplink.buffer_bytes_queued()
                dec = self.predictor.predict(
                    srtt_ms=self.link.profile.rtt_ms if not self.scheduler.rtt.initialized else self.scheduler.rtt.srtt_s * 1000.0,
                    rttvar_ms=self.scheduler.rtt.rttvar_s * 1000.0,
                    loss_rate=max(self.link.profile.loss_rate, self.scheduler.estimated_loss_rate()),
                    delivered_bps=self.link.profile.rate_bps,
                    lower_buf_bytes=lower_buf,
                    elapsed_infer_s=elapsed,
                    qc_bytes=qb["CONTROL"],
                    qd_bytes=qb["DELTA"],
                    qb_bytes=qb["BULK"],
                    burst_in_flight=self.scheduler.burst_in_flight,
                    update_degraded=True,
                )
                if self.config.use_predictor and self.inference_started_at is not None:
                    self.scheduler.set_pause(dec.pause_bulk)
        except asyncio.CancelledError:
            return

    async def _pump_loop(self) -> None:
        """Pumps queued frames from PriorityScheduler onto the real UDP socket."""
        try:
            while True:
                self.scheduler.tick()
                # Pace BULK slightly so we don't instantaneously overflow modem buffer
                while True:
                    if self.transport is None or self.transport.is_closing():
                        break
                    # Check if only BULK is waiting and modem buffer is already near full
                    has_urgent = bool(
                        self.scheduler.queues[TrafficClass.CONTROL]
                        or self.scheduler.queues[TrafficClass.DELTA]
                    )
                    if not has_urgent:
                        if self.scheduler.is_bulk_paused:
                            break
                        if self.link.uplink.buffer_bytes_queued() >= self.link.profile.buffer_bytes * 0.9:
                            break

                    popped = self.scheduler.dequeue()
                    if popped is None:
                        break
                    seq, msg = popped
                    raw = pack_frame(
                        cls=msg.traffic_class,
                        op=msg.op,
                        stream_id=msg.stream_id,
                        seq=seq,
                        context_ver=msg.context_ver,
                        timestamp_ms=_now_ms(),
                        payload=msg.payload,
                        key=self.key,
                        ack=msg.ack_requested,
                        comp=msg.compressed,
                    )
                    self.last_raw_datagram = raw
                    self.transport.sendto(raw, self.proxy_addr)

                    if msg.traffic_class in (TrafficClass.CONTROL, TrafficClass.DELTA):
                        self.total_control_delta_bytes += len(raw)
                    else:
                        self.total_bulk_bytes += len(raw)

                    self.frames_log.append(
                        {
                            "ts": round(time.time(), 3),
                            "dir": "tx",
                            "class": msg.traffic_class.name,
                            "op": msg.op.name,
                            "seq": seq,
                            "ctx_ver": msg.context_ver,
                            "wire_size": len(raw),
                            "payload_len": len(msg.payload),
                            "compressed": msg.compressed,
                            "retransmit": msg.is_retransmit,
                            "header_hex": raw[:18].hex(" "),
                            "tag_hex": raw[-16:].hex(" "),
                            "label": msg.meta.get("label", msg.op.name),
                        }
                    )
                await asyncio.sleep(0.005)
        except asyncio.CancelledError:
            return

    def _on_datagram(self, data: bytes, _addr: Tuple[str, int]) -> None:
        frame, status = self.security.verify(data)
        if frame is None:
            self.frames_log.append(
                {
                    "ts": round(time.time(), 3),
                    "dir": "rx",
                    "class": "SECURITY",
                    "op": "DROP",
                    "seq": -1,
                    "wire_size": len(data),
                    "label": f"Dropped server frame ({status})",
                }
            )
            return

        if frame.op == OpCode.ACK:
            try:
                info = json.loads(frame.payload.decode("utf-8"))
                self.scheduler.on_ack(int(info["ack_seq"]), frame.timestamp_ms, _now_ms())
            except Exception:
                pass
            return

        if frame.op == OpCode.NACK:
            try:
                info = json.loads(frame.payload.decode("utf-8"))
                self.scheduler.on_nack(int(info["missing_seq"]))
            except Exception:
                pass
            return

        if frame.op == OpCode.RESYNC:
            # Server reported a delta gap -> send SNAPSHOT as DELTA
            snap = self.context.snapshot_op()
            snap_bytes = snap.to_bytes()[:MAX_PAYLOAD_BYTES]
            self.scheduler.enqueue(
                QueuedMessage(
                    traffic_class=TrafficClass.DELTA,
                    op=OpCode.SNAPSHOT,
                    stream_id=frame.stream_id,
                    context_ver=snap.new_version,
                    payload=snap_bytes,
                    ack_requested=True,
                    meta={"label": f"SNAPSHOT v{snap.new_version} (resync)"},
                )
            )
            self.resync_snapshots_sent += 1
            self.frames_log.append(
                {
                    "ts": round(time.time(), 3),
                    "dir": "rx",
                    "class": "CONTROL",
                    "op": "RESYNC",
                    "seq": frame.seq,
                    "ctx_ver": frame.context_ver,
                    "wire_size": frame.wire_size,
                    "label": f"Received CONTROL RESYNC -> sending SNAPSHOT v{snap.new_version}",
                }
            )
            return

        if frame.traffic_class == TrafficClass.CONTROL and frame.op == OpCode.DATA:
            try:
                body = json.loads(frame.payload.decode("utf-8"))
            except Exception:
                return
            if body.get("kind") == "tool_result":
                call_id = str(body.get("call_id"))
                self.frames_log.append(
                    {
                        "ts": round(time.time(), 3),
                        "dir": "rx",
                        "class": "CONTROL",
                        "op": "DATA",
                        "seq": frame.seq,
                        "ctx_ver": frame.context_ver,
                        "wire_size": frame.wire_size,
                        "payload_len": len(frame.payload),
                        "header_hex": data[:18].hex(" "),
                        "tag_hex": data[-16:].hex(" "),
                        "label": f"tool_result ({body.get('result', {}).get('tool', 'ok')})",
                    }
                )
                fut = self._pending_calls.pop(call_id, None)
                if fut is not None and not fut.done():
                    fut.set_result(body.get("result"))

    async def send_tool_call(
        self,
        tool_name: str,
        args: Dict[str, Any],
        stream_id: int = 1,
        timeout_s: float = 8.0,
    ) -> dict:
        """Send an urgent CONTROL tool_call over real UDP and await its CONTROL tool_result."""
        self._call_counter += 1
        call_id = f"c{self._call_counter}"
        cls = self.classifier.classify("tool_call")
        payload = json.dumps(
            {"kind": "tool_call", "call_id": call_id, "tool": tool_name, "args": args},
            separators=(",", ":"),
        ).encode("utf-8")

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending_calls[call_id] = fut

        t0 = time.monotonic()
        self.scheduler.enqueue(
            QueuedMessage(
                traffic_class=cls,
                op=OpCode.DATA,
                stream_id=stream_id,
                context_ver=self.context.version,
                payload=payload,
                ack_requested=True,
                meta={"label": f"tool_call: {tool_name}"},
            )
        )
        result = await asyncio.wait_for(fut, timeout=timeout_s)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return {
            "call_id": call_id,
            "tool": tool_name,
            "args": args,
            "result": result,
            "latency_ms": round(elapsed_ms, 2),
            "wire_bytes": len(payload) + OVERHEAD_BYTES,
        }

    def send_context_edit(self, text: str, stream_id: int = 1) -> dict:
        """Apply a context edit locally and ship DELTA (or 418 B INTENT on degraded link)."""
        delta = self.context.append(text)
        cls = self.classifier.classify("context_edit")

        degraded = self.predictor.degraded_mode
        use_semantic = self.config.use_semantic and self.config.use_delta
        decision = self.semantic.maybe_compress_delta(text, degraded_mode=degraded and use_semantic)

        if decision.use_intent and decision.intent_payload is not None:
            self.semantic_saved_bytes += decision.saved_bytes
            self.scheduler.enqueue(
                QueuedMessage(
                    traffic_class=cls,
                    op=OpCode.INTENT,
                    stream_id=stream_id,
                    context_ver=delta.new_version,
                    payload=decision.intent_payload,
                    ack_requested=True,
                    compressed=True,
                    meta={"label": f"INTENT v{delta.base_version}->v{delta.new_version} (384 B)"},
                )
            )
            # Queue exact text as BULK backfill for when capacity allows (Section V-D)
            backfill = json.dumps(
                {"op": "BACKFILL", "target_ver": delta.new_version, "text": text[:1050]},
                separators=(",", ":"),
            ).encode("utf-8")[:MAX_PAYLOAD_BYTES]
            self.scheduler.enqueue(
                QueuedMessage(
                    traffic_class=TrafficClass.BULK,
                    op=OpCode.DATA,
                    stream_id=stream_id,
                    context_ver=delta.new_version,
                    payload=backfill,
                    ack_requested=False,
                    meta={"label": f"BULK backfill v{delta.new_version}"},
                )
            )
            return {
                "version": delta.new_version,
                "mode": "INTENT",
                "raw_bytes": decision.raw_bytes,
                "wire_bytes": decision.sent_wire_bytes,
                "saved_bytes": decision.saved_bytes,
                "reason": decision.reason,
            }

        # Exact DELTA (or full-context fallback for A0/A1 ablation)
        if self.config.use_delta:
            payload = delta.to_bytes()
        else:
            payload = self.context.snapshot_op().to_bytes()

        chunks = chunk_payload(payload, MAX_PAYLOAD_BYTES)
        total_wire = 0
        for idx, ch in enumerate(chunks):
            total_wire += len(ch) + OVERHEAD_BYTES
            self.scheduler.enqueue(
                QueuedMessage(
                    traffic_class=cls,
                    op=OpCode.DATA if self.config.use_delta else OpCode.SNAPSHOT,
                    stream_id=stream_id,
                    context_ver=delta.new_version,
                    payload=ch,
                    ack_requested=True,
                    meta={
                        "label": f"{'DELTA' if self.config.use_delta else 'FULL-CTX'} "
                        f"v{delta.base_version}->v{delta.new_version} ({idx+1}/{len(chunks)})"
                    },
                )
            )
        return {
            "version": delta.new_version,
            "mode": "DELTA" if self.config.use_delta else "FULL_CONTEXT",
            "raw_bytes": len(payload),
            "wire_bytes": total_wire,
            "saved_bytes": 0,
            "reason": decision.reason,
        }

    def enqueue_bulk_data(self, total_bytes: int = 24576, label: str = "history_sync", stream_id: int = 1) -> int:
        """Enqueue background BULK chunks (logs/history sync) into QB."""
        cls = self.classifier.classify("history")
        remaining = max(1, total_bytes)
        frames = 0
        while remaining > 0:
            sz = min(MAX_PAYLOAD_BYTES, remaining)
            payload = (f"{label}:".encode("ascii") + b"H" * sz)[:sz]
            self.scheduler.enqueue(
                QueuedMessage(
                    traffic_class=cls,
                    op=OpCode.DATA,
                    stream_id=stream_id,
                    context_ver=self.context.version,
                    payload=payload,
                    ack_requested=False,
                    meta={"label": f"BULK {label} ({sz} B)"},
                )
            )
            remaining -= sz
            frames += 1
        return frames

    def send_raw_datagram(self, raw: bytes) -> None:
        """Send raw datagram directly onto the UDP socket (for live security attack demos)."""
        if self.transport is not None and not self.transport.is_closing():
            self.transport.sendto(raw, self.proxy_addr)
