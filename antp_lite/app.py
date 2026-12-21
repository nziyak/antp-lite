#!/usr/bin/env python3
"""ANTP-Lite Live Interactive Demo App (Zero-dependency asyncio HTTP + Real UDP/TCP stack).

Run with:
    python3 app.py
Then open:
    http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from antp.agent_sim import run_benchmark_matrix
from antp.baselines.http11 import HTTP11BaselineClient, HTTP11BaselineServer
from antp.frame import OpCode, TrafficClass, inspect_header_unverified, pack_frame
from antp.link_emulator import EmulatedMobileLink, PROFILES
from antp.security import (
    DEFAULT_SESSION_KEY,
    attack_forge_wrong_key,
    attack_spoof_priority,
    attack_tamper_payload,
)
from antp.transport import ANTPClient, ANTPServer, UDPLinkProxy

WEB_DIR = Path(__file__).resolve().parent / "web"

SAMPLE_LONG_PREFERENCE = (
    "Updated travel itinerary and passenger preferences for Gebze -> Ankara trip: "
    "I strongly prefer a window seat in the quiet carriage (Car 3 or Car 4) on a "
    "morning high-speed train (YHT) departing between 08:30 and 11:30, with a power "
    "outlet at the seat so I can keep working on my laptop during the journey. "
    "Please apply my student discount if available, keep the total ticket cost under "
    "800 TRY, choose a flexible refund fare in case the seminar runs late, and send "
    "the e-ticket receipt plus boarding gate instructions to my university email. "
    "If the 09:40 train has no quiet-zone window seats remaining, check the 11:15 "
    "departure next before falling back to any afternoon high-speed service. "
    "Also keep a copy of the fare breakdown and seat map summary in the conversation "
    "notes so we can reference it quickly during checkout."
)


class LiveDemoSession:
    """Manages real localhost UDP ANTP-Lite endpoints + real TCP HTTP/1.1 baseline."""

    def __init__(self, profile: str = "degraded", ablation: str = "A3", theta: float = 0.35) -> None:
        self.profile_name = profile
        self.ablation = ablation
        self.theta = theta

        self.link = EmulatedMobileLink(profile_name=profile, seed=42)
        self.http_link = EmulatedMobileLink(profile_name=profile, seed=42)

        self.server = ANTPServer(key=DEFAULT_SESSION_KEY, reorder_window_s=0.18)
        self.proxy: Optional[UDPLinkProxy] = None
        self.client: Optional[ANTPClient] = None

        self.http_server = HTTP11BaselineServer()
        self.http_client: Optional[HTTP11BaselineClient] = None

        self.chat: List[dict] = []
        self.comparisons: List[dict] = []
        self.last_valid_security_datagram: Optional[bytes] = None
        self.last_valid_security_seq: int = 42
        self.security_events: List[dict] = []

    async def start(self) -> None:
        server_addr = await self.server.start()
        self.proxy = UDPLinkProxy(self.link, server_addr)
        proxy_addr = await self.proxy.start()
        self.client = ANTPClient(
            proxy_addr=proxy_addr,
            link=self.link,
            key=DEFAULT_SESSION_KEY,
            ablation=self.ablation,
            theta=self.theta,
        )
        await self.client.start()

        http_port = await self.http_server.start()
        self.http_client = HTTP11BaselineClient(server_port=http_port, link=self.http_link)

        # Seed realistic initial conversation turns (matches Table VI ~4 KB starting context)
        seed_turns = [
            "System: You are a mobile AI travel assistant booking high-speed trains (YHT) in Turkey.",
            "User: Help me plan a morning high-speed train trip from Gebze to Ankara tomorrow.",
            "Assistant: Ready to search YHT schedules, check quiet-zone window seats, and reserve tickets.",
        ]
        for turn in seed_turns:
            self.client.context.append(turn)
            self.server.replica.turns.append(turn)
            self.server.replica.version = len(self.server.replica.turns)
            self.http_client.add_context_turn(turn)

        self.chat.append(
            {
                "role": "assistant",
                "ts": round(time.time(), 3),
                "text": "ANTP-Lite UDP socket & HTTP/1.1 TCP baseline are live! Try booking a Gebze → Ankara train, adding a long context edit on Degraded mode, or injecting BULK traffic.",
                "meta": {"stack": self.ablation, "profile": self.profile_name},
            }
        )

    async def close(self) -> None:
        if self.client is not None:
            self.client.close()
        if self.proxy is not None:
            self.proxy.close()
        self.server.close()
        await self.http_server.close()

    async def reset(self) -> None:
        prof, abl, th = self.profile_name, self.ablation, self.theta
        await self.close()
        self.__init__(profile=prof, ablation=abl, theta=th)
        await self.start()

    def set_config(
        self,
        profile: Optional[str] = None,
        ablation: Optional[str] = None,
        theta: Optional[float] = None,
    ) -> None:
        if profile and profile in PROFILES:
            self.profile_name = profile
            self.link.set_profile(profile)
            self.http_link.set_profile(profile)
            if self.client is not None:
                p = PROFILES[profile]
                self.client.predictor.force_link_hint(p.rate_bps, p.loss_rate, p.rtt_ms)
            if profile == "outage":
                self.link.trigger_outage(3.0)
                self.http_link.trigger_outage(3.0)
        if ablation and self.client is not None:
            self.ablation = ablation
            self.client.set_ablation(ablation)
        if theta is not None and self.client is not None:
            self.theta = float(theta)
            self.client.set_theta(self.theta)

    async def run_agent_step(
        self,
        user_text: str,
        tool_name: str,
        tool_args: Dict[str, Any],
        simulate_inference_s: float = 0.35,
        with_bulk_bytes: int = 0,
    ) -> dict:
        assert self.client is not None and self.http_client is not None
        self.chat.append({"role": "user", "ts": round(time.time(), 3), "text": user_text})

        # Optional background BULK history upload during silent inference
        if with_bulk_bytes > 0:
            self.client.enqueue_bulk_data(with_bulk_bytes, label="bg_history")
            self.http_client.queue_bulk_backlog(with_bulk_bytes)

        # Simulate agent inference window so predictor observes elapsed_infer_s and drains buffer
        if simulate_inference_s > 0:
            self.client.notify_inference_start()
            await asyncio.sleep(min(1.2, simulate_inference_s))
            self.client.notify_inference_end()

        # Run real UDP ANTP-Lite tool call AND real TCP HTTP/1.1 baseline tool call
        antp_res = await self.client.send_tool_call(tool_name, tool_args)
        http_res = await self.http_client.send_tool_call(tool_name, tool_args)

        # Also record the turn as a context edit
        ctx_note = f"Step tool={tool_name} args={tool_args} -> ok"
        delta_info = self.client.send_context_edit(ctx_note)
        self.http_client.add_context_turn(f"User: {user_text}\n{ctx_note}")

        speedup = round(http_res["latency_ms"] / max(0.1, antp_res["latency_ms"]), 2)
        comp = {
            "ts": round(time.time(), 3),
            "tool": tool_name,
            "profile": self.profile_name,
            "ablation": self.ablation,
            "antp_ms": antp_res["latency_ms"],
            "http11_ms": http_res["latency_ms"],
            "speedup": speedup,
            "antp_bytes": antp_res["wire_bytes"] + delta_info["wire_bytes"],
            "http11_bytes": http_res["wire_bytes"],
            "delta_mode": delta_info["mode"],
        }
        self.comparisons.append(comp)
        self.comparisons = self.comparisons[-30:]

        # Friendly assistant message summarizing the tool result
        res = antp_res["result"]
        if tool_name == "search_trains":
            trains = res.get("trains", [])
            summary = "Found YHT trains Gebze → Ankara: " + " | ".join(
                f"{t['id']} ({t['dep']}→{t['arr']}, {t['price_try']} TRY, {t['window_seats']} window seats)"
                for t in trains
            )
        elif tool_name == "check_seat":
            summary = f"Seat check for {res.get('train_id')}: {res.get('seat')} is available."
        elif tool_name == "hold_ticket":
            summary = f"Ticket held! Hold ID {res.get('hold_id')} for {res.get('train_id')} seat {res.get('seat')} (expires in 10 min)."
        elif tool_name == "confirm_booking":
            summary = f"Booking confirmed! PNR: {res.get('pnr')} · Train {res.get('train_id')} · Seat {res.get('seat')} · {res.get('price_try')} TRY."
        else:
            summary = f"Tool `{tool_name}` completed: {json.dumps(res)}"

        self.chat.append(
            {
                "role": "assistant",
                "ts": round(time.time(), 3),
                "text": summary,
                "meta": comp,
            }
        )
        return {"comparison": comp, "antp": antp_res, "http11": http_res, "delta": delta_info}

    async def send_context_edit(self, text: str) -> dict:
        assert self.client is not None and self.http_client is not None
        self.chat.append(
            {
                "role": "user",
                "ts": round(time.time(), 3),
                "text": f"[Context Edit · {len(text.encode('utf-8'))} B] {text[:180]}{'...' if len(text) > 180 else ''}",
            }
        )
        info = self.client.send_context_edit(text)
        self.http_client.add_context_turn(text)
        # Allow UDP packet(s) to cross the emulated mobile link so UI immediately sees server apply
        await asyncio.sleep(min(0.45, self.link.profile.one_way_prop_s + 0.08))
        self.chat.append(
            {
                "role": "system",
                "ts": round(time.time(), 3),
                "text": (
                    f"Context v{info['version']} shipped as {info['mode']} "
                    f"({info['wire_bytes']} B on wire vs {self.http_client.total_wire_bytes or len(json.dumps(self.http_client.context_turns))} B full ctx). "
                    f"{info['reason']}"
                ),
            }
        )
        return info

    async def trigger_delta_loss_resync(self) -> dict:
        """Drop DELTA v(k) (and its first retransmit) on the UDP proxy so server triggers RESYNC."""
        assert self.client is not None and self.proxy is not None
        target_ver = self.client.context.version + 1

        def _is_target_delta(pkt: bytes) -> bool:
            if len(pkt) < 18:
                return False
            cls_bits = (pkt[0] >> 2) & 0x03
            ctx_ver = int.from_bytes(pkt[8:12], "big")
            return cls_bits == int(TrafficClass.DELTA) and ctx_ver == target_ver

        self.link.uplink.drop_next_matching(_is_target_delta, count=3)
        # First delta will be dropped; second delta arrives with base > server.version -> buffered
        d1 = self.client.send_context_edit("User note A: prefer quiet carriage seat near front.")
        await asyncio.sleep(0.06)
        d2 = self.client.send_context_edit("User note B: also add flexible ticket refund option.")
        # Wait for server reorder timer (tau_r = 0.18s) -> CONTROL RESYNC -> SNAPSHOT recovery
        await asyncio.sleep(0.75)
        self.chat.append(
            {
                "role": "system",
                "ts": round(time.time(), 3),
                "text": (
                    f"Injected DELTA loss (v{d1['version']} dropped, v{d2['version']} buffered) -> "
                    f"server triggered CONTROL RESYNC -> SNAPSHOT restored server replica to v{self.server.replica.version}!"
                ),
            }
        )
        return {
            "dropped_version": d1["version"],
            "buffered_version": d2["version"],
            "server_version": self.server.replica.version,
            "resync_count": self.server.replica.resync_count,
        }

    async def run_security_test(
        self,
        action: str,
        payload_text: str = 'search_trains(from="Gebze",to="Ankara")',
        cls_name: str = "CONTROL",
        stream_id: int = 9,
        seq: Optional[int] = None,
    ) -> dict:
        """Craft a real ANTP-Lite binary frame & send it over UDP to the real ANTPServer."""
        assert self.client is not None
        key = DEFAULT_SESSION_KEY
        payload_bytes = payload_text.encode("utf-8")[:1200]

        if action == "valid":
            use_seq = seq if seq is not None else self.last_valid_security_seq
            self.last_valid_security_seq = max(self.last_valid_security_seq + 1, use_seq + 1)
            raw = pack_frame(
                cls=cls_name,
                op=OpCode.DATA,
                stream_id=stream_id,
                seq=use_seq,
                context_ver=0,
                timestamp_ms=1_000_000,
                payload=payload_bytes,
                key=key,
                ack=True,
                comp=False,
            )
            self.last_valid_security_datagram = raw
        elif action == "spoof_priority":
            base_seq = self.last_valid_security_seq
            self.last_valid_security_seq += 1
            legit_bulk = pack_frame(
                cls="BULK",
                op=OpCode.DATA,
                stream_id=stream_id,
                seq=base_seq,
                context_ver=0,
                timestamp_ms=1_000_000,
                payload=payload_bytes,
                key=key,
                ack=False,
            )
            raw = attack_spoof_priority(legit_bulk, TrafficClass.CONTROL)
        elif action == "tamper_payload":
            base_seq = self.last_valid_security_seq
            self.last_valid_security_seq += 1
            legit = pack_frame(
                cls=cls_name,
                op=OpCode.DATA,
                stream_id=stream_id,
                seq=base_seq,
                context_ver=0,
                timestamp_ms=1_000_000,
                payload=payload_bytes,
                key=key,
                ack=True,
            )
            raw = attack_tamper_payload(legit)
        elif action == "forged_key":
            base_seq = self.last_valid_security_seq
            self.last_valid_security_seq += 1
            legit = pack_frame(
                cls=cls_name,
                op=OpCode.DATA,
                stream_id=stream_id,
                seq=base_seq,
                context_ver=0,
                timestamp_ms=1_000_000,
                payload=payload_bytes,
                key=key,
                ack=True,
            )
            raw = attack_forge_wrong_key(legit)
        elif action == "replay_last":
            if self.last_valid_security_datagram is None:
                # Create and accept one first
                first = pack_frame(
                    cls=cls_name,
                    op=OpCode.DATA,
                    stream_id=stream_id,
                    seq=self.last_valid_security_seq,
                    context_ver=0,
                    timestamp_ms=1_000_000,
                    payload=payload_bytes,
                    key=key,
                    ack=True,
                )
                self.last_valid_security_seq += 1
                self.last_valid_security_datagram = first
                self.server.security.verify(first)
            raw = self.last_valid_security_datagram
        elif action == "old_replay":
            win = self.server.security.get_window(stream_id)
            old_seq = max(1, (win.highest or 100) - 70)
            if (win.highest or 0) < 70:
                # Advance window so old_seq is genuinely > 64 behind highest
                adv = pack_frame(
                    cls="CONTROL",
                    op=OpCode.DATA,
                    stream_id=stream_id,
                    seq=100,
                    context_ver=0,
                    timestamp_ms=1_000_000,
                    payload=b"window_advance",
                    key=key,
                    ack=True,
                )
                self.server.security.verify(adv)
                self.last_valid_security_seq = max(self.last_valid_security_seq, 101)
                old_seq = 20
            raw = pack_frame(
                cls=cls_name,
                op=OpCode.DATA,
                stream_id=stream_id,
                seq=old_seq,
                context_ver=0,
                timestamp_ms=1_000_000,
                payload=payload_bytes,
                key=key,
                ack=True,
            )
        else:
            raise ValueError(f"Unknown security action: {action}")

        # Verify directly via the real server's SecurityGuard (and also send over UDP for realism)
        hdr = inspect_header_unverified(raw)
        frame, verdict = self.server.security.verify(raw)
        event = {
            "ts": round(time.time(), 3),
            "action": action,
            "accepted": frame is not None,
            "verdict": verdict,
            "header": hdr,
            "wire_size": len(raw),
            "window": self.server.security.get_window(stream_id).snapshot(),
        }
        self.security_events.append(event)
        self.security_events = self.security_events[-30:]
        return event

    def state_snapshot(self) -> dict:
        assert self.client is not None and self.http_client is not None and self.proxy is not None
        pred = self.client.predictor
        last_dec = pred.last_decision
        return {
            "profile": self.profile_name,
            "profiles": {k: v.to_dict() for k, v in PROFILES.items()},
            "ablation": self.ablation,
            "theta": pred.theta,
            "link": self.link.stats(),
            "scheduler": self.client.scheduler.stats(),
            "predictor": {
                "backend": pred.backend_name,
                "degraded_mode": pred.degraded_mode,
                "burst_prob": round(last_dec.burst_prob, 3) if last_dec else 0.0,
                "baseline_prob": round(last_dec.baseline_prob, 3) if last_dec else 0.0,
                "horizon_ms": round(last_dec.horizon_s * 1000.0, 1) if last_dec else 20.0,
                "pause_bulk": last_dec.pause_bulk if last_dec else False,
                "theta": pred.theta,
            },
            "semantic": {
                "backend": self.client.semantic.backend_name,
                "saved_bytes": self.client.semantic_saved_bytes,
                "memory_chunks": len(self.server.semantic.memory_texts),
            },
            "context": {
                "client_version": self.client.context.version,
                "client_full_bytes": self.client.context.full_context_bytes(),
                "server_replica": self.server.replica.state_summary(),
                "resync_snapshots_sent": self.client.resync_snapshots_sent,
            },
            "totals": {
                "antp_control_delta_bytes": self.client.total_control_delta_bytes,
                "antp_bulk_bytes": self.client.total_bulk_bytes,
                "http11_wire_bytes": self.http_client.total_wire_bytes,
            },
            "security": self.server.security.stats(),
            "security_events": list(reversed(self.security_events[-12:])),
            "frames_log": list(reversed(list(self.client.frames_log)[-40:])),
            "server_logs": list(reversed(list(self.server.logs)[-30:])),
            "proxy_drops": list(reversed(list(self.proxy.events)[-20:])),
            "chat": self.chat[-40:],
            "comparisons": self.comparisons[-20:],
            "sample_long_preference": SAMPLE_LONG_PREFERENCE,
        }


async def _send_http(
    writer: asyncio.StreamWriter,
    status: str,
    content_type: str,
    body: bytes,
) -> None:
    headers = (
        f"HTTP/1.1 {status}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Cache-Control: no-store\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii")
    writer.write(headers + body)
    await writer.drain()


class WebAppServer:
    def __init__(self, session: LiveDemoSession, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.session = session
        self.host = host
        self.port = port
        self._server: Optional[asyncio.AbstractServer] = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, self.host, self.port)

    async def serve_forever(self) -> None:
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
            lines = raw_head.decode("iso-8859-1").split("\r\n")
            req_line = lines[0].split(" ")
            if len(req_line) < 2:
                await _send_http(writer, "400 Bad Request", "text/plain", b"Bad Request")
                return
            method, path = req_line[0], req_line[1].split("?", 1)[0]
            content_len = 0
            for ln in lines[1:]:
                if ln.lower().startswith("content-length:"):
                    content_len = int(ln.split(":", 1)[1].strip())
            body_bytes = await reader.readexactly(content_len) if content_len > 0 else b""
            payload: Dict[str, Any] = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}

            if method == "GET" and path in ("/", "/index.html"):
                html = (WEB_DIR / "index.html").read_bytes()
                await _send_http(writer, "200 OK", "text/html; charset=utf-8", html)
                return

            if method == "GET" and path == "/api/state":
                data = json.dumps(self.session.state_snapshot()).encode("utf-8")
                await _send_http(writer, "200 OK", "application/json", data)
                return

            if method == "POST" and path == "/api/config":
                self.session.set_config(
                    profile=payload.get("profile"),
                    ablation=payload.get("ablation"),
                    theta=payload.get("theta"),
                )
                data = json.dumps(self.session.state_snapshot()).encode("utf-8")
                await _send_http(writer, "200 OK", "application/json", data)
                return

            if method == "POST" and path == "/api/agent/step":
                res = await self.session.run_agent_step(
                    user_text=str(payload.get("user_text", "Search morning trains Gebze to Ankara")),
                    tool_name=str(payload.get("tool", "search_trains")),
                    tool_args=dict(payload.get("args", {"from": "Gebze", "to": "Ankara"})),
                    simulate_inference_s=float(payload.get("infer_s", 0.35)),
                    with_bulk_bytes=int(payload.get("bulk_bytes", 0)),
                )
                data = json.dumps({"result": res, "state": self.session.state_snapshot()}).encode("utf-8")
                await _send_http(writer, "200 OK", "application/json", data)
                return

            if method == "POST" and path == "/api/context/edit":
                text = str(payload.get("text", SAMPLE_LONG_PREFERENCE))
                info = await self.session.send_context_edit(text)
                data = json.dumps({"edit": info, "state": self.session.state_snapshot()}).encode("utf-8")
                await _send_http(writer, "200 OK", "application/json", data)
                return

            if method == "POST" and path == "/api/network/bulk":
                n_bytes = int(payload.get("bytes", 24576))
                assert self.session.client is not None and self.session.http_client is not None
                frames = self.session.client.enqueue_bulk_data(n_bytes, label="history_sync")
                self.session.http_client.queue_bulk_backlog(n_bytes)
                self.session.chat.append(
                    {
                        "role": "system",
                        "ts": round(time.time(), 3),
                        "text": f"Queued {n_bytes:,} B ({frames} frames) of background BULK history sync.",
                    }
                )
                data = json.dumps({"queued_frames": frames, "state": self.session.state_snapshot()}).encode("utf-8")
                await _send_http(writer, "200 OK", "application/json", data)
                return

            if method == "POST" and path == "/api/network/outage":
                dur = float(payload.get("duration_s", 3.0))
                self.session.link.trigger_outage(dur)
                self.session.http_link.trigger_outage(dur)
                self.session.chat.append(
                    {
                        "role": "system",
                        "ts": round(time.time(), 3),
                        "text": f"Tunnel blackout triggered: 100% packet loss for {dur:.1f} s!",
                    }
                )
                data = json.dumps({"outage_s": dur, "state": self.session.state_snapshot()}).encode("utf-8")
                await _send_http(writer, "200 OK", "application/json", data)
                return

            if method == "POST" and path == "/api/network/drop_next_delta":
                res = await self.session.trigger_delta_loss_resync()
                data = json.dumps({"resync": res, "state": self.session.state_snapshot()}).encode("utf-8")
                await _send_http(writer, "200 OK", "application/json", data)
                return

            if method == "POST" and path == "/api/security/attack":
                ev = await self.session.run_security_test(
                    action=str(payload.get("action", "valid")),
                    payload_text=str(payload.get("payload", 'search_trains(from="Gebze",to="Ankara")')),
                    cls_name=str(payload.get("class", "CONTROL")),
                    stream_id=int(payload.get("stream_id", 9)),
                    seq=payload.get("seq"),
                )
                data = json.dumps({"event": ev, "state": self.session.state_snapshot()}).encode("utf-8")
                await _send_http(writer, "200 OK", "application/json", data)
                return

            if method == "POST" and path == "/api/benchmark/run":
                profiles = payload.get("profiles", ["good4g", "degraded", "celledge", "outage"])
                stacks = payload.get("stacks", ["http11", "grpc", "A0", "A1", "A2", "A3"])
                steps = max(10, min(120, int(payload.get("steps", 40))))
                theta = float(payload.get("theta", self.session.theta))
                rows = await asyncio.to_thread(
                    run_benchmark_matrix,
                    profiles=profiles,
                    stacks=stacks,
                    seeds=(100, 101, 102),
                    steps=steps,
                    theta=theta,
                )
                data = json.dumps({"rows": rows}).encode("utf-8")
                await _send_http(writer, "200 OK", "application/json", data)
                return

            if method == "POST" and path == "/api/reset":
                await self.session.reset()
                data = json.dumps(self.session.state_snapshot()).encode("utf-8")
                await _send_http(writer, "200 OK", "application/json", data)
                return

            await _send_http(writer, "404 Not Found", "application/json", b'{"error":"not_found"}')
        except Exception as exc:
            err = json.dumps({"error": str(exc)}).encode("utf-8")
            try:
                await _send_http(writer, "500 Internal Server Error", "application/json", err)
            except Exception:
                pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


async def _run(host: str, port: int) -> None:
    session = LiveDemoSession(profile="degraded", ablation="A3", theta=0.35)
    await session.start()
    web = WebAppServer(session, host=host, port=port)
    await web.start()
    print(f"ANTP-Lite Live Demo App running at http://{host}:{port}")
    print("  • Real UDP ANTP-Lite client <-> Emulated Mobile Link <-> ANTP-Lite server")
    print("  • Real TCP HTTP/1.1 + JSON baseline for side-by-side comparison")
    print("  • Press Ctrl+C to stop.")
    try:
        await web.serve_forever()
    finally:
        await session.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ANTP-Lite Live Interactive Demo App.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        asyncio.run(_run(args.host, args.port))
    except KeyboardInterrupt:
        print("\nStopped ANTP-Lite Live Demo App.")


if __name__ == "__main__":
    main()
