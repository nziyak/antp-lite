"""HTTP/1.1 + JSON over TCP baseline (Section XI-A).

Runs a real asyncio TCP HTTP/1.1 server & client through the same EmulatedMobileLink:
- Single ordered FIFO stream (TCP head-of-line blocking behind queued BULK & losses)
- Resends the full conversation context verbatim as JSON with every request
- Zero external dependencies (pure Python asyncio)
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional

from ..link_emulator import EmulatedMobileLink
from ..transport import execute_agent_tool


class HTTP11BaselineServer:
    """Minimal real asyncio HTTP/1.1 JSON server executing the same agent tools."""

    def __init__(self) -> None:
        self.server: Optional[asyncio.AbstractServer] = None
        self.port: int = 0
        self.requests_served: int = 0
        self.total_rx_bytes: int = 0

    async def start(self) -> int:
        self.server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self.server.sockets[0]
        self.port = sock.getsockname()[1]
        return self.port

    async def close(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            header_bytes = await reader.readuntil(b"\r\n\r\n")
            self.total_rx_bytes += len(header_bytes)
            lines = header_bytes.decode("iso-8859-1").split("\r\n")
            content_len = 0
            for line in lines[1:]:
                if line.lower().startswith("content-length:"):
                    content_len = int(line.split(":", 1)[1].strip())
            body = await reader.readexactly(content_len) if content_len > 0 else b"{}"
            self.total_rx_bytes += len(body)

            req = json.loads(body.decode("utf-8"))
            self.requests_served += 1
            if req.get("kind") == "bulk":
                resp_obj = {"status": "ok", "accepted_bytes": len(body)}
            else:
                result = execute_agent_tool(req.get("tool", "unknown"), req.get("args", {}))
                resp_obj = {
                    "status": "ok",
                    "result": result,
                    "context_turns_received": len(req.get("context", [])),
                }

            resp_body = json.dumps(resp_obj, separators=(",", ":")).encode("utf-8")
            http_resp = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(resp_body)}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
                + resp_body
            )
            writer.write(http_resp)
            await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


class HTTP11BaselineClient:
    """Real HTTP/1.1 + JSON over TCP client subject to emulated mobile link & FIFO HOL."""

    def __init__(self, server_port: int, link: EmulatedMobileLink) -> None:
        self.server_port = server_port
        self.link = link
        self.context_turns: List[str] = []
        self.pending_bulk_bytes: int = 0
        self.total_wire_bytes: int = 0

    def add_context_turn(self, text: str) -> None:
        self.context_turns.append(text)

    def queue_bulk_backlog(self, n_bytes: int) -> None:
        self.pending_bulk_bytes += max(0, n_bytes)

    async def send_tool_call(self, tool_name: str, args: Dict[str, Any]) -> dict:
        """Send an HTTP/1.1 POST with full conversation context through the emulated link."""
        t0 = time.monotonic()

        # Build actual HTTP/1.1 POST request with full context verbatim
        payload_obj = {
            "kind": "tool_call",
            "tool": tool_name,
            "args": args,
            "context": self.context_turns,
        }
        body = json.dumps(payload_obj, separators=(",", ":")).encode("utf-8")
        http_req = (
            b"POST /agent/tool HTTP/1.1\r\n"
            b"Host: agent-server.local\r\n"
            b"Content-Type: application/json\r\n"
            b"User-Agent: ANTP-Baseline-HTTP11/1.0\r\n"
            + f"Content-Length: {len(body)}\r\n".encode("ascii")
            + b"Connection: close\r\n\r\n"
            + body
        )

        # Model TCP FIFO: any queued BULK backlog ahead of this request must serialize first
        backlog_bytes = self.pending_bulk_bytes
        self.pending_bulk_bytes = 0

        # Account for TCP segments (1460 B MSS) and HOL retransmission on random loss / outage
        total_up_bytes = backlog_bytes + len(http_req)
        segments = max(1, (total_up_bytes + 1459) // 1460)
        up_delay = 0.0

        # Wait out any active outage + TCP backoff
        if self.link.uplink.is_in_outage():
            rem = max(0.0, self.link.uplink.blackout_until - time.monotonic())
            up_delay += rem + max(0.2, self.link.profile.rtt_ms / 1000.0)

        # Drain FIFO modem buffer + serialize backlog + request + one-way propagation
        for seg_idx in range(segments):
            seg_size = min(1460, total_up_bytes - seg_idx * 1460)
            ok, d, _ = self.link.uplink.schedule_packet(b"T" * seg_size, allow_tail_drop=False)
            if not ok:
                # TCP HOL stall: lost segment blocks entire stream for ~1 RTO
                up_delay += max(0.2, 2.0 * (self.link.profile.rtt_ms / 1000.0))
                _, d2, _ = self.link.uplink.schedule_packet(b"T" * seg_size, allow_tail_drop=False)
                up_delay = max(up_delay, d2)
            else:
                up_delay = max(up_delay, d)

        if up_delay > 0:
            await asyncio.sleep(up_delay)

        # Perform actual localhost TCP HTTP/1.1 request/response
        reader, writer = await asyncio.open_connection("127.0.0.1", self.server_port)
        writer.write(http_req)
        await writer.drain()
        raw_resp = await reader.read()
        writer.close()
        await writer.wait_closed()

        # Downlink serialization + propagation
        _, down_delay, _ = self.link.downlink.schedule_packet(raw_resp, allow_tail_drop=False)
        if down_delay > 0:
            await asyncio.sleep(down_delay)

        _, resp_body = raw_resp.split(b"\r\n\r\n", 1)
        parsed = json.loads(resp_body.decode("utf-8"))
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.total_wire_bytes += len(http_req)

        return {
            "tool": tool_name,
            "result": parsed.get("result"),
            "latency_ms": round(elapsed_ms, 2),
            "wire_bytes": len(http_req),
            "backlog_ahead_bytes": backlog_bytes,
            "context_turns_resent": len(self.context_turns),
        }
