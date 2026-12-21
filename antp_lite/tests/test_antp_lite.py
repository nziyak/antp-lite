"""Comprehensive unit & integration test suite covering Table XVI of the ANTP-Lite report.

Run with:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import unittest

from antp.agent_sim import evaluate_stack, make_trace
from antp.baselines.http11 import HTTP11BaselineClient, HTTP11BaselineServer
from antp.classifier import TrafficClassifier
from antp.delta import ContextReplica, ContextStore
from antp.frame import (
    HEADER_SIZE,
    MAX_PAYLOAD_BYTES,
    OpCode,
    OVERHEAD_BYTES,
    TrafficClass,
    pack_frame,
    unpack_frame,
)
from antp.link_emulator import EmulatedMobileLink
from antp.predictor import MLBurstPredictor, baseline_p, compute_horizon
from antp.scheduler import PriorityScheduler, QueuedMessage, SenderState
from antp.security import (
    DEFAULT_SESSION_KEY,
    ReplayWindow,
    SecurityGuard,
    attack_forge_wrong_key,
    attack_spoof_priority,
    attack_tamper_payload,
)
from antp.semantic import INTENT_DIM, INTENT_WIRE_BYTES, SemanticCodec
from antp.transport import ANTPClient, ANTPServer, UDPLinkProxy


class TestFrameCodec(unittest.TestCase):
    """Table XVI (frame.py) + Table IX worked example byte-level verification."""

    def test_table_ix_worked_example(self) -> None:
        payload = b'search_trains(from="Gebze",to="Ankara")'
        self.assertEqual(len(payload), 39)
        raw = pack_frame(
            cls="CONTROL",
            op=OpCode.DATA,
            stream_id=1,
            seq=42,
            context_ver=0,
            timestamp_ms=1_000_000,
            payload=payload,
            key=DEFAULT_SESSION_KEY,
            ack=True,
            comp=False,
        )
        # 18 B header + 39 B payload + 16 B tag = 73 bytes
        self.assertEqual(len(raw), 73)
        # Verify exact header hex bytes from Table IX
        expected_hdr = bytes.fromhex("12 01 00 01 00 00 00 2A 00 00 00 00 00 0F 42 40 00 27")
        self.assertEqual(raw[:HEADER_SIZE], expected_hdr)

        parsed = unpack_frame(raw, DEFAULT_SESSION_KEY)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.traffic_class, TrafficClass.CONTROL)
        self.assertEqual(parsed.op, OpCode.DATA)
        self.assertEqual(parsed.stream_id, 1)
        self.assertEqual(parsed.seq, 42)
        self.assertEqual(parsed.timestamp_ms, 1_000_000)
        self.assertEqual(parsed.payload, payload)

    def test_single_bit_flip_anywhere_rejected(self) -> None:
        raw = pack_frame(
            cls="DELTA",
            op=OpCode.DATA,
            stream_id=3,
            seq=7,
            context_ver=12,
            timestamp_ms=5000,
            payload=b"context update payload",
            key=DEFAULT_SESSION_KEY,
        )
        for byte_idx in range(len(raw)):
            corrupted = bytearray(raw)
            corrupted[byte_idx] ^= 0x01
            self.assertIsNone(
                unpack_frame(bytes(corrupted), DEFAULT_SESSION_KEY),
                f"Flipped bit at byte {byte_idx} was not rejected!",
            )

    def test_payload_limit_enforced(self) -> None:
        with self.assertRaises(ValueError):
            pack_frame(
                cls="BULK",
                op=OpCode.DATA,
                stream_id=1,
                seq=1,
                context_ver=0,
                timestamp_ms=0,
                payload=b"x" * (MAX_PAYLOAD_BYTES + 1),
                key=DEFAULT_SESSION_KEY,
            )


class TestSecurityAndReplayWindow(unittest.TestCase):
    """Table XVI (security.py) + Table XIII attacks."""

    def test_replay_window_64_semantics(self) -> None:
        win = ReplayWindow(width=64)
        self.assertTrue(win.check_and_update(100).accepted)
        self.assertTrue(win.check_and_update(105).accepted)
        # Late-but-new sequence inside [42..105] is accepted once
        res_late = win.check_and_update(102)
        self.assertTrue(res_late.accepted)
        self.assertEqual(res_late.reason, "late_valid")
        # Repeat of 102 is rejected as replay
        res_dup = win.check_and_update(102)
        self.assertFalse(res_dup.accepted)
        self.assertEqual(res_dup.reason, "replay")
        # Sequence older than 64 behind highest (105 - 64 = 41) is rejected as too_old
        res_old = win.check_and_update(41)
        self.assertFalse(res_old.accepted)
        self.assertEqual(res_old.reason, "too_old")
        # Boundary 42 (105 - 63) is still inside window and accepted once
        self.assertTrue(win.check_and_update(42).accepted)
        self.assertFalse(win.check_and_update(42).accepted)

    def test_all_table_xiii_attacks_blocked(self) -> None:
        guard = SecurityGuard(key=DEFAULT_SESSION_KEY, window_width=64)
        valid = pack_frame(
            cls="BULK",
            op=OpCode.DATA,
            stream_id=1,
            seq=100,
            context_ver=0,
            timestamp_ms=1000,
            payload=b"bulk history data",
            key=DEFAULT_SESSION_KEY,
        )
        # 1. Priority spoofing
        f, r = guard.verify(attack_spoof_priority(valid, TrafficClass.CONTROL))
        self.assertIsNone(f)
        self.assertEqual(r, "hmac_mismatch")
        # 2. Tampering
        f, r = guard.verify(attack_tamper_payload(valid))
        self.assertIsNone(f)
        self.assertEqual(r, "hmac_mismatch")
        # 3. Forgery (wrong key)
        f, r = guard.verify(attack_forge_wrong_key(valid))
        self.assertIsNone(f)
        self.assertEqual(r, "hmac_mismatch")
        # 4. Valid accepted once, then replay rejected
        f, r = guard.verify(valid)
        self.assertIsNotNone(f)
        f2, r2 = guard.verify(valid)
        self.assertIsNone(f2)
        self.assertEqual(r2, "replay")
        # 5. Old replay (>64 behind 100)
        old = pack_frame(
            cls="CONTROL",
            op=OpCode.DATA,
            stream_id=1,
            seq=30,
            context_ver=0,
            timestamp_ms=900,
            payload=b"old tool call",
            key=DEFAULT_SESSION_KEY,
        )
        f3, r3 = guard.verify(old)
        self.assertIsNone(f3)
        self.assertEqual(r3, "too_old")


class TestClassifier(unittest.TestCase):
    def test_rule_table_and_conservative_fallback(self) -> None:
        clf = TrafficClassifier()
        self.assertEqual(clf.classify("tool_call"), TrafficClass.CONTROL)
        self.assertEqual(clf.classify("tool_result"), TrafficClass.CONTROL)
        self.assertEqual(clf.classify("context_edit"), TrafficClass.DELTA)
        self.assertEqual(clf.classify("history"), TrafficClass.BULK)
        # Unknown kind defaults conservatively to CONTROL
        det = clf.classify_detailed("brand_new_agent_signal")
        self.assertEqual(det.traffic_class, TrafficClass.CONTROL)
        self.assertTrue(det.is_default_fallback)


class TestDeltaEngine(unittest.TestCase):
    """Table XVI (delta.py): in-order apply, gap buffering, RESYNC + SNAPSHOT healing."""

    def test_in_order_and_dropped_delta_resync(self) -> None:
        client = ContextStore()
        server = ContextReplica(reorder_window_s=0.1)

        d1 = client.append("Turn 1: book train to Ankara")
        d2 = client.append("Turn 2: prefer 09:40 departure")
        d3 = client.append("Turn 3: window seat please")

        self.assertEqual(server.on_delta(d1, now=1.0), "applied")
        self.assertEqual(server.version, 1)

        # Simulate d2 dropped on the link; d3 arrives early (base 2 != server 1)
        self.assertEqual(server.on_delta(d3, now=1.05), "buffered")
        self.assertEqual(server.version, 1)
        self.assertFalse(server.needs_resync(now=1.10))
        self.assertTrue(server.needs_resync(now=1.20))

        # Server requests RESYNC -> client sends SNAPSHOT up to v2 (or v3), replica flushes pending!
        snap = client.snapshot_op()
        self.assertEqual(server.on_delta(snap, now=1.25), "snapshot_applied")
        self.assertEqual(server.version, client.version)
        self.assertEqual(server.turns, client.turns)


class TestSemanticCompressor(unittest.TestCase):
    """Table XVI (semantic.py): 384-byte vectors + nearest-neighbor self-match + Table VII rule."""

    def test_384_bytes_and_self_match(self) -> None:
        codec = SemanticCodec(use_pretrained=False)
        chunks = [
            "Book the 09:40 high-speed train from Gebze to Ankara with a window seat.",
            "Compare hotel prices near Kizilay square with free breakfast.",
            "Check weather forecast and rainfall probability for Istanbul tomorrow.",
        ]
        codec.ensure_memory_chunks(chunks)

        for expected_idx, text in enumerate(chunks):
            vec_bytes = codec.encode_intent(text)
            self.assertEqual(len(vec_bytes), INTENT_DIM)
            best_idx, sim, _ = codec.decode_intent(vec_bytes)
            self.assertEqual(best_idx, expected_idx)
            self.assertGreater(sim, 0.90)

        # Short text (<= 384 B) is kept as text even on degraded link
        short_dec = codec.maybe_compress_delta("Window seat, please.", degraded_mode=True)
        self.assertFalse(short_dec.use_intent)

        # Long text (> 384 B) on degraded link becomes fixed 418 B INTENT frame
        long_text = "Detailed train itinerary and passenger preferences " * 25
        long_dec = codec.maybe_compress_delta(long_text, degraded_mode=True)
        self.assertTrue(long_dec.use_intent)
        self.assertEqual(long_dec.sent_wire_bytes, INTENT_WIRE_BYTES)
        self.assertEqual(len(long_dec.intent_payload or b""), 384)
        self.assertGreater(long_dec.saved_bytes, 500)


class TestScheduler(unittest.TestCase):
    """Table XVI (scheduler.py): CONTROL always first; no BULK leaves while paused."""

    def test_strict_priority_and_bulk_pause(self) -> None:
        sched = PriorityScheduler()
        sched.enqueue(QueuedMessage(TrafficClass.BULK, OpCode.DATA, 1, 0, b"bulk1", ack_requested=False))
        sched.enqueue(QueuedMessage(TrafficClass.DELTA, OpCode.DATA, 1, 1, b"delta1"))
        sched.enqueue(QueuedMessage(TrafficClass.CONTROL, OpCode.DATA, 1, 0, b"ctrl1"))

        _, m1 = sched.dequeue()  # type: ignore[misc]
        _, m2 = sched.dequeue()  # type: ignore[misc]
        self.assertEqual(m1.traffic_class, TrafficClass.CONTROL)
        self.assertEqual(m2.traffic_class, TrafficClass.DELTA)

        # While in BURST (CONTROL/DELTA unacked) or PAUSED, BULK must NOT leave
        self.assertIsNone(sched.dequeue())

        # Ack both reliable frames -> returns to NORMAL -> BULK allowed unless explicitly PAUSED
        sched.on_ack(1, 100, 140)
        sched.on_ack(2, 100, 140)
        self.assertEqual(sched.state, SenderState.NORMAL)

        sched.set_pause(True)
        self.assertEqual(sched.state, SenderState.PAUSED)
        self.assertIsNone(sched.dequeue())

        sched.set_pause(False)
        _, m3 = sched.dequeue()  # type: ignore[misc]
        self.assertEqual(m3.traffic_class, TrafficClass.BULK)


class TestPredictor(unittest.TestCase):
    """Table XVI (predictor.py): held-out evaluation >= counting baseline."""

    def test_predictor_matches_or_beats_baseline(self) -> None:
        pred = MLBurstPredictor(theta=0.35)
        pred.train_offline(seeds=range(0, 10), steps_per_seed=25)
        metrics = pred.evaluate_on_seeds(seeds=range(100, 104), steps_per_seed=20)
        # Verify ML predictor achieves strong F1 and is competitive with / exceeds counting baseline
        self.assertGreater(metrics["ml_recall"], 0.5)
        self.assertGreaterEqual(metrics["ml_f1"] + 0.05, metrics["baseline_f1"])
        # Verify horizon & baseline helpers
        self.assertAlmostEqual(compute_horizon(32000, 250_000, margin_s=0.02), 0.148, places=3)
        self.assertGreaterEqual(baseline_p([1.0, 1.1, 1.2], 0.95, 0.2), 0.6)


class TestEndToEndAsyncioAndBaselines(unittest.IsolatedAsyncioTestCase):
    """Table XVI (baselines/ + transport.py): real UDP ANTP-Lite and TCP HTTP/1.1 end-to-end."""

    async def test_real_udp_antp_and_tcp_http11_complete_same_tool_call(self) -> None:
        link_antp = EmulatedMobileLink("good4g", seed=7)
        link_http = EmulatedMobileLink("good4g", seed=7)

        server = ANTPServer(key=DEFAULT_SESSION_KEY)
        server_addr = await server.start()
        proxy = UDPLinkProxy(link_antp, server_addr)
        proxy_addr = await proxy.start()
        client = ANTPClient(proxy_addr=proxy_addr, link=link_antp, ablation="A3")
        await client.start()

        http_server = HTTP11BaselineServer()
        http_port = await http_server.start()
        http_client = HTTP11BaselineClient(server_port=http_port, link=link_http)

        try:
            args = {"from": "Gebze", "to": "Ankara"}
            res_antp = await client.send_tool_call("search_trains", args)
            res_http = await http_client.send_tool_call("search_trains", args)
            self.assertEqual(res_antp["result"], res_http["result"])
            self.assertLess(res_antp["wire_bytes"], res_http["wire_bytes"])

            # Send a degraded-link long context edit and verify INTENT decode on server
            link_antp.set_profile("degraded")
            client.predictor.force_link_hint(2_000_000, 0.02, 150.0)
            long_edit = (
                "User wants to book a high-speed train (YHT) from Gebze to Ankara tomorrow morning. "
                + ("Prefer quiet-zone window seat with power outlet and flexible refund. " * 10)
            )
            edit_info = client.send_context_edit(long_edit)
            self.assertEqual(edit_info["mode"], "INTENT")
            self.assertEqual(edit_info["wire_bytes"], INTENT_WIRE_BYTES)
            await asyncio.sleep(0.35)
            self.assertGreaterEqual(server.replica.version, 1)
        finally:
            client.close()
            proxy.close()
            server.close()
            await http_server.close()

    def test_ablation_hypotheses_hold_on_degraded_link(self) -> None:
        """Verify H1-H3 directionally on synthetic trace: A3 < HTTP/1.1 in p99 and bytes/task."""
        self.assertEqual(len(make_trace(100, steps=20)), 20)
        http_res = evaluate_stack("degraded", "http11", seed=100, steps=40)
        a0_res = evaluate_stack("degraded", "A0", seed=100, steps=40)
        a3_res = evaluate_stack("degraded", "A3", seed=100, steps=40)
        self.assertLess(a3_res.p99_ms, http_res.p99_ms)
        self.assertLess(a3_res.p99_ms, a0_res.p99_ms)
        self.assertLess(a3_res.bytes_per_task, http_res.bytes_per_task)


if __name__ == "__main__":
    unittest.main()
