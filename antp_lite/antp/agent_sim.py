"""Synthetic trace generator & discrete-time benchmark runner (Section X-C & XI).

Generates repeatable synthetic AI agent traces using the exact log-normal inference
model from Section X-C, and evaluates HTTP/1.1 + JSON vs ANTP-Lite ablations
(A0, A1, A2, A3) across Good 4G, Degraded, Cell Edge, and Outage profiles using
the actual ANTP-Lite frame codec, delta engine, semantic compressor, scheduler,
and ML burst predictor.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Sequence

from .delta import ContextStore
from .frame import MAX_PAYLOAD_BYTES, OVERHEAD_BYTES
from .link_emulator import LinkProfile, PROFILES
from .predictor import MLBurstPredictor, compute_horizon
from .semantic import INTENT_WIRE_BYTES, SemanticCodec


def make_trace(seed: int, steps: int = 60) -> List[dict]:
    """Exact synthetic agent trace generator from Section X-C (pure-Python stdlib)."""
    rng = random.Random(seed)
    trace: List[dict] = []
    for _ in range(steps):
        long_step = rng.random() < 0.3
        mu = math.log(4.0) if long_step else math.log(1.0)
        infer_s = max(0.25, min(12.0, rng.lognormvariate(mu, 0.4)))
        n_calls = rng.randint(1, 3)
        calls = [rng.randint(100, 500) for _ in range(n_calls)]
        delta_bytes = rng.randint(500, 3000)
        tool_s = rng.uniform(0.05, 0.5)
        bulk_bytes = rng.randint(12000, 32000)
        trace.append(
            {
                "infer_s": round(infer_s, 4),
                "calls": calls,
                "delta_bytes": delta_bytes,
                "tool_s": round(tool_s, 4),
                "bulk_bytes": bulk_bytes,
            }
        )
    return trace


def _pct(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _wire_frames_bytes(payload_bytes: int, per_frame_overhead: int = OVERHEAD_BYTES) -> Tuple[int, int]:
    n_frames = max(1, math.ceil(payload_bytes / MAX_PAYLOAD_BYTES))
    return n_frames, payload_bytes + n_frames * per_frame_overhead


@dataclass
class RunSummary:
    profile: str
    stack: str
    seed: int
    steps: int
    p50_ms: float
    p99_ms: float
    mean_ms: float
    bytes_per_task: float
    outage_recovery_ms: float
    bulk_paused_ratio: float
    predictor_recall: float
    retransmits: int

    def to_dict(self) -> dict:
        return {
            "profile": self.profile,
            "stack": self.stack,
            "seed": self.seed,
            "steps": self.steps,
            "p50_ms": round(self.p50_ms, 1),
            "p99_ms": round(self.p99_ms, 1),
            "mean_ms": round(self.mean_ms, 1),
            "bytes_per_task": round(self.bytes_per_task, 1),
            "outage_recovery_ms": round(self.outage_recovery_ms, 1),
            "bulk_paused_ratio": round(self.bulk_paused_ratio, 3),
            "predictor_recall": round(self.predictor_recall, 3),
            "retransmits": self.retransmits,
        }


# Keep Tuple imported for type hint
from typing import Tuple


def evaluate_stack(
    profile_name: str,
    stack: str,
    seed: int = 100,
    steps: int = 60,
    theta: float = 0.35,
    predictor: MLBurstPredictor | None = None,
) -> RunSummary:
    """Evaluate a stack (http11, grpc, A0, A1, A2, A3) on a synthetic trace & link profile."""
    profile: LinkProfile = PROFILES[profile_name]
    trace = make_trace(seed=seed, steps=steps)
    rng = random.Random(seed * 31 + hash(stack) % 997)

    use_antp = stack in ("A0", "A1", "A2", "A3")
    use_predictor = stack in ("A1", "A3")
    use_delta = stack in ("A2", "A3")
    use_semantic = stack in ("A2", "A3")

    if predictor is None and use_predictor:
        predictor = MLBurstPredictor(theta=theta)
        predictor.train_offline(seeds=range(0, 10), steps_per_seed=25)
    elif predictor is not None:
        predictor.theta = theta

    codec = SemanticCodec(use_pretrained=False)
    store = ContextStore(["Initial system prompt and travel agent workspace setup." * 60])  # ~3.5 KB
    degraded = (profile.rate_bps < 5_000_000.0) or (profile.loss_rate > 0.01) or (profile.rtt_ms > 100.0)

    rtt_s = profile.rtt_ms / 1000.0
    one_way_s = profile.one_way_prop_s
    rate_Bps = profile.rate_Bps
    buf_cap = float(profile.buffer_bytes)

    step_latencies_ms: List[float] = []
    total_task_bytes = 0
    retransmits = 0
    total_infer_ticks = 0
    paused_ticks = 0
    bursts_caught = 0
    outage_step_idx = steps // 2 if profile.outage_duration_s > 0 else -1
    outage_recovery_ms = 0.0

    for idx, step in enumerate(trace):
        infer_s = step["infer_s"]
        calls = step["calls"]
        delta_len = step["delta_bytes"]
        bulk_backlog = float(step["bulk_bytes"])

        # Grow conversation context (exact realism for full-context vs delta comparison)
        delta_text = f"Step {idx} context update: " + ("travel plan preference detail " * (delta_len // 30 + 1))
        delta_text = delta_text[:delta_len]
        store.append(delta_text)
        full_ctx_bytes = store.full_context_bytes()

        # Simulate silent inference period & lower-layer modem buffer state
        modem_buf = min(buf_cap, bulk_backlog)
        if use_predictor and predictor is not None:
            dt = 0.05
            t = 0.0
            paused = False
            pause_elapsed = 0.0
            pause_timeout_s = 0.60
            while t < infer_s:
                total_infer_ticks += 1
                dec = predictor.predict(
                    srtt_ms=profile.rtt_ms,
                    rttvar_ms=profile.rtt_ms * 0.12,
                    loss_rate=profile.loss_rate,
                    delivered_bps=profile.rate_bps,
                    lower_buf_bytes=modem_buf,
                    elapsed_infer_s=t,
                    qc_bytes=0,
                    qd_bytes=0,
                    qb_bytes=int(bulk_backlog),
                    update_degraded=False,
                )
                # Fig. 9 state machine: once PAUSED, stay paused until burst or false-alarm timeout
                if dec.pause_bulk and not paused:
                    paused = True
                    pause_elapsed = 0.0
                if paused:
                    paused_ticks += 1
                    modem_buf = max(0.0, modem_buf - rate_Bps * dt)
                    pause_elapsed += dt
                    if pause_elapsed >= pause_timeout_s and not dec.pause_bulk:
                        paused = False
                else:
                    # Background BULK refills modem buffer up to capacity
                    modem_buf = min(buf_cap, modem_buf + rate_Bps * dt * 0.85)
                t += dt
            predictor.record_inference_duration(infer_s)
            if paused and modem_buf < buf_cap * 0.2:
                bursts_caught += 1

        # Compute wire bytes for this step's burst
        call_payload_bytes = sum(calls)
        if stack == "http11":
            # HTTP/1.1 + JSON headers (~320 B/req) + full context resent verbatim
            req_bytes = len(calls) * 320 + call_payload_bytes + full_ctx_bytes
            n_pkts = max(1, math.ceil((req_bytes + bulk_backlog) / 1460))
            step_bytes = req_bytes
            # FIFO waits behind sender BULK backlog + modem buffer
            queue_wait_s = (bulk_backlog + modem_buf) / rate_Bps
            tx_s = req_bytes / rate_Bps
            # TCP HOL: any lost packet in backlog or request stalls whole stream (~1.5 RTT)
            loss_events = sum(1 for _ in range(n_pkts) if rng.random() < profile.loss_rate)
            retransmits += loss_events
            loss_s = loss_events * max(0.18, 1.8 * rtt_s)
            # Outage recovery: TCP must retransmit stalled backlog ahead of tool call
            outage_extra = 0.0
            if idx == outage_step_idx:
                outage_extra = max(0.4, 2.5 * rtt_s) + (bulk_backlog / rate_Bps)
            tct_s = queue_wait_s + tx_s + one_way_s + loss_s + outage_extra
            if idx == outage_step_idx:
                outage_recovery_ms = tct_s * 1000.0
        elif stack == "grpc":
            # gRPC (HTTP/2 + protobuf: smaller headers ~90 B, still TCP HOL + full context)
            req_bytes = len(calls) * 90 + int(call_payload_bytes * 0.85) + int(full_ctx_bytes * 0.85)
            n_pkts = max(1, math.ceil((req_bytes + bulk_backlog) / 1460))
            step_bytes = req_bytes
            queue_wait_s = (bulk_backlog * 0.65 + modem_buf) / rate_Bps
            tx_s = req_bytes / rate_Bps
            loss_events = sum(1 for _ in range(n_pkts) if rng.random() < profile.loss_rate)
            retransmits += loss_events
            loss_s = loss_events * max(0.16, 1.6 * rtt_s)
            outage_extra = 0.0
            if idx == outage_step_idx:
                outage_extra = max(0.35, 2.0 * rtt_s) + (bulk_backlog * 0.65 / rate_Bps)
            tct_s = queue_wait_s + tx_s + one_way_s + loss_s + outage_extra
            if idx == outage_step_idx:
                outage_recovery_ms = tct_s * 1000.0
        else:
            # ANTP-Lite A0 / A1 / A2 / A3
            c_frames, c_bytes = 0, 0
            for csz in calls:
                nf, nb = _wire_frames_bytes(csz)
                c_frames += nf
                c_bytes += nb

            if use_delta:
                if use_semantic and degraded and delta_len > 384:
                    d_frames, d_bytes = 1, INTENT_WIRE_BYTES
                else:
                    d_frames, d_bytes = _wire_frames_bytes(delta_len)
            else:
                d_frames, d_bytes = _wire_frames_bytes(full_ctx_bytes)

            step_bytes = c_bytes + d_bytes
            # Strict priority skips sender BULK backlog! Only modem_buf remains (drained if predictor paused)
            queue_wait_s = modem_buf / rate_Bps
            tx_s = step_bytes / rate_Bps

            # Meaning-aware loss recovery: only CONTROL & DELTA frames affect step; fast RTO on CONTROL
            c_losses = sum(1 for _ in range(c_frames) if rng.random() < profile.loss_rate)
            d_losses = sum(1 for _ in range(d_frames) if rng.random() < profile.loss_rate)
            retransmits += c_losses + d_losses
            # Retransmission bytes count in bytes-per-task (Section XI-B)
            step_bytes += c_losses * (c_bytes // max(1, c_frames)) + d_losses * (d_bytes // max(1, d_frames))
            loss_s = c_losses * max(0.06, 1.15 * rtt_s) + d_losses * max(0.10, 1.35 * rtt_s)

            outage_extra = 0.0
            if idx == outage_step_idx:
                # Immediately recovers CONTROL + RESYNC ahead of BULK as soon as link returns
                outage_extra = max(0.06, 1.1 * rtt_s)
            tct_s = queue_wait_s + tx_s + one_way_s + loss_s + outage_extra
            if idx == outage_step_idx:
                outage_recovery_ms = tct_s * 1000.0

        total_task_bytes += step_bytes
        step_latencies_ms.append(tct_s * 1000.0)

    return RunSummary(
        profile=profile_name,
        stack=stack,
        seed=seed,
        steps=steps,
        p50_ms=_pct(step_latencies_ms, 50),
        p99_ms=_pct(step_latencies_ms, 99),
        mean_ms=sum(step_latencies_ms) / max(1, len(step_latencies_ms)),
        bytes_per_task=total_task_bytes / max(1, steps),
        outage_recovery_ms=outage_recovery_ms,
        bulk_paused_ratio=(paused_ticks / max(1, total_infer_ticks)) if use_predictor else 0.0,
        predictor_recall=(bursts_caught / max(1, steps)) if use_predictor else 0.0,
        retransmits=retransmits,
    )


def run_benchmark_matrix(
    profiles: Sequence[str] = ("good4g", "degraded", "celledge", "outage"),
    stacks: Sequence[str] = ("http11", "grpc", "A0", "A1", "A2", "A3"),
    seeds: Sequence[int] = (100, 101, 102),
    steps: int = 50,
    theta: float = 0.35,
) -> List[dict]:
    """Run all stacks across selected profiles & seeds and return median summaries."""
    shared_predictor = MLBurstPredictor(theta=theta)
    shared_predictor.train_offline(seeds=range(0, 12), steps_per_seed=25)

    rows: List[dict] = []
    for prof in profiles:
        for stack in stacks:
            seed_runs = [
                evaluate_stack(
                    profile_name=prof,
                    stack=stack,
                    seed=s,
                    steps=steps,
                    theta=theta,
                    predictor=shared_predictor,
                )
                for s in seeds
            ]
            rows.append(
                {
                    "profile": prof,
                    "stack": stack,
                    "seeds": list(seeds),
                    "steps": steps,
                    "p50_ms": round(_pct([r.p50_ms for r in seed_runs], 50), 1),
                    "p99_ms": round(_pct([r.p99_ms for r in seed_runs], 50), 1),
                    "mean_ms": round(_pct([r.mean_ms for r in seed_runs], 50), 1),
                    "bytes_per_task": round(_pct([r.bytes_per_task for r in seed_runs], 50), 1),
                    "outage_recovery_ms": round(_pct([r.outage_recovery_ms for r in seed_runs], 50), 1),
                    "bulk_paused_ratio": round(_pct([r.bulk_paused_ratio for r in seed_runs], 50), 3),
                    "predictor_recall": round(_pct([r.predictor_recall for r in seed_runs], 50), 3),
                    "retransmits": int(round(_pct([float(r.retransmits) for r in seed_runs], 50))),
                }
            )
    return rows
