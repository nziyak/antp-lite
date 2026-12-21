#!/usr/bin/env python3
"""ANTP-Lite CLI Benchmark Runner (Section X-E & XI).

Evaluates HTTP/1.1, gRPC, and ANTP-Lite ablations (A0, A1, A2, A3) across the four
mobile link profiles (Good 4G, Degraded, Cell Edge, 3s Outage) over disjoint seeds.

Usage:
    python3 benchmark.py
    python3 benchmark.py --profiles degraded celledge --steps 80 --out results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from antp.agent_sim import run_benchmark_matrix


def format_table(rows: list[dict]) -> str:
    header = (
        f"{'Profile':<10} {'Stack':<7} {'p50 (ms)':>9} {'p99 (ms)':>9} "
        f"{'Bytes/Step':>11} {'Outage (ms)':>12} {'Recall':>7} {'Paused':>7} {'Retx':>5}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    last_prof = None
    for r in rows:
        if last_prof is not None and r["profile"] != last_prof:
            lines.append(sep)
        last_prof = r["profile"]
        outage_str = f"{r['outage_recovery_ms']:.1f}" if r["outage_recovery_ms"] > 0 else "-"
        recall_str = f"{r['predictor_recall']*100:.0f}%" if r["stack"] in ("A1", "A3") else "-"
        paused_str = f"{r['bulk_paused_ratio']*100:.0f}%" if r["stack"] in ("A1", "A3") else "-"
        lines.append(
            f"{r['profile']:<10} {r['stack']:<7} {r['p50_ms']:>9.1f} {r['p99_ms']:>9.1f} "
            f"{r['bytes_per_task']:>11.0f} {outage_str:>12} {recall_str:>7} {paused_str:>7} {r['retransmits']:>5d}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ANTP-Lite vs HTTP/1.1 & gRPC benchmarks.")
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=["good4g", "degraded", "celledge", "outage"],
        choices=["good4g", "degraded", "celledge", "outage"],
    )
    parser.add_argument(
        "--stacks",
        nargs="+",
        default=["http11", "grpc", "A0", "A1", "A2", "A3"],
        choices=["http11", "grpc", "A0", "A1", "A2", "A3"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--theta", type=float, default=0.35)
    parser.add_argument("--out", type=str, default="", help="Optional JSON output file path.")
    args = parser.parse_args()

    print(
        f"Running ANTP-Lite evaluation: profiles={args.profiles}, "
        f"stacks={args.stacks}, seeds={args.seeds}, steps={args.steps}, theta={args.theta}\n"
    )
    rows = run_benchmark_matrix(
        profiles=args.profiles,
        stacks=args.stacks,
        seeds=args.seeds,
        steps=args.steps,
        theta=args.theta,
    )
    print(format_table(rows))

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nSaved JSON results to {out_path}")


if __name__ == "__main__":
    main()
