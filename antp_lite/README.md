# ANTP-Lite: Predictive Meaning-Aware Transport & Semantic Delta Sync for AI Agent Traffic

Reference prototype, live interactive demo app, benchmark suite, and unit tests for our **CSE 476/575 (AI for Mobile Communications Networks, Fall 2026)** term project at Gebze Technical University.

**Authors:** Edip Zahit Güney (220104004042) & Nuri Ziya Kırtepe (210104004027)  
**Instructor:** Prof. Dr. Hasari Çelebi  
**Repository:** https://github.com/nziyak/antp-lite

---

## Quick Start (Zero Dependencies — Python 3.10+)

No `pip install` or `sudo` is required. The prototype runs out of the box with the Python standard library (and automatically uses `scikit-learn` / `sentence-transformers` if installed).

### 1. Launch the Live Interactive Demo App
```bash
python3 app.py
```
Open **http://127.0.0.1:8765** in your browser.
- Runs a **real localhost UDP ANTP-Lite client & server** alongside a **real TCP HTTP/1.1 + JSON baseline** through an emulated mobile link (Good 4G, Degraded, Cell Edge, 3s Outage).
- **Tab 1 — Live Mobile AI Agent:** Walk through the Gebze → Ankara train-booking agent, inject 32 KB background BULK history, compress long context edits into fixed 418 B `INTENT` frames on degraded links, drop a `DELTA` to trigger `CONTROL RESYNC` + `SNAPSHOT`, or trigger a 3 s tunnel blackout.
- **Tab 2 — Head-to-Head Benchmarks:** Run synthetic agent traces across `HTTP/1.1`, `gRPC`, and ANTP-Lite ablations `A0`–`A3` and compare p50/p99 step completion time, bytes per task, and outage recovery.
- **Tab 3 — Wire Frame & Security Lab:** Craft real binary ANTP-Lite frames (including Table IX's `search_trains` worked example) and test live Priority Spoofing, Payload Tampering, Forged Key, Replay, and Old Replay (>64) attacks against the server's HMAC-SHA256 verifier and 64-wide sliding replay window.

### 2. Run the CLI Benchmark Suite
```bash
python3 benchmark.py
```
Optional flags:
```bash
python3 benchmark.py --profiles good4g degraded celledge outage --steps 60 --out results.json
```

### 3. Run All Unit & Integration Tests (Table XVI)
```bash
python3 -m unittest discover -s tests -v
```

---

## Project Structure (Matches Section X, Table XV of the Report)

```text
antp_lite/
├── app.py                   # Live interactive web demo backed by real UDP/TCP sockets
├── benchmark.py             # CLI evaluation runner (HTTP/1.1, gRPC, ANTP-Lite A0–A3)
├── netem.sh                 # Optional Linux tc netem script (Section IX)
├── requirements.txt         # Optional ML dependencies (numpy, scikit-learn, sentence-transformers)
├── web/
│   └── index.html           # Mobile AI Agent + Live Protocol Monitor + Benchmark + Security UI
├── antp/
│   ├── frame.py             # 18-byte binary header (!BBHIIIH), 0–1200 B payload, 16-byte HMAC-SHA256
│   ├── security.py          # Constant-time HMAC verification + 64-bit sliding replay window bitmap
│   ├── classifier.py        # Conservative rule-first traffic classifier (CONTROL / DELTA / BULK)
│   ├── delta.py             # Versioned ContextStore / ContextReplica, gap buffering, RESYNC & SNAPSHOT
│   ├── semantic.py          # 384-dim sentence encoder, int8 quantization (418 B INTENT), cosine decoder
│   ├── scheduler.py         # Strict-priority queues (QC/QD/QB), BULK pause state machine, ACK/NACK/RTO
│   ├── predictor.py         # 50 ms ML burst predictor (GBDT + counting baseline) & degraded-mode flag
│   ├── link_emulator.py     # Emulated mobile link (Good 4G, Degraded, Cell Edge, 3s Outage, 32 KB FIFO)
│   ├── transport.py         # Real asyncio UDP client, link proxy, and server endpoints
│   ├── agent_sim.py         # Synthetic log-normal agent trace generator & ablation benchmark runner
│   └── baselines/
│       └── http11.py        # Real asyncio HTTP/1.1 + JSON over TCP baseline
└── tests/
    └── test_antp_lite.py    # Unit & end-to-end integration tests covering all Table XVI cases
```
