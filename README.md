# ANTP-Lite — Predictive Meaning-Aware Transport & Semantic Delta Sync for AI Agent Traffic

Term project repository for **CSE 476/575 (AI for Mobile Communications Networks, Fall 2026)** at Gebze Technical University.

- **Authors:** Edip Zahit Güney (`220104004042`) & Nuri Ziya Kırtepe (`210104004027`)
- **Instructor:** Prof. Dr. Hasari Çelebi
- **Repository:** https://github.com/nziyak/antp-lite

---

## Repository Contents

| Path | Description |
| :--- | :--- |
| `antp_lite/` | Full Python `asyncio` UDP ANTP-Lite prototype (all modules from Section X / Table XV), HTTP/1.1 TCP baseline, live interactive web demo app, CLI benchmark suite, and Table XVI unit/integration tests |
| `mobile_netw (2).pdf` | Term project final report |
| `ANTP-Lite Predictive Meaning-Aware Transport for AI Agents.pptx.pdf` | Project presentation slides (20 slides) |
| `antp-lite-explainer(1).html` | Standalone interactive browser explainer (Appendix A) |
| `CSE 476 575 F26 Term project guidelines.pdf` | Course term project guidelines |
| `HOW_TO_RUN.txt` | Concise quick-start instructions for grading & reproduction |

---

## Quick Start (Zero External Dependencies — Python 3.10+)

```bash
cd antp_lite

# 1. Start the live interactive demo app (real UDP ANTP-Lite vs TCP HTTP/1.1)
python3 app.py
# Open http://127.0.0.1:8765

# 2. Run the CLI evaluation benchmark (HTTP/1.1, gRPC, ANTP-Lite A0–A3)
python3 benchmark.py

# 3. Run all unit & integration tests (Table XVI)
python3 -m unittest discover -s tests -v
```

See [HOW_TO_RUN.txt](HOW_TO_RUN.txt) and [antp_lite/README.md](antp_lite/README.md) for full details.
