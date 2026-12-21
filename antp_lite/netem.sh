#!/usr/bin/env bash
# Optional Linux tc netem script matching Section IX / Table XIV of the ANTP-Lite report.
# Usage: sudo ./netem.sh [good4g|degraded|celledge|outage|clear] [interface]
set -euo pipefail

PROFILE="${1:-degraded}"
DEV="${2:-eth0}"

tc qdisc del dev "$DEV" root 2>/dev/null || true

case "$PROFILE" in
  good4g)
    tc qdisc add dev "$DEV" root netem delay 20ms loss 0.1% rate 20mbit
    ;;
  degraded)
    tc qdisc add dev "$DEV" root netem delay 75ms loss 2% rate 2mbit
    ;;
  celledge)
    tc qdisc add dev "$DEV" root netem delay 150ms loss 5% rate 500kbit
    ;;
  outage)
    tc qdisc add dev "$DEV" root netem loss 100%
    sleep 3
    tc qdisc change dev "$DEV" root netem delay 75ms loss 2% rate 2mbit
    ;;
  clear)
    echo "Cleared netem qdisc on $DEV"
    ;;
  *)
    echo "Unknown profile: $PROFILE (expected good4g|degraded|celledge|outage|clear)" >&2
    exit 1
    ;;
esac
