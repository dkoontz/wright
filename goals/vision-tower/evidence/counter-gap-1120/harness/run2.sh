#!/usr/bin/env bash
set -u
cd /tmp/cg1120
run() {
    step="$1"; body="$2"; lo="$3"; hi="$4"
    echo "=== $step ($body) ==="
    /tmp/cg1120/snap.sh "$lo" "$step-before" >/dev/null
    python3 /tmp/cg1120/req.py "/tmp/cg1120/$body.json" > "$step.resp" 2>&1
    echo "req_rc=$?" >> "$step.resp"
    /tmp/cg1120/snap.sh "$hi" "$step-after" >/dev/null
    grep -E '^(status|answer|finish_reason|usage|wall_seconds|req_rc)' "$step.resp"
    sleep 2
}
run S2 body-b 15 16
run S3 body-b 17 18
run S4 body-b 19 20
run S5 body-a 21 22
run S6 body-a 23 24
run S7 body-c 25 26
