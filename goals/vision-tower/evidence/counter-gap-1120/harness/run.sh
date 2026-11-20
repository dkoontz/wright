#!/usr/bin/env bash
# run.sh — steps S2..S7: snapshot, one request, snapshot. Sequential, nothing else.
set -u
cd /tmp/cg1120
# step: name body
run() {
    step="$1"; body="$2"; lo="$3"; hi="$4"
    echo "=== $step ($body) ==="
    /tmp/cg1120/snap.sh "$lo" "$step-before" >/dev/null
    python3 /tmp/cg1120/req.py "/tmp/cg1120/$body" > "$step.resp" 2>&1
    rc=$?
    echo "req_rc=$rc" >> "$step.resp"
    /tmp/cg1120/snap.sh "$hi" "$step-after" >/dev/null
    grep -E '^(status|answer|finish_reason|usage|wall_seconds|req_rc)' "$step.resp"
    sleep 2
}
run S2 body-b 03 04
run S3 body-b 05 06
run S4 body-b 07 08
run S5 body-a 09 10
run S6 body-a 11 12
run S7 body-c 13 14
