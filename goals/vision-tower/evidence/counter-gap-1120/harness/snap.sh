#!/usr/bin/env bash
# snap.sh <n> <label> — snapshot the vision + prefix-cache counters from /metrics.
# The rank filter is `,rank="0",` so that attn_dp_rank="0" cannot match it.
set -u
n="$1"; label="$2"
dir=/tmp/cg1120
full="$dir/full-$n.txt"
snap="$dir/m-$n.txt"
probe=$(date +%s%N)
if ! curl -sS -m 20 http://localhost:8083/metrics -o "$full"; then
    echo "SNAPSHOT FAILED: curl could not fetch /metrics" >&2
    exit 1
fi
re='resin:(vision_images_total|vision_seconds_total|vision_cache_hits_total|prefix_cache_(entries|hits_total|misses_total|evictions_total))'
{
    echo "# probe $probe"
    grep -E "^$re\{[^}]*,rank=\"0\"," "$full"
    awk '
        /^resin:(vision_images_total|vision_seconds_total|vision_cache_hits_total|prefix_cache_(entries|hits_total|misses_total|evictions_total))\{/ {
            name = $1; sub(/\{.*/, "", name); sum[name] += $NF; cnt[name]++
        }
        END { for (k in sum) printf "# sum %s %.6f over %d series\n", k, sum[k], cnt[k] }
    ' "$full" | sort
} > "$snap"
{
    md5sum "$snap" | sed "s#.*#&  n=$n label=$label#"
    md5sum "$full" | sed "s#.*#&  n=$n label=$label#"
} >> "$dir/md5.log"
cat "$snap"
