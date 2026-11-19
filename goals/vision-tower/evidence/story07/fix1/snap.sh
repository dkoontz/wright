#!/usr/bin/env bash
# Print summed vision + prefix-cache counters across ranks from /metrics.
curl -s -m 10 http://localhost:8083/metrics | awk '
/^resin:vision_images_total/ {img+=$NF}
/^resin:vision_seconds_total/ {sec+=$NF}
/^resin:vision_cache_hits_total/ {hit+=$NF}
/^resin:prefix_cache_hits_total/ {ph+=$NF}
END {printf "vision_images_total %.0f\nvision_seconds_total %.4f\nvision_cache_hits_total %.0f\nprefix_cache_hits_total %.0f\n", img, sec, hit, ph}'
