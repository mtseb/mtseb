#!/usr/bin/env bash
# Verify a finished model's results; only if they pass, delete its embedding cache.
# Usage: .agents/scripts/finish_model.sh <model> <log>   (log usually .tmp/runs/<model>.log)
cd "$(dirname "$0")/../.." || exit 1  # repository root
m=$1; log=$2; out=.tmp/runs/verified.tsv
[ -f "$out" ] || echo -e "model\tresult\tdetail\tfreed_gb\tdate" > "$out"
check=$(.venv/bin/python .agents/scripts/verify_results.py "$m" 2>/dev/null | head -1)
.venv/bin/python .agents/scripts/verify_results.py "$m" > /dev/null 2>&1; ok=$?
# Failures of the last run only (the lines after the last "=== ... run" marker).
last_failed=$(awk '/^=== .* run$/ {n = 0} /: failed$/ {n++} END {print n + 0}' "$log" 2>/dev/null || echo 0)
if [ "$ok" -eq 0 ] && [ "$last_failed" -eq 0 ]; then
  cache=cache/embeddings/$m
  freed=$(du -sb "$cache" 2>/dev/null | awk '{printf "%.1f", $1 / 1e9}')
  rm -rf -- "$cache"
  echo -e "$m\tverified\t$check\t${freed:-0}\t$(date -Is)" >> "$out"
else
  echo -e "$m\tNOT verified (cache kept)\t$check; failed in last run: $last_failed\t0\t$(date -Is)" >> "$out"
fi
