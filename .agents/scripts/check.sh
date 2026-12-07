#!/usr/bin/env bash
# Progress snapshot: processes, per-log last line and its age, summary, GPU.
cd "$(dirname "$0")/../.." || exit 1  # repository root
date
echo "--- processes"; pgrep -af "overnight.sh|scripts/run.py" | grep -v pgrep | grep -o "run.py.*" | sort -u
echo "--- summary"; cat .tmp/runs/summary.tsv 2>/dev/null
echo "--- active logs (age of last write)"
for f in $(ls -t .tmp/runs/*.log .tmp/run-raw-*.log 2>/dev/null | head -3); do
  echo "$f  $(( $(date +%s) - $(stat -c %Y "$f") ))s ago: $(grep -E 'mtseb\.|passed|failed|Error' "$f" | tail -n 1 | cut -c1-160)"
done
echo "--- task failures"; grep -h ": failed$" .tmp/runs/*.log .tmp/run-raw-*.log 2>/dev/null | cut -c1-160
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
