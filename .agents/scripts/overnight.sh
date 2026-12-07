#!/usr/bin/env bash
# Benchmark queue: GPU models one at a time (order in .tmp/runs/order.txt), CPU baselines in
# parallel. Resumable (no --overwrite); a failing model is logged and skipped. After each model:
# verify its results and, only if they pass, delete its embedding cache (finish_model.sh).
# Disk guard: if Windows C: (which holds the WSL disk) has less than MIN_FREE_GB (60) GB free,
# finish the current task and stop. Logs and state live in .tmp/runs/ (git-ignored).
# Needs MTSEB_VENVS. Start: setsid nohup bash .agents/scripts/overnight.sh >> .tmp/runs/overnight.out 2>&1 < /dev/null &
cd "$(dirname "$0")/../.." || exit 1  # repository root
: "${MTSEB_VENVS:?set MTSEB_VENVS to the folder that holds the model venvs}"
export MTSEB_VENVS
PY=.venv/bin/python
POWERSHELL=${POWERSHELL:-/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe}
RUNS=.tmp/runs
SUMMARY=$RUNS/summary.tsv
PAUSE=$RUNS/PAUSED
MIN_FREE_GB=${MIN_FREE_GB:-60}
mkdir -p "$RUNS"
rm -f "$PAUSE"
[ -f "$SUMMARY" ] || echo -e "model\ttests\ttasks_done\ttasks_failed\tminutes\tfinished" > "$SUMMARY"

free_gb() {
  "$POWERSHELL" -NoProfile -Command \
    "[math]::Floor((Get-PSDrive C).Free / 1GB)" < /dev/null 2>/dev/null | tr -d '\r'
}

disk_guard() {  # every 10 minutes; on low space stop runs once their current task is done
  while true; do
    free=$(free_gb)
    if [ -n "$free" ] && [ "$free" -lt "$MIN_FREE_GB" ]; then
      echo "$(date -Is) C: has ${free} GB free (< ${MIN_FREE_GB}); pausing" > "$PAUSE"
      for pid in $(pgrep -f "scripts/run.py --model"); do
        log=$(ls -t $RUNS/*.log | head -1)
        before=$(grep -c ': running$' "$log")
        until [ "$(grep -c ': running$' "$log")" -gt "$before" ] || ! kill -0 "$pid" 2>/dev/null; do sleep 5; done
      done
      pkill -f "scripts/run.py --model"
      return
    fi
    sleep 600
  done
}

run_model() {  # $1 = model, $2 = "gpu" or "cpu"
  local m=$1 log=$RUNS/$1.log start tests done failed
  [ -f "$PAUSE" ] && return
  start=$(date +%s)
  if [ "$2" = cpu ]; then export CUDA_VISIBLE_DEVICES=""; tests=n/a
  else
    echo "=== $(date -Is) contract tests" >> "$log"
    if $PY scripts/run.py --model "$m" --test >> "$log" 2>&1; then tests=pass; else tests=fail; fi
  fi
  if [ "$tests" != fail ]; then
    echo "=== $(date -Is) run" >> "$log"
    $PY scripts/run.py --model "$m" >> "$log" 2>&1
    echo "=== $(date -Is) exit $?" >> "$log"
  fi
  [ -f "$PAUSE" ] && return
  done=$(ls results/"$m"/*/*.json 2>/dev/null | grep -vc model_meta.json)
  failed=$(awk '/^=== .* run$/ {n = 0} /: failed$/ {n++} END {print n + 0}' "$log")
  echo -e "$m\t$tests\t$done\t$failed\t$(( ($(date +%s) - start) / 60 ))\t$(date -Is)" >> "$SUMMARY"
  [ "$tests" != fail ] && bash .agents/scripts/finish_model.sh "$m" "$log"
}

is_finished() {  # verified already (its cache is gone)
  awk -F'\t' -v m="$1" '$1 == m && $2 == "verified" {f = 1} END {exit !f}' $RUNS/verified.tsv 2>/dev/null
}

cpu_queue() {
  for m in catch22 minirocket; do is_finished "$m" || (run_model "$m" cpu); done
}

gpu_queue() {
  while read -r m _; do
    [ -f "$PAUSE" ] && break
    free=$(free_gb)
    if [ -n "$free" ] && [ "$free" -lt "$MIN_FREE_GB" ]; then
      echo "$(date -Is) C: has ${free} GB free before $m; pausing" > "$PAUSE"; break
    fi
    is_finished "$m" || (run_model "$m" gpu < /dev/null)
  done < $RUNS/order.txt
}

disk_guard &
guard=$!
cpu_queue &
cpu=$!
gpu_queue
wait $cpu
kill $guard 2>/dev/null
echo "QUEUE ENDED $(date -Is) $(cat $PAUSE 2>/dev/null)" >> "$SUMMARY"
