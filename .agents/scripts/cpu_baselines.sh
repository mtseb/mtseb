#!/usr/bin/env bash
# catch22 and minirocket on CPU, standalone (overnight.sh already runs them). They have no wrapper contract tests (pytest exits 5 with
# nothing selected), so the run starts directly; their tests are in tests/models/test_baselines.py.
cd "$(dirname "$0")/../.." || exit 1  # repository root
: "${MTSEB_VENVS:?set MTSEB_VENVS to the folder that holds the model venvs}"
export MTSEB_VENVS CUDA_VISIBLE_DEVICES=""
mkdir -p .tmp/runs
for m in ${MODELS:-catch22 minirocket}; do
  start=$(date +%s); log=.tmp/runs/$m.log
  echo "=== $(date -Is) run" >> "$log"
  .venv/bin/python scripts/run.py --model "$m" >> "$log" 2>&1
  echo "=== $(date -Is) exit $?" >> "$log"
  done=$(ls results/"$m"/*/*.json 2>/dev/null | grep -vc model_meta.json)
  failed=$(grep -c ': failed$' "$log")
  echo -e "$m\tn/a\t$done\t$failed\t$(( ($(date +%s) - start) / 60 ))\t$(date -Is)" >> .tmp/runs/summary.tsv
done
