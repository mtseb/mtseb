"""Check a model's results: one valid result per MTSEB(v1) task. Exit 0 only if all are fine.

Run from the repository root: .venv/bin/python .agents/scripts/verify_results.py <model>
The first output line is the summary that finish_model.sh records.
"""

import json
import math
import sys
from pathlib import Path

import mtseb

model = sys.argv[1]
tasks = {task.name for task in mtseb.get_benchmark("MTSEB(v1)").tasks}
folders = [path for path in Path("results", model).glob("*") if path.is_dir()]
problems = []
found = set()
for folder in folders:
    for path in folder.glob("*.json"):
        if path.name == "model_meta.json":
            continue
        try:
            result = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            problems.append(f"{path.name}: unreadable ({error})")
            continue
        name = result.get("task_name")
        if result.get("model_name") != model:
            problems.append(f"{path.name}: model_name {result.get('model_name')}")
        if name != path.stem:
            problems.append(f"{path.name}: task_name {name}")
        score = result.get("main_score")
        if not isinstance(score, float) or not math.isfinite(score):
            problems.append(f"{path.name}: main_score {score}")
        found.add(name)

missing = sorted(tasks - found)
extra = sorted(found - tasks)
print(
    f"{model}: {len(found & tasks)}/{len(tasks)} tasks, {len(missing)} missing, "
    f"{len(problems)} problems, {len(folders)} revision folder(s)"
)
details = problems[:10] + [f"missing: {name}" for name in missing[:10]]
details += [f"extra: {name}" for name in extra[:5]]
for line in details:
    print("  " + line)
all_fine = not missing and not problems and len(folders) == 1
sys.exit(0 if all_fine else 1)
