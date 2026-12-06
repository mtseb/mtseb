# MTSEB: Massive Time Series Embedding Benchmark

MTSEB measures how useful the vectors of a time series model are, the way
[mteb](https://github.com/embeddings-benchmark/mteb) does for text. A frozen model turns each
series (or window) into one vector; a small, fixed pipeline per task type turns the vectors into
a score.

| Type | What the vectors are used for | Main score |
|---|---|---|
| Classification | logistic regression on the official train split | accuracy |
| Clustering | k-means on the test split | V-measure |
| Regression | ridge regression on the official train split | R² |
| Anomaly | distance to the anomaly-free start of the series | VUS-PR |
| Segmentation | change points where the vectors change | Covering |
| Retrieval | find another window of the same series, or the next window | nDCG@10 |

Every score a pipeline computes is stored; the main score is only the default.

## Use

```python
import mtseb

tasks = mtseb.get_tasks(types=[mtseb.TaskType.CLASSIFICATION])
model = mtseb.get_model("raw")
results = mtseb.evaluate(model, tasks, data_folder=..., results_folder=..., cache_folder=...)
```

From the command line, each model runs in its own virtual environment:

```bash
python scripts/download.py                     # every dataset, checksum-checked
python scripts/run.py --model raw              # all MTSEB(v1) tasks
python scripts/run.py --model raw --test       # the model's contract tests (GPU models: owner's OK)
python scripts/leaderboard.py results leaderboard.csv
```

## Folders and environment variables

Data, embeddings and results live in three folders inside the repository: `data/`,
`cache/` and `results/`. All three are in `.gitignore`, so git never sees them, and data is
never committed. `results/` is its own git repository, a clone of
[github.com/mtseb/results](https://github.com/mtseb/results):

```bash
git clone git@github.com:mtseb/results.git results
mkdir -p data cache
```

| Folder | Holds | Override with |
|---|---|---|
| `data/` | downloaded datasets, one folder per source | `MTSEB_DATA` |
| `cache/` | cached embeddings: `embeddings/<model>/<revision>/<dataset>/<key>.npy` | `MTSEB_CACHE` |
| `results/` | the results repository: `<model>/<revision>/<task>.json` and `model_meta.json` | `MTSEB_RESULTS` |

The three variables are optional; set one only to keep that folder somewhere else. One
variable is required: `MTSEB_VENVS`, the folder that holds one virtual environment per
model, named in its metadata file (see `.env.example`).

## Repository

| Path | Holds |
|---|---|
| `docs/` | rules, the four axes, dataset and model selection, one file per task type |
| `meta/datasets/` | one TOML file per dataset: source, checksum, licence, axes, in/out with reason |
| `meta/models/` | one TOML file per model: revision, layer, pooling, venv, pretraining data |
| `mtseb/` | the package: `datasets/` loaders, `models/` wrappers, `pipelines/` one per type |
| `scripts/` | `download.py`, `run.py`, `leaderboard.py` |
| `tests/` | tests of our code, and contract tests of every model's output |

## Versioning

The package version follows semantic versioning; a change that can change any score is a minor
bump. Every result file records the MTSEB version, the git commit and whether the working tree
was modified, the dataset revision, the model revision, the hardware and the run time.

## Licences

MTSEB never redistributes data: each loader downloads from the original source. Every dataset
file records its licence and where that licence is stated. Datasets with a non-commercial
licence are marked `research-only`; datasets without a stated licence, or behind a request
form, are left out. See `docs/datasets.md`.
