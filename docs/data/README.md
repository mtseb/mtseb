# Selection data

The tables behind the dataset selection (2026-12-06). They are inputs to the metadata files in
`meta/datasets/`, kept so the selection can be checked and rebuilt.

| File | Holds |
|---|---|
| `selection-v1-top50.csv` | the selected datasets per type, with mentions, downloads and test size |
| `ranking.csv` | every candidate: reference score, basis (mentions or downloads), quality check and reason |
| `popularity.tsv` | Zenodo record, downloads and OpenAlex mentions of 231 tsml datasets |
| `refs-papers.tsv` | citation counts of the papers of non-tsml datasets |
| `classification.csv`, `regression.csv` | the earlier per-dataset criteria review (HC2, chance, stability) |
| `scripts/` | the scripts that built these tables |

Sources: tsml-repo commit bf70850 and tsml-eval commit 363ed1c (lists, sizes, reference
results); Zenodo API (downloads); OpenAlex API (mentions), all read on 2026-12-06.
