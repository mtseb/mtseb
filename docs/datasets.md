# Datasets

Dataset selection is the most important part of MTSEB: one bad dataset can change the order
of the models. Every dataset therefore has a metadata file in `meta/datasets/` with a decision
(`in` or `out`) and a written reason that anyone can check from public numbers.

## Selection (approved by the owner, 2026-12-06)

Phase 1 uses only established, ready datasets. For each type:

1. Three checks first:
   - test set of at least 100 cases;
   - not saturated: the best published method (HC2, tsml-eval reference results) is below 0.99
     accuracy;
   - one dataset per family: when several datasets share the same recordings, keep the one with
     the largest test set.
2. Then rank by references: the number of OpenAlex works that mention the dataset name with
   the archive name. Common English names (Computers, Trace, Fish, ...) inflate this count; for
   those, the Zenodo download rank is used instead.
3. Keep up to 50 datasets per type.

Result: Classification 50 (all UCR/UEA), Clustering 50 (test set of at least 300),
Regression all 31 TSER datasets that pass, Anomaly about 20 TSB-AD sources, Segmentation TSSB,
TCPD and HAS, Retrieval GIFT-Eval and Monash. The full tables and the scripts that made them
are in [data/](data/README.md). The earlier, stricter criteria review is in
`data/classification.csv` and `data/regression.csv`.

Finance is nearly absent from the ready datasets; finance tasks are added to v1 in a later step.

## Licences (approved by the owner, 2026-12-06 19:14 Oslo)

1. MTSEB never redistributes data; every loader downloads from the original source.
2. An explicit open licence (CC BY, CC0, MIT, Apache, BSD, ODC-By, ...): in.
3. A non-commercial licence (CC BY-NC, CC BY-NC-SA): in, marked `research-only`.
4. No stated licence, or access behind a form or agreement (Yahoo Webscope, WRDS, SWaT): out.

Each metadata file records the licence (`license`), what it allows (`license_use`) and where
the licence is stated (`license_source`).
