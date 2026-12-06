# ruff: noqa: E501  (the model table below keeps one model per line)
"""Write meta/models/<name>.toml for the v1 models and baselines.

Facts come from the 093 run on the GPU machine (2026-12-05): the Hugging Face revision in
the local cache (refs/main), the vector size D read from the embeddings, the context length
from each model's config.json, the venv each model ran in, and the layer read. Pretraining
data comes from docs/data/training-data.md (audit of 2026-12-06).

Licence, release date and parameter count are "unknown" until they are read from the
Hugging Face model cards on the GPU machine.

    python docs/data/scripts/model_meta.py
"""

import json
from dataclasses import dataclass
from pathlib import Path

OUT = Path("meta/models")
UNKNOWN_CONTEXT = 2048  # context not in config.json: conservative value, longer input resampled

# TSB-AD datasets whose source is part of TSB-UAD, which MOMENT saw (train parts).
TSB_UAD = (
    "Daphnet-M", "Daphnet-U", "Genesis-M", "MGAB-U", "MITDB-M", "MITDB-U", "MSL-M", "MSL-U",
    "NAB-U", "OPPORTUNITY-M", "OPPORTUNITY-U", "SMAP-M", "SMAP-U", "SMD-M", "SMD-U", "SVDB-M",
    "SVDB-U",
)  # fmt: skip
MOMENT_SEEN = ("UCR", "UEA", "Monash", "GIFT-Eval", *TSB_UAD)


@dataclass(frozen=True)
class Model:
    """Hold the facts of one model."""

    name: str
    family: str
    wrapper: str
    hf_id: str
    revision: str
    embed_dim: int
    context_length: int | None
    venv: str
    layer: str
    seen: tuple[str, ...]
    disclosed: bool
    note: str


CHRONOS_T5 = (
    "Chronos paper (arXiv 2403.07815, App. B): public datasets incl. Monash and GIFT-Eval "
    "test series, plus KernelSynth and TSMixup synthetic data."
)
BOLT = (
    "Chronos-Bolt card: same corpus as Chronos-T5 plus more data; itemized list not "
    "published, so other overlaps are unknown."
)
CHRONOS_2 = (
    "Chronos-2 paper (arXiv 2510.15821, Sec. 4): Chronos datasets + GIFT-Eval Pretrain "
    "(not the GIFT-Eval test part) + synthetic data."
)
TIMESFM_1 = (
    "TimesFM paper (arXiv 2310.10688, Sec. 5): Google Trends, Wikipedia views, synthetic, "
    "M4, electricity, traffic, weather; GIFT-Eval test series and Monash overlap."
)
NOT_AUDITED = (
    "Not yet audited (open item): the training data of this release is not checked against "
    "MTSEB, so its evaluations are marked unknown."
)
MOIRAI_1 = "Moirai paper (arXiv 2402.02592): LOTSA, which holds Monash and GIFT-Eval test series."
TOTO_2 = "Toto 2.0 card: synthetic data and Datadog internal observability data only."
TIMESTRAL = (
    "Timestral paper (arXiv 2610.37585, Sec. 4.1): synthetic pretraining; post-training "
    "real data not named."
)
T0 = (
    "t0 card and TeX source: corpus not disclosed (t0-beta/gamma use the GIFT-Eval "
    "train part, not the test part)."
)
GRANITE_GIFT = (
    "Granite TSFM papers: Monash and LibCity data, GIFT-Eval test series overlap "
    "(TSPulse states no overlap with UCR, UEA or TSB-AD)."
)

# fmt: off
MODELS = [
    Model("chronos-t5-tiny", "Chronos", "chronos-t5", "amazon/chronos-t5-tiny", "29d808298f1a62493e7b9a5e08529d0d930fa189", 256, 512, "tsfm-embed", "T5 encoder output, one token per step, EOS dropped", ("Monash", "GIFT-Eval"), True, CHRONOS_T5),
    Model("chronos-t5-mini", "Chronos", "chronos-t5", "amazon/chronos-t5-mini", "bd6a4fde8403b8469acd0abd52852b29dbe61c7b", 384, 512, "tsfm-embed", "T5 encoder output, one token per step, EOS dropped", ("Monash", "GIFT-Eval"), True, CHRONOS_T5),
    Model("chronos-t5-small", "Chronos", "chronos-t5", "amazon/chronos-t5-small", "a971ba21945c4f1796b17a91fe69214b5f4ad472", 512, 512, "tsfm-embed", "T5 encoder output, one token per step, EOS dropped", ("Monash", "GIFT-Eval"), True, CHRONOS_T5),
    Model("chronos-t5-base", "Chronos", "chronos-t5", "amazon/chronos-t5-base", "ad294eaacead15db499b740ea4122266dd2a81a2", 768, 512, "tsfm-embed", "T5 encoder output, one token per step, EOS dropped", ("Monash", "GIFT-Eval"), True, CHRONOS_T5),
    Model("chronos-t5-large", "Chronos", "chronos-t5", "amazon/chronos-t5-large", "0e46c9c7e2e9f74b53db0617fdfcfe42a413e54a", 1024, 512, "tsfm-embed", "T5 encoder output, one token per step, EOS dropped", ("Monash", "GIFT-Eval"), True, CHRONOS_T5),
    Model("chronos-bolt-tiny", "Chronos", "chronos-bolt", "amazon/chronos-bolt-tiny", "a0e552de83495b5c28c14c71c374f3e33280b340", 256, 2048, "tsfm-embed", "T5 encoder output, [REG] dropped", ("Monash", "GIFT-Eval"), False, BOLT),
    Model("chronos-bolt-mini", "Chronos", "chronos-bolt", "amazon/chronos-bolt-mini", "251268337516a88e253628c43e1d26ec577b376b", 384, 2048, "tsfm-embed", "T5 encoder output, [REG] dropped", ("Monash", "GIFT-Eval"), False, BOLT),
    Model("chronos-bolt-small", "Chronos", "chronos-bolt", "amazon/chronos-bolt-small", "772f3d25d38aec6d914c8949dab4462e2d46f5d8", 512, 2048, "tsfm-embed", "T5 encoder output, [REG] dropped", ("Monash", "GIFT-Eval"), False, BOLT),
    Model("chronos-bolt-base", "Chronos", "chronos-bolt", "amazon/chronos-bolt-base", "5d9f166d69f47aef3401367a7b842e78fe97b121", 768, 2048, "tsfm-embed", "T5 encoder output, [REG] dropped", ("Monash", "GIFT-Eval"), False, BOLT),
    Model("chronos-2", "Chronos", "chronos-2", "amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c", 768, 8192, "tsfm-embed", "encoder output, [REG] and output-patch tokens dropped", ("Monash",), True, CHRONOS_2),
    Model("chronos-2-small", "Chronos", "chronos-2", "autogluon/chronos-2-small", "ddec01313e50b6bc58ebaa92ede81bc24a3d9f9a", 512, 8192, "tsfm-embed", "encoder output, [REG] and output-patch tokens dropped", ("Monash",), True, CHRONOS_2),
    Model("chronos-2-synth", "Chronos", "chronos-2", "autogluon/chronos-2-synth", "3607918a9fd027d5c465d8213e46b98e2c041cea", 768, 8192, "tsfm-embed", "encoder output, [REG] and output-patch tokens dropped", (), True, "Chronos-2 paper (arXiv 2510.15821, Sec. 5): synthetic data only."),
    Model("chronos-3", "Chronos", "chronos-3", "amazon/chronos-3", "82143e8cca0640097599f53020829e66423e1f20", 1024, 32768, "tsfm-embed", "encoder output, [REG] and forecast-patch token dropped", ("Monash",), True, "Chronos-3 card: GIFT-Eval Pretrain, Chronos datasets, quito corpus, synthetic; GIFT-Eval test parts not used."),
    Model("timesfm-1.0", "TimesFM", "timesfm-1.0", "google/timesfm-1.0-200m-pytorch", "0581e2c56cb06feb51cfd98fc2b4005b74f7187b", 1280, 512, "tsfm-embed-timesfm1", "stacked transformer output (input of horizon_ff_layer)", ("Monash", "GIFT-Eval"), True, TIMESFM_1),
    Model("timesfm-2.0", "TimesFM", "timesfm-2.0", "google/timesfm-2.0-500m-pytorch", "dc2443792ce5516872b89b37cf1bc058c3bf0c10", 1280, 2048, "tsfm-embed-timesfm1", "stacked transformer output (input of horizon_ff_layer)", ("Monash", "GIFT-Eval"), True, TIMESFM_1),
    Model("timesfm-2.5", "TimesFM", "timesfm-2.5", "google/timesfm-2.5-200m-pytorch", "1d952420fba87f3c6dee4f240de0f1a0fbc790e3", 1280, 16384, "tsfm-embed", "output of the last transformer layer, before output_projection", (), False, NOT_AUDITED),
    Model("timesfm-3.0", "TimesFM", "timesfm-3.0", "google/timesfm-3.0-pytorch", "297aa8f81ab7e152fa70c00de64e2da596d50572", 1280, None, "tsfm-embed", "transformer_stack output, before output_head", (), False, NOT_AUDITED),
    Model("fincast", "FinCast", "fincast", "Vincent05R/FinCast", "2d7d90b159db8961d27c2cf165d51195902ef92b", 1280, 512, "tsfm-embed-fincast", "MoE transformer output (input of horizon_ff_layer)", (), False, "FinCast paper: financial data, sources not itemized."),
    Model("tirex", "TiRex", "tirex", "NX-AI/TiRex", "43ebaaff068c1390785c387b3e5178df3f4c92ca", 512, 2048, "tsfm-embed", "after out_norm, before output_patch_embedding", ("Monash", "GIFT-Eval"), True, "TiRex paper (arXiv 2505.23719): Chronos training data incl. GIFT-Eval test series, plus synthetic."),
    Model("tirex-2", "TiRex", "tirex-2", "NX-AI/TiRex-2", "352636173653592b6dceb3fbeee9224ca97952a9", 512, 2048, "tsfm-embed", "after stack_out_norm, input of output_patch_embedding", (), False, "TiRex-2 card: decontaminated checkpoints exist, but the main checkpoint's corpus is not stated."),
    Model("toto", "Toto", "toto", "Datadog/Toto-Open-Base-1.0", "0411ceb27bdf7fc3e4892e99edc8ad08192dc3c5", 768, None, "tsfm-embed-toto", "transformer output, before unembed", ("Monash",), True, "Toto paper (arXiv 2505.14766, Sec. 3.2): Datadog data, GIFT-Eval Pretrain + Chronos datasets (minus GIFT-Eval overlaps), synthetic."),
    Model("toto-2.0-22m", "Toto", "toto-2", "Datadog/Toto-2.0-22m", "685e4ae3e2be8d8998025e53dd98e7fdcb296a89", 512, None, "tsfm-embed", "transformer output, input of output_head", (), True, TOTO_2),
    Model("toto-2.0-313m", "Toto", "toto-2", "Datadog/Toto-2.0-313m", "a7bab288f5e95f8606f8306f86659357e1c001ef", 1024, None, "tsfm-embed", "transformer output, input of output_head", (), True, TOTO_2),
    Model("toto-2.0-1b", "Toto", "toto-2", "Datadog/Toto-2.0-1B", "1604e1a5242884fb9848f88c4ced14f4dc62d9d3", 1536, None, "tsfm-embed", "transformer output, input of output_head", (), True, TOTO_2),
    Model("t0-alpha", "t0", "t0", "theforecastingcompany/t0-alpha", "741927847fe02367624749bb9290b2f09f128e7d", 512, None, "tsfm-embed", "transformer output over the context", (), False, T0),
    Model("t0-beta", "t0", "t0", "theforecastingcompany/t0-beta", "941e522547ec63f0f2aad57089fa0f5b8498bdf8", 1024, None, "tsfm-embed", "transformer output over the context", (), False, T0),
    Model("t0-gamma", "t0", "t0", "theforecastingcompany/t0-gamma", "fef67abad3eed4f227c7b536a6e8ee4e9ab1080d", 1024, None, "tsfm-embed", "transformer output, before decoder/head", (), False, T0),
    Model("timestral-5m", "Timestral", "timestral", "mistralai/Timestral-5M", "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f", 192, 32768, "tsfm-embed", "transformer output (encoder tokens), before QuantileHead", (), False, TIMESTRAL),
    Model("timestral-28m", "Timestral", "timestral", "mistralai/Timestral-28M", "49b26409ac87b5935539a5d8ffe7f397b720db47", 384, 32768, "tsfm-embed", "transformer output (encoder tokens), before QuantileHead", (), False, TIMESTRAL),
    Model("timestral-123m", "Timestral", "timestral", "mistralai/Timestral-123M", "5a147287addda85f6acd8da3fb8858fe9af7e8f7", 640, 32768, "tsfm-embed", "transformer output (encoder tokens), before QuantileHead", (), False, TIMESTRAL),
    Model("timestral-209m", "Timestral", "timestral", "mistralai/Timestral-209M", "9874d252ab0aae16f7f7c999f98f98d6ad7d8365", 768, 32768, "tsfm-embed", "transformer output (encoder tokens), before QuantileHead", (), False, TIMESTRAL),
    Model("moirai-1.1-small", "Moirai", "moirai-1", "Salesforce/moirai-1.1-R-small", "0c24ab99db2c1a70ea2a0fc03bf113329772ac64", 384, None, "tsfm-embed-moirai", "encoder output, context tokens (patch 16)", ("Monash", "GIFT-Eval"), True, MOIRAI_1),
    Model("moirai-1.1-base", "Moirai", "moirai-1", "Salesforce/moirai-1.1-R-base", "a0358780de4cdd7ac7963b12ae9985d225d55026", 768, None, "tsfm-embed-moirai", "encoder output, context tokens (patch 16)", ("Monash", "GIFT-Eval"), True, MOIRAI_1),
    Model("moirai-1.1-large", "Moirai", "moirai-1", "Salesforce/moirai-1.1-R-large", "d144331c5a18e986a9828e7378994b39e209d466", 1024, None, "tsfm-embed-moirai", "encoder output, context tokens (patch 16)", ("Monash", "GIFT-Eval"), True, MOIRAI_1),
    Model("moirai-moe-1.0-small", "Moirai", "moirai-moe", "Salesforce/moirai-moe-1.0-R-small", "deabb2c17d2b5c5a1c13d522473beb29ff354c3f", 384, None, "tsfm-embed-moirai", "encoder output, context tokens (patch 16)", ("Monash", "GIFT-Eval"), True, MOIRAI_1),
    Model("moirai-moe-1.0-base", "Moirai", "moirai-moe", "Salesforce/moirai-moe-1.0-R-base", "af123c57cfb02858c599d4e7701dd619a0fc53c0", 768, None, "tsfm-embed-moirai", "encoder output, context tokens (patch 16)", ("Monash", "GIFT-Eval"), True, MOIRAI_1),
    Model("moirai-2.0-small", "Moirai", "moirai-2", "Salesforce/moirai-2.0-R-small", "30f43ff08c8494f4943ae1521e9d4e94a0fbb389", 384, None, "tsfm-embed-moirai", "encoder output, before out_proj", ("Monash",), True, "Moirai 2.0 paper: GIFT-Eval Pretrain (not the test part), Chronos data, synthetic."),
    Model("moment-small", "MOMENT", "moment", "AutonLab/MOMENT-1-small", "411e288267f82cce86296dbe4d6c8bc533cc162f", 512, 512, "tsfm-embed", "T5 encoder last_hidden_state (embedding task)", MOMENT_SEEN, True, "MOMENT paper (arXiv 2402.03885, Sec. 3.1): Time Series Pile = train parts of UCR/UEA, Monash, Informer, TSB-UAD."),
    Model("moment-base", "MOMENT", "moment", "AutonLab/MOMENT-1-base", "5e44b0ea26376a176360f87831124e018f876d96", 768, 512, "tsfm-embed", "T5 encoder last_hidden_state (embedding task)", MOMENT_SEEN, True, "MOMENT paper (arXiv 2402.03885, Sec. 3.1): Time Series Pile = train parts of UCR/UEA, Monash, Informer, TSB-UAD."),
    Model("moment-large", "MOMENT", "moment", "AutonLab/MOMENT-1-large", "ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc", 1024, 512, "tsfm-embed", "T5 encoder last_hidden_state (embedding task)", MOMENT_SEEN, True, "MOMENT paper (arXiv 2402.03885, Sec. 3.1): Time Series Pile = train parts of UCR/UEA, Monash, Informer, TSB-UAD."),
    Model("mantis-8m", "Mantis", "mantis", "paris-noah/Mantis-8M", "bc7d5ab40c02133386a28e2c127f35c17c86901d", 256, 512, "tsfm-embed", "last transformer layer, mean of the patch tokens", ("UCR", "UEA"), True, "Mantis paper (arXiv 2502.15637 v1): UCR and UEA train sets except EigenWorms and InsectWingbeat; whole archives marked seen."),
    Model("mantisv2", "Mantis", "mantis-v2", "paris-noah/MantisV2", "8f6ca35cb54ab14b120618943c6fca5ddf5a76a6", 256, 512, "tsfm-embed", "last transformer layer, mean of the patch tokens", (), True, "MantisV2 paper (arXiv 2602.17868, Sec. 3.1): synthetic data only (CauKer)."),
    Model("ttm-r2", "Granite", "ttm", "ibm-granite/granite-timeseries-ttm-r2", "d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f", 192, 512, "tsfm-embed-granite", "backbone_hidden_state (patch tokens, before decoder)", ("Monash", "GIFT-Eval"), True, GRANITE_GIFT),
    Model("tspulse-r1", "Granite", "tspulse", "ibm-granite/granite-timeseries-tspulse-r1", "2e64fcdc2a06d3565dfadaf0065c0ab5055f80f2", 3312, 512, "tsfm-embed-granite", "backbone_hidden_state (dual-space embedding)", ("Monash", "GIFT-Eval"), True, GRANITE_GIFT),
    Model("flowstate-r1", "Granite", "flowstate", "ibm-granite/granite-timeseries-flowstate-r1", "05effc6cb39ee16dce9dd0064ed1a76e4b8ff464", 512, 2048, "tsfm-embed-granite", "backbone_hidden_state (final S5 state)", (), False, NOT_AUDITED),
    Model("patchtst-fm-r1", "Granite", "patchtst-fm", "ibm-granite/granite-timeseries-patchtst-fm-r1", "151f9c6d576281b95c2ff784d0863bd3f12c80f1", 1024, 8192, "tsfm-embed-granite", "block-stack output, input of out_layer", ("Monash",), False, "PatchTST-FM card: a subset of GIFT-Eval Pretrain, not itemized."),
    Model("patchtst-fm-r2", "Granite", "patchtst-fm", "ibm-granite/granite-timeseries-patchtst-fm-r2", "b125275f9204d37cbb81fe47b9cf5e08a521e829", 1024, 8192, "tsfm-embed-granite", "block-stack output, input of out_layer", ("Monash",), False, "PatchTST-FM card: a subset of GIFT-Eval Pretrain, not itemized."),
    Model("exaone-finance-1.0", "EXAONE", "exaone-finance", "LG-AI-Research/EXAONE-Forecast-for-Finance-1.0", "2ff63dc948c52046767dc67658ceef1dabbfb5a2", 1024, 512, "tsfm-embed", "encoder output, context tokens", (), True, "EXAONE Forecast for Finance card: synthetic data only."),
    Model("timeh2o-v1", "TimeH2O", "timeh2o", "h2oai/timeh2o-v1", "1310be782553943a4c520d2810a98ce8f56b2709", 768, 16384, "tsfm-embed", "final_norm output (input of the quantile head), context tokens", (), False, "TimeH2O card and PyPI h2ofm: training data not disclosed."),
    Model("timeh2o-v1-tiny", "TimeH2O", "timeh2o", "h2oai/timeh2o-v1-tiny", "33e4aa27a3d8c971419c2c4a0cdab9c0a10a687e", 384, 16384, "tsfm-embed", "final_norm output (input of the quantile head), context tokens", (), False, "TimeH2O card and PyPI h2ofm: training data not disclosed."),
]
# fmt: on

BASELINES = [
    ("raw", 512, "z-normalized values, resampled to 512 points per channel"),
    ("catch22", 22, "the 22 catch22 features of each channel"),
    ("minirocket", 9996, "MiniRocket features of each channel, fitted on seeded random walks"),
]


def quote(text: str) -> str:
    """Return a TOML basic string."""
    return json.dumps(text, ensure_ascii=False)


def strings(items: tuple[str, ...]) -> str:
    """Return a TOML array of strings."""
    return "[" + ", ".join(quote(item) for item in items) + "]"


def model_lines(model: Model) -> list[str]:
    """Return the TOML lines of one foundation model."""
    context = model.context_length or UNKNOWN_CONTEXT
    lines = [
        f"name = {quote(model.name)}",
        f"family = {quote(model.family)}",
        f"wrapper = {quote(model.wrapper)}",
        f"hf_id = {quote(model.hf_id)}",
        f"revision = {quote(model.revision)}",
        'release_date = "unknown"',
        f"embed_dim = {model.embed_dim}",
    ]
    if model.context_length is None:
        lines.append("# context not in config.json: conservative value, longer input resampled")
    lines += [
        f"context_length = {context}",
        "is_univariate = true",
        f"layer = {quote(model.layer)}",
        'pooling = "mean"',
        'long_input = "resample"',
        f"venv = {quote(model.venv)}",
        'license = "unknown"',
        "open_weights = true",
        f"reference = {quote('https://huggingface.co/' + model.hf_id)}",
        f"training_datasets = {strings(model.seen)}",
        f"is_training_disclosed = {'true' if model.disclosed else 'false'}",
        f"training_note = {quote(model.note)}",
    ]
    return lines


def baseline_lines(name: str, size: int, layer: str) -> list[str]:
    """Return the TOML lines of one baseline."""
    return [
        f"name = {quote(name)}",
        'family = "Baseline"',
        f"wrapper = {quote(name)}",
        'hf_id = ""',
        'revision = "mtseb"',
        'release_date = "2026-12-06"',
        f"embed_dim = {size}",
        "context_length = 512",
        "is_univariate = true",
        f"layer = {quote(layer)}",
        'pooling = "none"',
        'long_input = "resample"',
        'venv = "mtseb"',
        'license = "MIT"',
        "open_weights = true",
        'reference = "docs/models.md"',
        "training_datasets = []",
        "is_training_disclosed = true",
        'training_note = "No training: the features do not depend on any data."',
    ]


def main() -> None:
    """Write one TOML per model and baseline."""
    OUT.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        (OUT / f"{model.name}.toml").write_text("\n".join(model_lines(model)) + "\n")
    for name, size, layer in BASELINES:
        (OUT / f"{name}.toml").write_text("\n".join(baseline_lines(name, size, layer)) + "\n")


if __name__ == "__main__":
    main()
