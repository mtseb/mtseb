"""Apply the v1 hygiene rules to the regression review table (review step, 2026-12-06)."""

import csv
import json
from pathlib import Path

r = json.loads(Path("/tmp/mtseb/reg.json").read_text())
fam = {
    "Flood": ["FloodModeling1", "FloodModeling2", "FloodModeling3"],
    "BIDMC": ["BIDMC32HR", "BIDMC32RR", "BIDMC32SpO2"],
    "HouseholdPower": ["HouseholdPowerConsumption1_nmv", "HouseholdPowerConsumption2_nmv"],
    "BeijingPM": ["BeijingPM10Quality_nmv", "BeijingPM25Quality_nmv"],
    "Soil2542": ["AluminiumConcentration", "BoronConcentration", "CopperConcentration"],
    "Soil2307": ["CalciumConcentration", "SulphurConcentration", "ZincConcentration"],
    "Soil1716": ["IronConcentration", "ManganeseConcentration", "SodiumConcentration"],
    "Soil3578": ["MagnesiumConcentration", "PhosphorusConcentration", "PotassiumConcentration"],
    "GasSensorArray": ["GasSensorArrayAcetone", "GasSensorArrayEthanol"],
    "HomeGas": ["LPGasMonitoringHomeActivity", "MethaneMonitoringHomeActivity"],
    "News": ["NewsHeadlineSentiment", "NewsTitleSentiment"],
}
fin = {
    "BinanceCoinSentiment",
    "BitcoinSentiment",
    "CardanoSentiment",
    "EthereumSentiment",
    "NaturalGasPricesSentiment",
    "DailyOilGasPrices",
}
f_of = {n: f for f, ns in fam.items() for n in ns}
for x in r:
    w = []
    if x["name"] in fin:
        w.append("financial data with a random (not chronological) split")
    if x["test"] < 100:
        w.append(f"test too small ({x['test']} < 100)")
    if x["cv"] > 0.5:
        w.append(f"unstable (best-model RMSE sd/mean {x['cv']:.2f} > 0.5 over 30 resamples)")
    x["why"] = w
    x["family"] = f_of.get(x["name"], "")
for f in fam:
    a = sorted(
        [x for x in r if x["family"] == f and not x["why"]], key=lambda x: (-x["test"], x["name"])
    )
    for x in a[1:]:
        x["why"].append(f"same input series as {a[0]['name']} (one per family)")
keep = [x["name"] for x in r if not x["why"]]
print(len(keep), keep)
for x in r:
    if x["why"]:
        print(" OUT", x["name"], "|", "; ".join(x["why"]))
with open("/tmp/mtseb/regression.csv", "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(
        [
            "dataset",
            "in_monash19",
            "test",
            "train",
            "channels",
            "length",
            "best_model",
            "best_rmse",
            "ridge_rmse",
            "best_rmse_cv",
            "family",
            "decision",
            "reason",
        ]
    )
    for x in r:
        wr.writerow(
            [
                x["name"],
                x["m19"],
                x["test"],
                x["train"],
                x["ch"],
                x["len"],
                x["best"],
                x["best_rmse"],
                x["ridge"],
                x["cv"],
                x["family"],
                "in" if not x["why"] else "out",
                "; ".join(x["why"]),
            ]
        )
