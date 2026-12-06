"""Apply the v1 hygiene rules to the classification review table (review step, 2026-12-06)."""

import csv
import json
from collections import Counter
from pathlib import Path

r = json.loads(Path("/tmp/mtseb/cls.json").read_text())
fam = {
    "Cricket": ["CricketX", "CricketY", "CricketZ", "Cricket"],
    "UWave": [
        "UWaveGestureLibraryAll",
        "UWaveGestureLibraryX",
        "UWaveGestureLibraryY",
        "UWaveGestureLibraryZ",
        "UWaveGestureLibrary",
    ],
    "Phalanges": [
        "DistalPhalanxOutlineAgeGroup",
        "DistalPhalanxOutlineCorrect",
        "DistalPhalanxTW",
        "MiddlePhalanxOutlineAgeGroup",
        "MiddlePhalanxOutlineCorrect",
        "MiddlePhalanxTW",
        "ProximalPhalanxOutlineAgeGroup",
        "ProximalPhalanxOutlineCorrect",
        "ProximalPhalanxTW",
        "PhalangesOutlinesCorrect",
    ],
    "GunPoint2018": ["GunPointAgeSpan", "GunPointMaleVersusFemale", "GunPointOldVersusYoung"],
    "Freezer": ["FreezerRegularTrain", "FreezerSmallTrain"],
    "InsectEPG": ["InsectEPGRegularTrain", "InsectEPGSmallTrain"],
    "MixedShapes": ["MixedShapesRegularTrain", "MixedShapesSmallTrain"],
    "SemgHand": ["SemgHandGenderCh2", "SemgHandMovementCh2", "SemgHandSubjectCh2"],
    "FetalECG": ["NonInvasiveFetalECGThorax1", "NonInvasiveFetalECGThorax2"],
    "Pig": ["PigAirwayPressure", "PigArtPressure", "PigCVP"],
    "EOG": ["EOGHorizontalSignal", "EOGVerticalSignal"],
    "Worms": ["Worms", "WormsTwoClass"],
    "DodgerLoop": ["DodgerLoopDay_nmv", "DodgerLoopGame_nmv", "DodgerLoopWeekend_nmv"],
    "AllGestureWiimote": [
        "AllGestureWiimoteX_eq",
        "AllGestureWiimoteY_eq",
        "AllGestureWiimoteZ_eq",
    ],
    "GestureMidAir": ["GestureMidAirD1_eq", "GestureMidAirD2_eq", "GestureMidAirD3_eq"],
    "GesturePebble": ["GesturePebbleZ1_eq", "GesturePebbleZ2_eq"],
    "Asphalt": ["AsphaltObstaclesUni_eq", "AsphaltPavementTypeUni_eq", "AsphaltRegularityUni_eq"],
    "Aconity": ["AconityMINIPrinterLarge_eq", "AconityMINIPrinterSmall_eq"],
    "Faces": ["FaceAll", "FacesUCR"],
    "Words": ["FiftyWords", "WordSynonyms"],
}
f_of = {n: f for f, ns in fam.items() for n in ns}
for x in r:
    why = []
    if x["name"].endswith("_disc") or "_disc_" in x["name"]:
        why.append("duplicate of a regression dataset (_disc)")
    if x["test"] < 100:
        why.append(f"test too small ({x['test']} < 100)")
    if x["hc2"] >= 0.99:
        why.append(f"saturated (HC2 {x['hc2']:.3f} >= 0.99)")
    if x["hc2sd"] > 0.05:
        why.append(f"unstable (HC2 sd {x['hc2sd']:.3f} > 0.05 over 30 resamples)")
    if x["best"] - 1 / x["cls"] < 0.10:
        why.append(f"near chance (best {x['best']:.3f}, chance {1 / x['cls']:.3f})")
    x["why"] = why
    x["family"] = f_of.get(x["name"], "")
# family rule among survivors
for f in fam:
    alive = [x for x in r if x["family"] == f and not x["why"]]
    alive.sort(key=lambda x: (-x["test"], x["name"]))
    for x in alive[1:]:
        x["why"].append(f"same recordings as {alive[0]['name']} (one per family)")
keep = [x for x in r if not x["why"]]
print("keep", len(keep), "of", len(r))
print(Counter(x["src"] for x in keep))
c = Counter()
for x in r:
    if x["why"]:
        c[x["why"][0].split(" (")[0]] += 1
print(c)
print([x["name"] for x in keep])
with open("/tmp/mtseb/classification.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(
        [
            "dataset",
            "source",
            "test",
            "train",
            "classes",
            "channels",
            "length",
            "hc2_acc",
            "hc2_sd",
            "dtw_acc",
            "family",
            "decision",
            "reason",
        ]
    )
    for x in r:
        w.writerow(
            [
                x["name"],
                x["src"],
                x["test"],
                x["train"],
                x["cls"],
                x["ch"],
                x["len"],
                x["hc2"],
                x["hc2sd"],
                x["dtw"],
                x["family"],
                "in" if not x["why"] else "out",
                "; ".join(x["why"]),
            ]
        )
