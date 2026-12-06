"""Write meta/datasets/<name>.toml for every reviewed tsml dataset (UCR, UEA, Bake-off, TSER).

Inputs, all in docs/data/:
- zenodo-tsml.json: Zenodo record of each dataset (record id, licence, files, md5), fetched
  2026-12-06 from the Zenodo API.
- aeon-problem-types.csv: the archive's problem type per dataset
  (timeseriesclassification.com/aeon-toolkit/metadata.csv, 2026-12-06).
- classification.csv, regression.csv: sizes and the quality review.
- ranking.csv, popularity.tsv, selection-v1-top50.csv: references, downloads and the v1 pick.

Domain and signal are set by hand below (DOMAIN_SIGNAL); every reviewed dataset must have one.
Run from the repository root: python docs/data/scripts/tsml_meta.py
"""

import csv
import json
import re
from pathlib import Path

DATA = Path("docs/data")
OUT = Path("meta/datasets")

# Domain, signal. Names are the base names (no _eq, _nmv or Uni suffix).
DOMAIN_SIGNAL: dict[str, tuple[str, str]] = {}


def _set(domain: str, signal: str, names: str) -> None:
    for name in names.split():
        DOMAIN_SIGNAL[name] = (domain, signal)


_set("Human activity", "Audio", "Phoneme PhonemeSpectra")
_set("Environment", "Audio", "DuckDuckGeese InsectWingbeatSound")
_set("Health", "Audio", "Heartbeat PhoneHeartbeatSound")
_set(
    "Energy",
    "Electrical power",
    "ACSF1 Computers ElectricDevices HouseTwenty LargeKitchenAppliances PowerCons "
    "RefrigerationDevices ScreenType SmallKitchenAppliances PLAID FreezerRegularTrain "
    "FreezerSmallTrain ItalyPowerDemand ElectricDeviceDetection",
)
_set(
    "Health",
    "ECG",
    "CinCECGTorso ECG200 ECG5000 ECGFiveDays NonInvasiveFetalECGThorax1 "
    "NonInvasiveFetalECGThorax2 TwoLeadECG AtrialFibrillation StandWalkJump",
)
_set(
    "Health",
    "EEG",
    "FaceDetection FingerMovements HandMovementDirection MotorImagery SelfRegulationSCP1 "
    "SelfRegulationSCP2",
)
_set(
    "Health",
    "Physical sensor",
    "EOGHorizontalSignal EOGVerticalSignal PigAirwayPressure PigArtPressure PigCVP "
    "SemgHandGenderCh2 SemgHandMovementCh2 SemgHandSubjectCh2",
)
_set("Environment", "Physical sensor", "InsectEPGRegularTrain InsectEPGSmallTrain")
_set("Finance", "Price/Volume", "SharePriceIncrease")
_set(
    "Human activity",
    "Motion/IMU",
    "CricketX CricketY CricketZ GunPoint GunPointAgeSpan GunPointMaleVersusFemale "
    "GunPointOldVersusYoung UWaveGestureLibraryAll UWaveGestureLibraryX UWaveGestureLibraryY "
    "UWaveGestureLibraryZ AllGestureWiimoteX AllGestureWiimoteY AllGestureWiimoteZ "
    "GestureMidAirD1 GestureMidAirD2 GestureMidAirD3 GesturePebbleZ1 GesturePebbleZ2 "
    "PickupGestureWiimoteZ ShakeGestureWiimoteZ BasicMotions Cricket Epilepsy ERing "
    "Handwriting Libras NATOPS RacketSports UWaveGestureLibrary Haptics InlineSkate "
    "ToeSegmentation1 ToeSegmentation2 ArticularyWordRecognition PenDigits Tools",
)
_set(
    "Image-derived",
    "Shape outline",
    "Adiac ArrowHead BeetleFly BirdChicken DiatomSizeReduction DistalPhalanxOutlineAgeGroup "
    "DistalPhalanxOutlineCorrect DistalPhalanxTW FaceAll FaceFour FacesUCR FiftyWords Fish "
    "HandOutlines Herring MedicalImages MiddlePhalanxOutlineAgeGroup "
    "MiddlePhalanxOutlineCorrect MiddlePhalanxTW MixedShapesSmallTrain "
    "MixedShapesRegularTrain OSULeaf PhalangesOutlinesCorrect ProximalPhalanxOutlineAgeGroup "
    "ProximalPhalanxOutlineCorrect ProximalPhalanxTW ShapesAll SwedishLeaf Symbols "
    "WordSynonyms Yoga Colposcopy Car Plane",
)
_set("Image-derived", "Motion/IMU", "Worms WormsTwoClass EigenWorms")
_set("Environment", "Physical sensor", "Crop Earthquakes Lightning2 Lightning7")
_set("Transport", "Motion/IMU", "AsphaltObstacles AsphaltPavementType AsphaltRegularity")
_set("Astronomy", "Physical sensor", "LSST StarLightCurves KeplerLightCurves")
_set(
    "Transport",
    "Count/Traffic",
    "PEMS-SF DodgerLoopDay DodgerLoopGame DodgerLoopWeekend Chinatown MelbournePedestrian",
)
_set("Industry", "Physical sensor", "FordA FordB MoteStrain Wafer AconityMINIPrinterLarge")
_set("Industry", "Physical sensor", "AconityMINIPrinterSmall")
_set("Industry", "Motion/IMU", "SonyAIBORobotSurface1 SonyAIBORobotSurface2")
_set(
    "Synthetic",
    "Simulated",
    "BME CBF ChlorineConcentration Mallat ShapeletSim SmoothSubspace SyntheticControl "
    "TwoPatterns UMD Trace",
)
_set(
    "Food/Chemistry",
    "Spectrum",
    "Beef Coffee EthanolLevel Ham Meat OliveOil Strawberry Wine EthanolConcentration",
)
_set("Environment", "Spectrum", "Rock")
_set("Health", "Count/Traffic", "Covid3Month Covid19Andalusia")
_set("Environment", "Simulated", "FloodModeling1 FloodModeling2 FloodModeling3")
# Regression (TSER).
_set(
    "Energy",
    "Electrical power",
    "AppliancesEnergy HouseholdPowerConsumption1 HouseholdPowerConsumption2 "
    "ElectricityPredictor TetuanEnergyConsumption",
)
_set(
    "Energy",
    "Physical sensor",
    "ChilledWaterPredictor HotwaterPredictor SteamPredictor WindTurbinePower "
    "OccupancyDetectionLight",
)
_set(
    "Environment",
    "Physical sensor",
    "AustraliaRainfall BeijingPM10Quality BeijingPM25Quality BenzeneConcentration "
    "LiveFuelMoistureContent SolarRadiationAndalusia AcousticContaminationMadrid "
    "BeijingIntAirportPM25Quality DailyTemperatureLatitude DhakaHourlyAirQuality "
    "MadridPM10Quality PrecipitationAndalusia SierraNevadaMountainsSnow "
    "LPGasMonitoringHomeActivity MethaneMonitoringHomeActivity",
)
_set(
    "Environment",
    "Spectrum",
    "AluminiumConcentration BoronConcentration CalciumConcentration CopperConcentration "
    "IronConcentration MagnesiumConcentration ManganeseConcentration PhosphorusConcentration "
    "PotassiumConcentration SodiumConcentration SulphurConcentration ZincConcentration",
)
_set("Health", "Physical sensor", "BIDMC32HR BIDMC32RR BIDMC32SpO2 IEEEPPG PPGDalia")
_set("Health", "Motion/IMU", "BarCrawl6min")
_set("Health", "Simulated", "VentilatorPressure")
_set("Web/IT", "Count/Traffic", "NewsHeadlineSentiment NewsTitleSentiment")
_set("Transport", "Count/Traffic", "MetroInterstateTrafficVolume ParkingBirmingham")
_set("Industry", "Physical sensor", "ElectricMotorTemperature WaveDataTension")
_set("Food/Chemistry", "Physical sensor", "GasSensorArrayAcetone GasSensorArrayEthanol")
_set(
    "Finance",
    "Price/Volume",
    "DailyOilGasPrices BinanceCoinSentiment BitcoinSentiment CardanoSentiment "
    "EthereumSentiment NaturalGasPricesSentiment",
)

ARCHIVES = {
    "UCR": (
        "UCR",
        "Dau et al. 2019, The UCR time series archive, doi:10.1109/JAS.2019.1911747",
    ),
    "UEA": (
        "UEA",
        "Bagnall et al. 2018, The UEA multivariate time series classification archive, "
        "arXiv:1811.00075",
    ),
    "Redux": (
        "Bakeoff2024",
        "Middlehurst et al. 2024, Bake off redux, doi:10.1007/s10618-024-01022-1",
    ),
    "TSER": (
        "TSER",
        "Tan et al. 2021, Time series extrinsic regression, doi:10.1007/s10618-021-00745-9",
    ),
}
TYPE_NAMES = {"classification": "Classification", "clustering": "Clustering"}


def base_name(name: str) -> str:
    """Strip the archive suffixes that mark a fixed-up copy of a dataset."""
    return re.sub(r"Uni$", "", re.sub(r"(_eq|_nmv|_disc)$", "", name))


def quote(text: str) -> str:
    """Return a TOML basic string."""
    return json.dumps(text, ensure_ascii=False)


def rows(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    """Read a CSV or TSV file into a list of row dicts."""
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def main() -> None:
    """Write one TOML per reviewed dataset."""
    records = {r["name"]: r for r in json.loads((DATA / "zenodo-tsml.json").read_text())}
    problem = {r["Dataset"]: r["Type"] for r in rows(DATA / "aeon-problem-types.csv")}
    sizes = {r["dataset"]: r for r in rows(DATA / "classification.csv")}
    sizes |= {r["dataset"]: r for r in rows(DATA / "regression.csv")}
    ranking = {(r["task"], r["dataset"]): r for r in rows(DATA / "ranking.csv")}
    downloads = {
        r["dataset"]: int(r["unique_downloads"])
        for r in rows(DATA / "popularity.tsv", "\t")
        if r["unique_downloads"]
    }
    picked: dict[str, list[tuple[str, int]]] = {}
    for row in rows(DATA / "selection-v1-top50.csv"):
        picked.setdefault(row["dataset"], []).append((row["type"], int(row["rank"])))
    regression_set = {r["dataset"] for r in rows(DATA / "regression.csv")}
    OUT.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, size in sorted(sizes.items()):
        task = "regression" if name in regression_set else "classification"
        rank = ranking[(task, name)]
        record = records[name]
        base = base_name(name)
        if base not in DOMAIN_SIGNAL:
            missing.append(name)
            continue
        domain, signal = DOMAIN_SIGNAL[base]
        source = "TSER" if task == "regression" else size["source"]
        archive, reference = ARCHIVES[source]
        chosen = picked.get(name, [])
        if task == "regression":
            types = ["Regression"]
        else:
            types = [TYPE_NAMES[t] for t, _ in chosen] or ["Classification"]
        if chosen:
            decision = "in"
            reason = "; ".join(f"v1 {t} rank {r} by references" for t, r in chosen)
        elif rank["quality"] == "out":
            decision, reason = "out", rank["quality_reason"]
        else:
            decision = "out"
            reason = "passes the checks but is outside the v1 top 50 by references"
        wanted = {f"{name}_TRAIN.ts", f"{name}_TEST.ts"}
        files = sorted(
            (f for f in record["files"] if f["key"] in wanted), key=lambda f: f["key"], reverse=True
        )
        assert len(files) == 2, name
        kind = problem.get(base, "unknown")
        what = "regression" if task == "regression" else "classification"
        description = (
            f"{name}: {what} dataset of the {archive} archive"
            + (f" (archive problem type {kind})" if task != "regression" else "")
            + f", {size['train']} train and {size['test']} test series."
        )
        lines = [
            f"name = {quote(name)}",
            f"description = {quote(description)}",
            'source = "tsml"',
            f"archive = {quote(archive)}",
            f"types = [{', '.join(quote(t) for t in types)}]",
            f"domain = {quote(domain)}",
            f"signal = {quote(signal)}",
            f"channels = {quote('univariate' if int(size['channels']) == 1 else 'multivariate')}",
            f"length = {int(size['length'])}",
            f"revision = {quote(f'zenodo:{record["id"]}')}",
            f"license = {quote(record['license'])}",
            'license_use = "open"',
            f"license_source = {quote(f'https://zenodo.org/records/{record["id"]}')}",
            f"reference = {quote(reference)}",
            f"mentions = {int(rank['mentions'])}",
        ]
        if name in downloads:
            lines.append(f"downloads = {downloads[name]}")
        lines += [f"decision = {quote(decision)}", f"reason = {quote(reason)}", ""]
        for entry in files:
            lines += [
                "[[files]]",
                f"name = {quote(entry['key'])}",
                f"url = {quote(entry['url'])}",
                f"checksum = {quote(entry['checksum'])}",
                "",
            ]
        (OUT / f"{name}.toml").write_text("\n".join(lines).rstrip("\n") + "\n")
    if missing:
        raise SystemExit(f"no domain/signal for: {missing}")


if __name__ == "__main__":
    main()
