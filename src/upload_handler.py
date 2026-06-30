"""
SolarShield AI - PRADAN Upload Handler
==========================================
Lets a user manually upload a new day's SOLEXS ZIP (downloaded from the
ISRO PRADAN portal, same format as AL1_SLX_L1_<date>_v1.0.zip) directly in
the dashboard, and turns it into a processed feature parquet using the
existing data_pipeline.py / feature_engineering.py modules -- no changes to
those modules required.

Multi-day storage: each processed day is cached to
    data/processed/features_<date>_<detector>.parquet
so previously uploaded days remain available across dashboard sessions
without needing to re-upload.
"""

from __future__ import annotations
from pathlib import Path
import re
import tempfile
import zipfile

import pandas as pd

import data_pipeline as dp
import feature_engineering as fe
import hel1os_pipeline as hp

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Matches e.g. AL1_SOLEXS_20260618_SDD2_L1.lc.gz / .gti.gz
LC_PATTERN = re.compile(r"AL1_SOLEXS_(\d{8})_(SDD\d)_L1\.lc\.gz$")
GTI_PATTERN = re.compile(r"AL1_SOLEXS_(\d{8})_(SDD\d)_L1\.gti\.gz$")

# Matches the HEL1OS top-level product folder name, e.g.
# "HLS_20260618_120006_43182sec_lev1_V111" -- this is where the date lives,
# since the individual file names (lightcurve_czt1.fits etc.) don't carry it.
HEL1OS_FOLDER_PATTERN = re.compile(r"HLS_(\d{8})_\d{6}_\d+sec_lev\d+_V\d+")
HEL1OS_DETECTORS = ["cdte1", "cdte2", "czt1", "czt2"]


def _find_lc_gti_pairs(extract_root: Path) -> list[dict]:
    """
    Walk an extracted PRADAN zip and find every (lc.gz, gti.gz) pair available,
    grouped by date + detector. A zip may contain multiple detectors
    (e.g. SDD1 and SDD2) -- each usable pair is returned separately.
    """
    lc_files = {}
    gti_files = {}
    for path in extract_root.rglob("*.gz"):
        m_lc = LC_PATTERN.search(path.name)
        if m_lc:
            lc_files[(m_lc.group(1), m_lc.group(2))] = path
            continue
        m_gti = GTI_PATTERN.search(path.name)
        if m_gti:
            gti_files[(m_gti.group(1), m_gti.group(2))] = path

    pairs = []
    for key, lc_path in lc_files.items():
        gti_path = gti_files.get(key)
        if gti_path is not None:
            date_str, detector = key
            pairs.append({
                "date": date_str, "detector": detector,
                "lc_path": lc_path, "gti_path": gti_path,
            })
    return pairs


def _find_hel1os_product(extract_root: Path) -> dict | None:
    """
    Locate a HEL1OS product folder inside an extracted PRADAN HEL1OS zip and
    return paths to the light curve + GTI files for each detector found.
    Returns None if no recognizable HEL1OS folder is present.
    """
    for path in extract_root.rglob("*"):
        if path.is_dir():
            m = HEL1OS_FOLDER_PATTERN.search(path.name)
            if m:
                date_str = m.group(1)
                detectors = {}
                for det in HEL1OS_DETECTORS:
                    subdir = "cdte" if det.startswith("cdte") else "czt"
                    lc_path = path / subdir / f"lightcurve_{det}.fits"
                    gti_path = path / "aux" / f"gti{det}.fits"
                    if lc_path.exists() and gti_path.exists():
                        detectors[det] = {"lc_path": lc_path, "gti_path": gti_path}
                if detectors:
                    return {"date": date_str, "detectors": detectors, "root": path}
    return None


def list_available_hel1os_days() -> list[dict]:
    """Scan data/processed/ for cached HEL1OS-only feature tables (rarely needed
    directly, but useful for the dashboard to know what's been uploaded)."""
    available = []
    for path in sorted(PROCESSED_DIR.glob("hel1os_*.parquet")):
        m = re.match(r"hel1os_(\d{8})_(cdte\d|czt\d)\.parquet$", path.name)
        if m:
            available.append({"date": m.group(1), "detector": m.group(2), "path": path})
    return available


def process_uploaded_hel1os_zip(uploaded_file, fuse_with_date: str | None = None) -> dict:
    """
    Given a Streamlit UploadedFile (a PRADAN HEL1OS-format ZIP), extract it,
    read the default hard X-ray channel (CZT1, 18-160 keV total band), and:

      1. Cache the raw hard X-ray light curve to data/processed/hel1os_<date>_<det>.parquet
      2. If a SOLEXS day with a matching date is already processed
         (`fuse_with_date`, or auto-detected by matching date), merge the two
         and rebuild the SOLEXS feature table WITH fusion features active
         (soft_hard_ratio, soft_hard_xcorr_60s, hard_roll_mean_60s, etc.),
         overwriting that day's features_<date>_<detector>.parquet.

    Returns a dict describing what happened: which detector was read, whether
    fusion with an existing SOLEXS day succeeded, and summary stats.
    Raises ValueError if no usable HEL1OS product folder was found.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        zip_path = tmp_path / "upload.zip"
        with open(zip_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tmp_path / "extracted")
        except zipfile.BadZipFile:
            raise ValueError(
                "That doesn't look like a valid ZIP file. Make sure you're uploading "
                "the .zip exactly as downloaded from the PRADAN portal, without renaming "
                "or re-zipping it."
            )

        product = _find_hel1os_product(tmp_path / "extracted")
        if product is None:
            raise ValueError(
                "No usable HEL1OS product folder was found in this ZIP. Expected a "
                "folder like 'HLS_<date>_<time>_<duration>sec_lev1_V###' containing "
                "cdte/, czt/, and aux/ subfolders, matching the PRADAN HEL1OS Level-1 "
                "product format."
            )

        date_str = product["date"]
        default_det = "czt1" if "czt1" in product["detectors"] else next(iter(product["detectors"]))
        det_paths = product["detectors"][default_det]

        hard_ds = hp.load_hard_xray_day(
            det_paths["lc_path"], det_paths["gti_path"],
            detector=default_det, date=date_str,
        )

        # Cache the raw hard X-ray data on its own, regardless of whether a
        # matching SOLEXS day exists yet.
        hard_cache_path = PROCESSED_DIR / f"hel1os_{date_str}_{default_det}.parquet"
        hard_ds.df.to_parquet(hard_cache_path)

        result = {
            "date": date_str,
            "detector": default_det,
            "hard_summary": hard_ds.summary(),
            "hard_cache_path": hard_cache_path,
            "fused": False,
            "fused_with": None,
        }

        # Try to find a matching SOLEXS day already processed, to fuse with.
        target_date = fuse_with_date or date_str
        matching_soft_days = [
            d for d in list_available_days() if d["date"] == target_date
        ]
        if matching_soft_days:
            soft_day = matching_soft_days[0]
            soft_feats = pd.read_parquet(soft_day["path"])
            # soft_feats already has engineered soft-only features; merge the
            # raw soft signal (time, counts, in_gti) with hard_counts, then
            # rebuild the FULL feature table so fusion features activate.
            base_cols = ["time", "unix_time", "counts", "in_gti"]
            base_cols = [c for c in base_cols if c in soft_feats.columns]
            merged = hp.merge_soft_and_hard(soft_feats[base_cols], hard_ds.df)
            refreshed = fe.build_feature_table(merged)
            refreshed = fe.label_flares_from_threshold(refreshed)
            refreshed = fe.add_flare_class_labels(refreshed)
            refreshed.to_parquet(soft_day["path"])  # overwrite with fusion-enabled version

            result["fused"] = True
            result["fused_with"] = soft_day["date"]
            result["fused_path"] = soft_day["path"]
            result["fusion_rows_with_both"] = int(
                refreshed["hard_counts"].notna().sum() if "hard_counts" in refreshed.columns else 0
            )

        return result


def processed_path_for(date_str: str, detector: str) -> Path:
    return PROCESSED_DIR / f"features_{date_str}_{detector}.parquet"


def list_available_days() -> list[dict]:
    """Scan data/processed/ for already-processed days (uploaded previously or built-in)."""
    available = []
    for path in sorted(PROCESSED_DIR.glob("features_*.parquet")):
        m = re.match(r"features_(\d{8})_(SDD\d)\.parquet$", path.name)
        if m:
            available.append({"date": m.group(1), "detector": m.group(2), "path": path})
    return available


def process_uploaded_zip(uploaded_file) -> list[dict]:
    """
    Given a Streamlit UploadedFile (a PRADAN-format ZIP), extract it, run
    every usable (lc, gti) pair through the existing pipeline, and cache the
    resulting feature tables to data/processed/.

    Returns a list of {"date", "detector", "path", "summary"} for whatever
    was successfully processed. Raises ValueError if nothing usable was found
    (e.g. wrong file format, or only a .pi file with no matching .lc/.gti).
    """
    results = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        zip_path = tmp_path / "upload.zip"
        with open(zip_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tmp_path / "extracted")
        except zipfile.BadZipFile:
            raise ValueError(
                "That doesn't look like a valid ZIP file. Make sure you're uploading "
                "the .zip exactly as downloaded from the PRADAN portal, without renaming "
                "or re-zipping it."
            )

        pairs = _find_lc_gti_pairs(tmp_path / "extracted")
        if not pairs:
            raise ValueError(
                "No usable SOLEXS light-curve + GTI file pairs were found in this ZIP. "
                "Expected filenames like 'AL1_SOLEXS_<date>_SDD2_L1.lc.gz' and "
                "'...gti.gz' inside an SDD1/SDD2 folder, matching the PRADAN SOLEXS "
                "Level-1 product format."
            )

        for pair in pairs:
            ds = dp.load_soft_xray_day(
                pair["lc_path"], pair["gti_path"],
                detector=pair["detector"], date=pair["date"],
            )
            feats = fe.build_feature_table(ds.df)
            feats = fe.label_flares_from_threshold(feats)
            feats = fe.add_flare_class_labels(feats)

            out_path = processed_path_for(pair["date"], pair["detector"])
            feats.to_parquet(out_path)

            results.append({
                "date": pair["date"],
                "detector": pair["detector"],
                "path": out_path,
                "summary": ds.summary(),
            })

    return results


def format_date_label(date_str: str) -> str:
    """'20260618' -> '2026-06-18'"""
    return f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"


if __name__ == "__main__":
    # smoke test using the existing real ZIP, simulating an "upload"
    class _FakeUpload:
        def __init__(self, path: Path):
            self._data = path.read_bytes()
        def getbuffer(self):
            return self._data

    raw_zip = Path(__file__).resolve().parent.parent.parent / "solexs_raw"
    candidates = list(Path("/mnt/user-data/uploads").glob("*.zip"))
    test_zip = candidates[0] if candidates else None
    if test_zip:
        print(f"Testing with {test_zip}")
        results = process_uploaded_zip(_FakeUpload(test_zip))
        for r in results:
            print(r["date"], r["detector"], "->", r["path"], r["summary"])
    else:
        print("No test zip found; skipping smoke test.")
