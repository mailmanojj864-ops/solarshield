"""
SolarShield AI - Data Pipeline
================================
Reads Aditya-L1 SOLEXS Level-1 FITS products (.lc, .gti, .pi) and produces
a clean, gap-aware pandas DataFrame ready for feature engineering.

Real instrument files used (from AL1_SLX_L1_20260618_v1.0):
  SDD2/AL1_SOLEXS_20260618_SDD2_L1.lc   -> 1 Hz soft X-ray COUNTS light curve
  SDD2/AL1_SOLEXS_20260618_SDD2_L1.gti  -> Good Time Intervals (valid science windows)
  SDD2/AL1_SOLEXS_20260618_SDD2_L1.pi   -> per-photon PI/spectral events (not used
                                           for nowcasting; far too granular, kept
                                           for future spectral-hardness work)

NOTE ON HARD X-RAY (HEL1OS) DATA:
The original plan called for fusing SOLEXS (soft X-ray) with HEL1OS (hard X-ray).
This archive only contains SOLEXS data -- there is no HEL1OS file here. Rather
than fabricate a second channel, this pipeline runs on SOLEXS alone and is
structured so a HEL1OS .lc file can be merged in later via `load_hard_xray()`
(stubbed below) without changing any downstream code.
"""

from __future__ import annotations
import gzip
import shutil
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
from astropy.io import fits


# ---------------------------------------------------------------------------
# Low-level FITS readers
# ---------------------------------------------------------------------------

def _ensure_decompressed(path: Path) -> Path:
    """If given a .gz path, decompress next to it and return the plain path."""
    path = Path(path)
    if path.suffix == ".gz":
        out_path = path.with_suffix("")
        if not out_path.exists():
            with gzip.open(path, "rb") as f_in, open(out_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
        return out_path
    return path


def read_lightcurve(lc_path: str | Path) -> pd.DataFrame:
    """
    Read a SOLEXS .lc (or .lc.gz) FITS light curve file.

    Returns a DataFrame with columns:
        time      - pandas Timestamp (UTC), derived from Unix-epoch seconds
        unix_time - raw float seconds since epoch (as stored in FITS)
        counts    - raw instrument count rate (NaN where instrument had no data)
    """
    lc_path = _ensure_decompressed(Path(lc_path))
    with fits.open(lc_path) as hdul:
        data = hdul[1].data
        time = np.asarray(data["TIME"], dtype="float64")
        counts = np.asarray(data["COUNTS"], dtype="float64")

    df = pd.DataFrame({"unix_time": time, "counts": counts})
    df["time"] = pd.to_datetime(df["unix_time"], unit="s", utc=True)
    df = df[["time", "unix_time", "counts"]].sort_values("time").reset_index(drop=True)
    return df


def read_gti(gti_path: str | Path) -> pd.DataFrame:
    """
    Read a SOLEXS .gti (Good Time Interval) FITS file.

    Returns a DataFrame with columns: start, stop (UTC Timestamps).
    These intervals mark windows where the instrument was actually taking
    valid science data -- everything outside these windows should be treated
    as a data gap, not as "zero flux".
    """
    gti_path = _ensure_decompressed(Path(gti_path))
    with fits.open(gti_path) as hdul:
        data = hdul[1].data
        start = np.asarray(data["START"], dtype="float64")
        stop = np.asarray(data["STOP"], dtype="float64")

    df = pd.DataFrame({
        "start": pd.to_datetime(start, unit="s", utc=True),
        "stop": pd.to_datetime(stop, unit="s", utc=True),
    })
    return df.sort_values("start").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cleaning / merging
# ---------------------------------------------------------------------------

@dataclass
class SoftXrayDataset:
    df: pd.DataFrame          # cleaned, GTI-flagged light curve
    gti: pd.DataFrame         # the GTI table used
    detector: str
    date: str

    def summary(self) -> dict:
        valid = self.df["in_gti"] & self.df["counts"].notna()
        return {
            "detector": self.detector,
            "date": self.date,
            "rows_total": len(self.df),
            "rows_valid": int(valid.sum()),
            "coverage_pct": round(100 * valid.sum() / len(self.df), 2),
            "counts_min": float(self.df.loc[valid, "counts"].min()) if valid.any() else None,
            "counts_max": float(self.df.loc[valid, "counts"].max()) if valid.any() else None,
        }


def flag_gti(df: pd.DataFrame, gti: pd.DataFrame) -> pd.DataFrame:
    """Add an `in_gti` boolean column marking rows inside a good-time-interval."""
    in_gti = np.zeros(len(df), dtype=bool)
    times = df["time"].values
    for _, row in gti.iterrows():
        mask = (times >= row["start"].to_datetime64()) & (times <= row["stop"].to_datetime64())
        in_gti |= mask
    out = df.copy()
    out["in_gti"] = in_gti
    return out


def clean_lightcurve(df: pd.DataFrame, max_gap_fill_s: int = 5) -> pd.DataFrame:
    """
    Clean a flagged light curve:
      - outside-GTI rows -> counts forced to NaN (instrument wasn't observing)
      - short gaps (<= max_gap_fill_s seconds) inside GTI windows are linearly
        interpolated (instrument dropouts / telemetry blips)
      - longer gaps are left as NaN so they don't get treated as real flux
    """
    out = df.copy()
    out.loc[~out["in_gti"], "counts"] = np.nan

    # interpolate only short runs of NaN within GTI
    is_na = out["counts"].isna()
    # identify run lengths of consecutive NaNs
    run_id = (is_na != is_na.shift()).cumsum()
    run_lengths = is_na.groupby(run_id).transform("sum")
    fillable = is_na & out["in_gti"] & (run_lengths <= max_gap_fill_s)

    interpolated = out["counts"].interpolate(method="linear", limit_area="inside")
    out.loc[fillable, "counts"] = interpolated.loc[fillable]
    out["is_interpolated"] = fillable
    return out


def load_hard_xray(hel1os_lc_path: str | Path | None = None) -> pd.DataFrame | None:
    """
    Stub for fusing in HEL1OS hard X-ray data once available.
    Returns None if no path is given (current archive has no HEL1OS file).
    When available, expected to return a DataFrame with columns:
        time, unix_time, hard_counts
    so it can be merged on `time` with the soft X-ray DataFrame.
    """
    if hel1os_lc_path is None:
        return None
    # Placeholder: HEL1OS files follow a similar FITS RATE-table layout to SOLEXS.
    # Once a real file is available, reuse read_lightcurve() and rename the
    # 'counts' column to 'hard_counts' before merging on 'time'.
    df = read_lightcurve(hel1os_lc_path)
    return df.rename(columns={"counts": "hard_counts"})


# ---------------------------------------------------------------------------
# Top-level loader
# ---------------------------------------------------------------------------

def load_soft_xray_day(lc_path: str | Path, gti_path: str | Path,
                        detector: str = "SDD2", date: str = "2026-06-18") -> SoftXrayDataset:
    """Convenience loader: read, flag, and clean one day of SOLEXS soft X-ray data."""
    lc = read_lightcurve(lc_path)
    gti = read_gti(gti_path)
    flagged = flag_gti(lc, gti)
    cleaned = clean_lightcurve(flagged)
    return SoftXrayDataset(df=cleaned, gti=gti, detector=detector, date=date)


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent / "data" / "raw" / "AL1_SLX_L1_20260618_v1.0" / "SDD2"
    ds = load_soft_xray_day(
        base / "AL1_SOLEXS_20260618_SDD2_L1.lc.gz",
        base / "AL1_SOLEXS_20260618_SDD2_L1.gti.gz",
    )
    print(ds.summary())
    out_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "soft_xray_20260618_SDD2.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.df.to_parquet(out_path)
    print(f"Saved cleaned light curve -> {out_path}")
