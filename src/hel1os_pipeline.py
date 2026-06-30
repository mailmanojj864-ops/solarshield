"""
SolarShield AI - HEL1OS Data Pipeline
========================================
Reads Aditya-L1 HEL1OS Level-1 FITS products (hard X-ray light curves +
GTI) and produces a clean DataFrame on the SAME time basis (Unix epoch
seconds, column name `time`/`unix_time`) as data_pipeline.py uses for
SOLEXS soft X-ray -- so the two can be merged directly for fusion features.

Real instrument files used (from HLS_20260618_120006_43182sec_lev1_V111):
  cdte/lightcurve_cdte1.fits   -> CdTe detector unit 1, 5 energy-band extensions
  cdte/lightcurve_cdte2.fits   -> CdTe detector unit 2
  czt/lightcurve_czt1.fits     -> CZT detector unit 1, 5 energy-band extensions
  czt/lightcurve_czt2.fits     -> CZT detector unit 2
  aux/gticdte1.fits, gticdte2.fits, gticzt1.fits, gticzt2.fits -> per-detector GTIs

KEY STRUCTURAL DIFFERENCES FROM SOLEXS (handled here):
  - Time is stored as MJD + an ISOT string column, not Unix-epoch seconds
    like SOLEXS -- converted to Unix epoch here so both instruments share
    a common `unix_time` column.
  - Count column is named CTR (count rate) with a STAT_ERR column, not
    COUNTS like SOLEXS.
  - Each light curve FITS file has MULTIPLE energy-band extensions (HDUs)
    rather than one. The widest/total band is used as the primary signal
    (CDTE: 1.8-90 keV, CZT: 18-160 keV); narrower bands are kept available
    via `read_hard_xray_lightcurve(..., band=...)` for future hardness-ratio
    work, but are not required for the current fusion features.
  - GTI column names are lowercase (`tstart`/`tstop`) vs SOLEXS's uppercase.

DEFAULT CHANNEL CHOICE:
  CZT1's total band (18-160 keV) is used as the default "hard X-ray" signal
  for fusion with SOLEXS soft X-ray, since CZT covers the higher energies
  more characteristic of hard X-ray flare emission. CdTe (lower energy,
  5-90 keV) is also available and stored, but not the default.
"""

from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time

# Widest/total energy band extension name per detector, used as the
# default single-channel hard X-ray signal.
TOTAL_BAND_EXTNAME = {
    "cdte1": "CDTE1_LC_BAND_1.80KEV_TO_90.00KEV",
    "cdte2": "CDTE2_LC_BAND_1.80KEV_TO_90.00KEV",
    "czt1": "CZT1_LC_BAND_18.00KEV_TO_160.00KEV",
    "czt2": "CZT2_LC_BAND_18.00KEV_TO_160.00KEV",
}

DEFAULT_DETECTOR = "czt1"


def _mjd_to_unix(mjd: np.ndarray) -> np.ndarray:
    """Convert Modified Julian Date to Unix epoch seconds."""
    t = Time(mjd, format="mjd", scale="utc")
    return t.unix


def read_hard_xray_lightcurve(lc_path: str | Path, band: str | None = None) -> pd.DataFrame:
    """
    Read one HEL1OS light curve FITS file (e.g. lightcurve_czt1.fits).

    `band` selects which energy-band extension to read by EXTNAME. If None,
    uses the detector's total/widest band (looked up by filename pattern).

    Returns a DataFrame with columns:
        time       - pandas Timestamp (UTC)
        unix_time  - float seconds since Unix epoch
        hard_counts - count rate (renamed from CTR) for the selected band
        stat_err   - statistical error on the count rate
        band       - the EXTNAME of the band that was read (for traceability)
    """
    lc_path = Path(lc_path)
    detector_key = lc_path.stem.replace("lightcurve_", "")  # e.g. "czt1", "cdte2"

    with fits.open(lc_path) as hdul:
        if band is None:
            band = TOTAL_BAND_EXTNAME.get(detector_key)
        if band is None:
            # fall back to the last extension (typically the widest band)
            target_hdu = hdul[-1]
        else:
            target_hdu = hdul[band]

        data = target_hdu.data
        mjd = np.asarray(data["MJD"], dtype="float64")
        ctr = np.asarray(data["CTR"], dtype="float64")
        stat_err = np.asarray(data["STAT_ERR"], dtype="float64")
        band_name = target_hdu.header.get("EXTNAME", str(band))

    unix_time = _mjd_to_unix(mjd)
    df = pd.DataFrame({
        "unix_time": unix_time,
        "hard_counts": ctr,
        "stat_err": stat_err,
    })
    df["time"] = pd.to_datetime(df["unix_time"], unit="s", utc=True)
    df["band"] = band_name
    df = df[["time", "unix_time", "hard_counts", "stat_err", "band"]].sort_values("time").reset_index(drop=True)
    return df


def read_hard_xray_gti(gti_path: str | Path) -> pd.DataFrame:
    """
    Read a HEL1OS GTI FITS file. Column names are lowercase (tstart/tstop)
    and values are MJD, unlike SOLEXS's uppercase/Unix-epoch GTI files.
    """
    gti_path = Path(gti_path)
    with fits.open(gti_path) as hdul:
        data = hdul[1].data
        tstart_mjd = np.asarray(data["tstart"], dtype="float64")
        tstop_mjd = np.asarray(data["tstop"], dtype="float64")

    df = pd.DataFrame({
        "start": pd.to_datetime(_mjd_to_unix(tstart_mjd), unit="s", utc=True),
        "stop": pd.to_datetime(_mjd_to_unix(tstop_mjd), unit="s", utc=True),
    })
    return df.sort_values("start").reset_index(drop=True)


def flag_gti(df: pd.DataFrame, gti: pd.DataFrame) -> pd.DataFrame:
    """Same logic as data_pipeline.flag_gti, kept local to avoid cross-imports."""
    in_gti = np.zeros(len(df), dtype=bool)
    times = df["time"].values
    for _, row in gti.iterrows():
        mask = (times >= row["start"].to_datetime64()) & (times <= row["stop"].to_datetime64())
        in_gti |= mask
    out = df.copy()
    out["in_gti"] = in_gti
    return out


def clean_hard_xray(df: pd.DataFrame, max_gap_fill_s: int = 5) -> pd.DataFrame:
    """Mirror of data_pipeline.clean_lightcurve, applied to the hard_counts column."""
    out = df.copy()
    out.loc[~out["in_gti"], "hard_counts"] = np.nan

    is_na = out["hard_counts"].isna()
    run_id = (is_na != is_na.shift()).cumsum()
    run_lengths = is_na.groupby(run_id).transform("sum")
    fillable = is_na & out["in_gti"] & (run_lengths <= max_gap_fill_s)

    interpolated = out["hard_counts"].interpolate(method="linear", limit_area="inside")
    out.loc[fillable, "hard_counts"] = interpolated.loc[fillable]
    out["is_interpolated_hard"] = fillable
    return out


@dataclass
class HardXrayDataset:
    df: pd.DataFrame
    gti: pd.DataFrame
    detector: str   # e.g. "czt1"
    date: str

    def summary(self) -> dict:
        valid = self.df["in_gti"] & self.df["hard_counts"].notna()
        return {
            "detector": self.detector,
            "date": self.date,
            "band": self.df["band"].iloc[0] if len(self.df) else None,
            "rows_total": len(self.df),
            "rows_valid": int(valid.sum()),
            "coverage_pct": round(100 * valid.sum() / len(self.df), 2) if len(self.df) else 0.0,
            "counts_min": float(self.df.loc[valid, "hard_counts"].min()) if valid.any() else None,
            "counts_max": float(self.df.loc[valid, "hard_counts"].max()) if valid.any() else None,
        }


def load_hard_xray_day(lc_path: str | Path, gti_path: str | Path,
                        detector: str = DEFAULT_DETECTOR, date: str = "",
                        band: str | None = None) -> HardXrayDataset:
    """Convenience loader: read, flag, and clean one HEL1OS light curve + GTI pair."""
    lc = read_hard_xray_lightcurve(lc_path, band=band)
    gti = read_hard_xray_gti(gti_path)
    flagged = flag_gti(lc, gti)
    cleaned = clean_hard_xray(flagged)
    return HardXrayDataset(df=cleaned, gti=gti, detector=detector, date=date)


def merge_soft_and_hard(soft_df: pd.DataFrame, hard_df: pd.DataFrame,
                         tolerance_s: float = 1.0) -> pd.DataFrame:
    """
    Merge a SOLEXS soft X-ray DataFrame (from data_pipeline.py, has `time`,
    `counts`) with a HEL1OS hard X-ray DataFrame (has `time`, `hard_counts`)
    onto a common per-second timeline using a nearest-time merge, since the
    two instruments don't share identical timestamps to the millisecond.

    Returns soft_df with an added `hard_counts` column (NaN where no hard
    X-ray sample falls within `tolerance_s` seconds).
    """
    soft_sorted = soft_df.sort_values("time").copy()
    hard_sorted = hard_df[["time", "hard_counts"]].sort_values("time").copy()
    # Normalize both sides to the same datetime64 precision -- pandas
    # merge_asof requires matching dtypes, and SOLEXS's epoch-derived
    # timestamps and HEL1OS's astropy-derived timestamps don't always
    # come out at the same internal resolution (s vs ns).
    soft_sorted["time"] = soft_sorted["time"].astype("datetime64[ns, UTC]")
    hard_sorted["time"] = hard_sorted["time"].astype("datetime64[ns, UTC]")
    merged = pd.merge_asof(
        soft_sorted, hard_sorted, on="time", direction="nearest",
        tolerance=pd.Timedelta(seconds=tolerance_s),
    )
    return merged


if __name__ == "__main__":
    import sys
    base = Path(__file__).resolve().parent.parent / "data" / "raw_hel1os"
    czt1_lc = base / "czt" / "lightcurve_czt1.fits"
    czt1_gti = base / "aux" / "gticzt1.fits"

    if not czt1_lc.exists():
        print(f"No HEL1OS data found at {base}. Run from upload_handler instead, or "
              f"copy a HEL1OS folder there for a standalone test.")
        sys.exit(0)

    ds = load_hard_xray_day(czt1_lc, czt1_gti, detector="czt1", date="20260618")
    print(ds.summary())
