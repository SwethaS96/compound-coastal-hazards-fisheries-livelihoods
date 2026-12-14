
"""
mankendelltable.py

Supplementary trend tables:
    Panel A: Regional box-averaged annual time series
    Panel B: Spatial grid-point trend fields (Annual and JJAS)

Methods:
    - OLS linear regression
    - Trend-Free Pre-Whitening Mann-Kendall test
    - Sen's slope
    - Benjamini-Hochberg False Discovery Rate (FDR)

Variables:
    - Marine Heatwave frequency
    - Marine Heatwave mean duration
    - Marine Heatwave mean maximum intensity
    - Annual mean 10 m wind speed
    - Annual mean significant wave height
    - JJAS mean wind speed
    - JJAS mean significant wave height
    - Temporal composite index (COAHI)

"""

import glob
import os
import re
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from scipy.stats import linregress
import pymannkendall as mk
from statsmodels.stats.multitest import multipletests

import marineHeatWaves as mhw


# =====================================================
# 1. PATHS AND STUDY DOMAIN
# =====================================================

sst_file = (
    "/Users/kiru/Desktop/christ/work/fishespaper/"
    "data/oisst/OISST_1981_2026.nc"
)

wind_file = (
    "/Users/kiru/Desktop/christ/work/fishespaper/"
    "data/wind/ERA5_Wind_1980_2026.nc"
)

swell_glob_pattern = (
    "/Users/kiru/Desktop/christ/work/ERA5_all/*.nc"
)

out_dir = "../output/supplementary_trends"
os.makedirs(out_dir, exist_ok=True)

# Study region
lon_min, lon_max = 74.0, 79.0
lat_min, lat_max = 6.0, 12.0

# Complete calendar years
mhw_years = np.arange(1982, 2026)   # 1982-2025
era5_years = np.arange(1980, 2026)  # 1980-2025

# Marine heatwave settings
mhw_clim_period = [1983, 2012]
mhw_min_duration = 5

MIN_VALID_YEARS = 10


# =====================================================
# 2. HELPER FUNCTIONS
# =====================================================

def standardize_and_crop(
    ds,
    lon_min,
    lon_max,
    lat_min,
    lat_max
):
    """
    Standardize coordinate names, handle ERA5 time coordinates,
    sort latitude, and crop the dataset.

    If time already exists as a dimension, retain it.
    A redundant valid_time coordinate is dropped only when
    time is already present as the actual dimension.
    """

    rename_map = {}

    # Standardize latitude and longitude
    coordinate_names = [
        ("latitude", "lat"),
        ("Latitude", "lat"),
        ("nav_lat", "lat"),
        ("longitude", "lon"),
        ("Longitude", "lon"),
        ("nav_lon", "lon"),
    ]

    for src, dst in coordinate_names:
        if src in ds.coords or src in ds.dims:
            if dst not in ds.coords and dst not in ds.dims:
                rename_map[src] = dst

    if rename_map:
        ds = ds.rename(rename_map)

    # Handle ERA5 valid_time safely
    if "valid_time" in ds.coords:

        if "time" in ds.dims:
            # Your ERA5 file has time as the actual dimension.
            # valid_time is an auxiliary coordinate.
            # The diagnostic confirmed both contain the same dates.
            ds = ds.drop_vars("valid_time")

        elif "valid_time" in ds.dims and "time" not in ds.dims:
            ds = ds.rename({"valid_time": "time"})

    # Sort time
    if "time" in ds.coords:
        ds = ds.sortby("time")

    # Sort latitude into ascending order
    if "lat" in ds.coords and ds["lat"].ndim == 1:
        if ds["lat"].values[0] > ds["lat"].values[-1]:
            ds = ds.sortby("lat")

    # Crop spatial domain
    if "lon" in ds.coords and "lat" in ds.coords:

        ds = ds.sel(
            lon=slice(lon_min, lon_max),
            lat=slice(lat_min, lat_max)
        )

    return ds


def extract_year_from_filename(filepath):
    """Extract four-digit year from filename."""

    match = re.search(
        r"(19|20)\d{2}",
        os.path.basename(filepath)
    )

    if match is None:
        raise ValueError(
            f"Could not extract year from filename: {filepath}"
        )

    return int(match.group(0))


def minmax_01(arr):
    """Min-max normalization, preserving NaN values."""

    arr = np.asarray(arr, dtype=float)

    result = np.full(arr.shape, np.nan, dtype=float)

    valid = np.isfinite(arr)

    if valid.sum() == 0:
        return result

    vmin = np.nanmin(arr[valid])
    vmax = np.nanmax(arr[valid])

    if np.isclose(vmax, vmin):
        result[valid] = 0.0
    else:
        result[valid] = (
            (arr[valid] - vmin) / (vmax - vmin)
        )

    return result


# =====================================================
# 3. TIME SERIES TREND ANALYSIS
# =====================================================

def analyze_1d_series(years, values, label):

    years = np.asarray(years, dtype=float)
    values = np.asarray(values, dtype=float)

    mask = np.isfinite(years) & np.isfinite(values)

    x = years[mask]
    y = values[mask]

    if len(y) < MIN_VALID_YEARS:
        return {
            "Variable": label,
            "Period": "Insufficient data",
            "OLS Slope (units/yr)": "NA",
            "OLS p-value": "NA",
            "TFPW MK Tau": "NA",
            "TFPW MK p-value": "NA",
            "Sen's Slope (units/yr)": "NA",
            "Agreement": "NA"
        }

    if np.nanstd(y) == 0:
        return {
            "Variable": label,
            "Period": f"{int(x.min())}–{int(x.max())}",
            "OLS Slope (units/yr)": "0.00000",
            "OLS p-value": "1.0000",
            "TFPW MK Tau": "0.000",
            "TFPW MK p-value": "1.0000",
            "Sen's Slope (units/yr)": "0.00000",
            "Agreement": "Yes"
        }

    ols = linregress(x, y)

    tfpw = mk.trend_free_pre_whitening_modification_test(
        y,
        alpha=0.05
    )

    ols_sig = ols.pvalue < 0.05
    tfpw_sig = tfpw.p < 0.05

    same_sign = np.sign(ols.slope) == np.sign(tfpw.slope)

    agreement = (
        "Yes"
        if ols_sig == tfpw_sig and same_sign
        else "No / Differs"
    )

    return {
        "Variable": label,
        "Period": f"{int(x.min())}–{int(x.max())}",
        "OLS Slope (units/yr)": f"{ols.slope:+.5f}",
        "OLS p-value": (
            f"{ols.pvalue:.4f}"
            if ols.pvalue >= 0.0001
            else "< 0.0001"
        ),
        "TFPW MK Tau": f"{tfpw.Tau:+.3f}",
        "TFPW MK p-value": (
            f"{tfpw.p:.4f}"
            if tfpw.p >= 0.0001
            else "< 0.0001"
        ),
        "Sen's Slope (units/yr)": f"{tfpw.slope:+.5f}",
        "Agreement": agreement
    }


# =====================================================
# 4. SPATIAL GRID TREND ANALYSIS
# =====================================================

def analyze_3d_grid(
    years,
    data_3d,
    label,
    save_mask_name=None
):
    """
    data_3d shape:
        (n_years, n_lat, n_lon)

    Land cells and unavailable values should be NaN.
    """

    years = np.asarray(years, dtype=float)
    data_3d = np.asarray(data_3d, dtype=float)

    nt, nlat, nlon = data_3d.shape

    if nt != len(years):
        raise ValueError(
            f"{label}: Number of years ({len(years)}) "
            f"does not match data dimension ({nt})."
        )

    ols_p = np.full((nlat, nlon), np.nan)
    tfpw_p = np.full((nlat, nlon), np.nan)
    sens_slope = np.full((nlat, nlon), np.nan)

    for i in range(nlat):
        for j in range(nlon):

            ts = data_3d[:, i, j]

            valid = np.isfinite(ts) & np.isfinite(years)

            if valid.sum() >= MIN_VALID_YEARS:

                x = years[valid]
                y = ts[valid]

                if np.nanstd(y) == 0:
                    ols_p[i, j] = 1.0
                    tfpw_p[i, j] = 1.0
                    sens_slope[i, j] = 0.0
                    continue

                ols_p[i, j] = linregress(x, y).pvalue

                res = mk.trend_free_pre_whitening_modification_test(
                    y,
                    alpha=0.05
                )

                tfpw_p[i, j] = res.p
                sens_slope[i, j] = res.slope

    ocean_mask = (
        np.isfinite(ols_p)
        & np.isfinite(tfpw_p)
    )

    n_ocean = int(ocean_mask.sum())

    if n_ocean == 0:

        return {
            "Spatial Field": label,
            "Ocean Cells (N)": 0,
            "OLS Sig (p < 0.05)": "0 (0.0%)",
            "TFPW MK Sig (p < 0.05)": "0 (0.0%)",
            "BH-FDR Sig (q < 0.05)": "0 (0.0%)",
            "Median Sen's Slope (IQR)": "NA"
        }

    ols_sig_n = int(
        (ols_p[ocean_mask] < 0.05).sum()
    )

    tfpw_sig_n = int(
        (tfpw_p[ocean_mask] < 0.05).sum()
    )

    # Benjamini-Hochberg FDR correction
    reject_fdr, _, _, _ = multipletests(
        ols_p[ocean_mask],
        alpha=0.05,
        method="fdr_bh"
    )

    fdr_sig_n = int(reject_fdr.sum())

    if save_mask_name:

        fdr_grid = np.full(
            (nlat, nlon),
            False,
            dtype=bool
        )

        fdr_grid[ocean_mask] = reject_fdr

        np.save(
            os.path.join(
                out_dir,
                f"fdr_mask_{save_mask_name}.npy"
            ),
            fdr_grid
        )

    s_vals = sens_slope[ocean_mask]

    med_s = np.nanmedian(s_vals)

    q25, q75 = np.nanpercentile(
        s_vals,
        [25, 75]
    )

    def pct(count):
        return (
            f"{count} ({100.0 * count / n_ocean:.1f}%)"
        )

    return {
        "Spatial Field": label,
        "Ocean Cells (N)": n_ocean,
        "OLS Sig (p < 0.05)": pct(ols_sig_n),
        "TFPW MK Sig (p < 0.05)": pct(tfpw_sig_n),
        "BH-FDR Sig (q < 0.05)": pct(fdr_sig_n),
        "Median Sen's Slope (IQR)": (
            f"{med_s:+.5f} "
            f"({q25:+.5f} to {q75:+.5f})"
        )
    }


# =====================================================
# 5. MARINE HEATWAVE ANNUAL METRICS
# =====================================================

def extract_mhw_annual_metrics(
    t_days,
    sst_1d_or_3d,
    years_target
):
    """
    Computes annual:
        - MHW frequency (events/year)
        - Mean event duration (days)
        - Mean event maximum intensity (deg C)

    Supports:
        1D: (time,)
        3D: (time, lat, lon)

    Events are assigned to the calendar year in which
    the event starts.
    """

    is_1d = sst_1d_or_3d.ndim == 1

    if is_1d:
        arr = sst_1d_or_3d[:, None, None]
    else:
        arr = sst_1d_or_3d

    _, nlat, nlon = arr.shape
    ny = len(years_target)

    freq_out = np.full(
        (ny, nlat, nlon),
        np.nan
    )

    dur_out = np.full(
        (ny, nlat, nlon),
        np.nan
    )

    int_out = np.full(
        (ny, nlat, nlon),
        np.nan
    )

    # Convert dates to ordinal days
    t_ord = np.array(
        [
            int(pd.Timestamp(d).toordinal())
            for d in t_days
        ],
        dtype=np.int64
    )

    skipped_missing = 0
    processed_cells = 0

    for i in range(nlat):
        for j in range(nlon):

            ts = np.asarray(
                arr[:, i, j],
                dtype=float
            )

            # Skip completely missing grid cells
            if not np.isfinite(ts).any():
                skipped_missing += 1
                continue

            # marineHeatWaves.detect requires a complete
            # daily time series. Do not silently interpolate.
            if not np.isfinite(ts).all():
                skipped_missing += 1
                continue

            mhwb, clim = mhw.detect(
                t_ord,
                ts,
                climatologyPeriod=mhw_clim_period,
                minDuration=mhw_min_duration
            )

            # Convert event lists to NumPy arrays
            ev_starts = np.asarray(
                mhwb["time_start"],
                dtype=int
            )

            ev_dur = np.asarray(
                mhwb["duration"],
                dtype=float
            )

            ev_int = np.asarray(
                mhwb["intensity_max"],
                dtype=float
            )

            # Event start year
            ev_years = np.array(
                [
                    pd.Timestamp.fromordinal(int(d)).year
                    for d in ev_starts
                ],
                dtype=int
            )

            for idx, yr in enumerate(years_target):

                sel = ev_years == int(yr)

                # Frequency is zero when no events occur
                freq_out[idx, i, j] = int(sel.sum())

                if np.any(sel):

                    dur_out[idx, i, j] = float(
                        np.mean(ev_dur[sel])
                    )

                    int_out[idx, i, j] = float(
                        np.mean(ev_int[sel])
                    )

                else:

                    dur_out[idx, i, j] = np.nan
                    int_out[idx, i, j] = np.nan

            processed_cells += 1

    print(
        f"[MHW] Processed cells: {processed_cells}; "
        f"skipped cells: {skipped_missing}"
    )

    if is_1d:
        return (
            freq_out[:, 0, 0],
            dur_out[:, 0, 0],
            int_out[:, 0, 0]
        )

    return freq_out, dur_out, int_out


# =====================================================
# 6. LOAD SST AND COMPUTE MHW METRICS
# =====================================================

print("\n[INFO] Loading SST dataset for MHW metrics...")

ds_sst = xr.open_dataset(sst_file)

sst_var = (
    "sst"
    if "sst" in ds_sst.data_vars
    else list(ds_sst.data_vars)[0]
)

ds_sst = standardize_and_crop(
    ds_sst,
    lon_min,
    lon_max,
    lat_min,
    lat_max
)

ds_sst = ds_sst.sortby("time")

sst_da = ds_sst[sst_var].sel(
    time=slice(
        f"{mhw_years[0]}-01-01",
        f"{mhw_years[-1]}-12-31"
    )
)

print("[INFO] SST dimensions:", sst_da.shape)
print(
    "[INFO] SST period:",
    str(sst_da.time.values[0]),
    "to",
    str(sst_da.time.values[-1])
)

# Regional box-averaged SST
sst_box_1d = (
    sst_da
    .mean(
        dim=("lat", "lon"),
        skipna=True
    )
    .values
)

print("[INFO] Computing regional MHW metrics...")

mhw_freq_box, mhw_dur_box, mhw_int_box = (
    extract_mhw_annual_metrics(
        sst_da["time"].values,
        sst_box_1d,
        mhw_years
    )
)

# Spatial MHW metrics
print("[INFO] Computing spatial MHW metrics...")

mhw_freq_grid, mhw_dur_grid, mhw_int_grid = (
    extract_mhw_annual_metrics(
        sst_da["time"].values,
        sst_da.values,
        mhw_years
    )
)


# =====================================================
# 7. LOAD ERA5 WIND DATA
# =====================================================

print("\n[INFO] Loading ERA5 wind dataset...")

ds_wind = xr.open_dataset(wind_file)

ds_wind = standardize_and_crop(
    ds_wind,
    lon_min,
    lon_max,
    lat_min,
    lat_max
)

ds_wind = ds_wind.sel(
    time=slice(
        f"{era5_years[0]}-01-01",
        f"{era5_years[-1]}-12-31"
    )
)

# Check required variables
for var in ["u10", "v10"]:

    if var not in ds_wind.data_vars:
        raise KeyError(
            f"Wind dataset is missing required variable: {var}"
        )

# Calculate wind speed
wspd_da = np.sqrt(
    ds_wind["u10"] ** 2
    + ds_wind["v10"] ** 2
)

print("[INFO] Wind dimensions:", wspd_da.shape)

# Annual mean wind speed
wspd_ann_da = (
    wspd_da
    .groupby("time.year")
    .mean(
        dim="time",
        skipna=True
    )
    .reindex(year=era5_years)
)

wspd_ann_grid = wspd_ann_da.values

# JJAS mean wind speed
wspd_jjas_da = (
    wspd_da
    .where(
        wspd_da["time"].dt.month.isin([6, 7, 8, 9])
    )
    .groupby("time.year")
    .mean(
        dim="time",
        skipna=True
    )
    .reindex(year=era5_years)
)

wspd_jjas_grid = wspd_jjas_da.values

# Regional annual mean wind speed
wspd_ann_box = np.nanmean(
    wspd_ann_grid,
    axis=(1, 2)
)


# =====================================================
# 8. LOAD ERA5 SWELL DATA
# =====================================================

print("\n[INFO] Loading ERA5 swell files...")

swell_files = sorted(
    glob.glob(swell_glob_pattern)
)

if len(swell_files) == 0:
    raise FileNotFoundError(
        "No swell NetCDF files found. "
        f"Check this pattern: {swell_glob_pattern}"
    )

print("[INFO] Number of swell files:", len(swell_files))

swell_list = []

for fp in swell_files:

    print("[INFO] Reading:", os.path.basename(fp))

    ds_s = xr.open_dataset(fp)

    # Identify significant wave height variable
    if "var234" in ds_s.data_vars:
        var_name = "var234"

    elif "swell_height" in ds_s.data_vars:
        var_name = "swell_height"

    else:
        var_name = list(ds_s.data_vars)[0]

    ds_s = ds_s.rename(
        {var_name: "swell_height"}
    )

    # Standardize coordinates and crop
    ds_s = standardize_and_crop(
        ds_s,
        lon_min,
        lon_max,
        lat_min,
        lat_max
    )

    yr = extract_year_from_filename(fp)

    # Identify time dimension if not already named time
    if "time" not in ds_s["swell_height"].dims:

        non_spatial_dims = [
            d for d in ds_s["swell_height"].dims
            if d not in ("lat", "lon")
        ]

        if len(non_spatial_dims) != 1:
            raise ValueError(
                f"Cannot identify time dimension in {fp}. "
                f"Dimensions: {ds_s['swell_height'].dims}"
            )

        ds_s = ds_s.rename(
            {non_spatial_dims[0]: "time"}
        )

    # If the file has no usable datetime coordinate,
    # construct daily dates using the year in its filename.
    time_values = ds_s["time"].values

    if (
        not np.issubdtype(
            np.asarray(time_values).dtype,
            np.datetime64
        )
    ):

        ds_s = ds_s.assign_coords(
            time=pd.date_range(
                f"{yr}-01-01",
                periods=ds_s.sizes["time"],
                freq="D"
            )
        )

    # Retain the actual time coordinate if it is already datetime
    # and check that it belongs to the expected file year.
    else:

        file_years = np.unique(
            pd.DatetimeIndex(time_values).year
        )

        if len(file_years) > 0 and yr not in file_years:
            warnings.warn(
                f"Filename year {yr} does not match "
                f"time coordinate years {file_years} in {fp}"
            )

    swell_list.append(
        ds_s["swell_height"]
    )

    ds_s.close()


# Concatenate all swell files
swell_da = xr.concat(
    swell_list,
    dim="time"
).sortby("time")

# Remove duplicate timestamps, if any
time_index = pd.Index(swell_da["time"].values)

if time_index.has_duplicates:

    print(
        "[WARNING] Duplicate swell timestamps found. "
        "Keeping the first occurrence."
    )

    _, unique_indices = np.unique(
        swell_da["time"].values,
        return_index=True
    )

    swell_da = swell_da.isel(
        time=np.sort(unique_indices)
    )

# Restrict to common ERA5 period
swell_da = swell_da.sel(
    time=slice(
        f"{era5_years[0]}-01-01",
        f"{era5_years[-1]}-12-31"
    )
)

print("\n[CHECK] Swell temporal coverage:")

if swell_da.sizes["time"] > 0:

    print(
        "Start:",
        str(swell_da.time.values[0])
    )

    print(
        "End:",
        str(swell_da.time.values[-1])
    )

available_swell_years = np.unique(
    swell_da["time"].dt.year.values
)

missing_swell_years = np.setdiff1d(
    era5_years,
    available_swell_years
)

print(
    "Available swell years:",
    available_swell_years
)

print(
    "Missing swell years:",
    missing_swell_years
)


# =====================================================
# 9. SWELL ANNUAL AND JJAS MEANS
# =====================================================

print("\n[INFO] Computing annual swell means...")

# Annual mean significant wave height
swh_ann_da = (
    swell_da
    .groupby("time.year")
    .mean(
        dim="time",
        skipna=True
    )
    .reindex(year=era5_years)
)

swh_ann_grid = swh_ann_da.values

# JJAS mean significant wave height
swh_jjas_da = (
    swell_da
    .where(
        swell_da["time"].dt.month.isin([6, 7, 8, 9])
    )
    .groupby("time.year")
    .mean(
        dim="time",
        skipna=True
    )
    .reindex(year=era5_years)
)

swh_jjas_grid = swh_jjas_da.values

# Regional annual mean significant wave height
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=RuntimeWarning)

    swh_ann_box = np.nanmean(
        swh_ann_grid,
        axis=(1, 2)
    )


# =====================================================
# 10. TEMPORAL COAHI
# =====================================================

print("\n[INFO] Computing temporal COAHI...")

# Align ERA5 years with MHW years
common_mask = np.isin(
    era5_years,
    mhw_years
)

wspd_common = wspd_ann_box[common_mask]
swh_common = swh_ann_box[common_mask]

# Verify that all three variables have matching lengths
if not (
    len(mhw_freq_box)
    == len(wspd_common)
    == len(swh_common)
):
    raise ValueError(
        "MHW, wind and swell series have different lengths. "
        "Check the time alignment."
    )

# Use only years where all three variables are available
coahi_valid = (
    np.isfinite(mhw_freq_box)
    & np.isfinite(wspd_common)
    & np.isfinite(swh_common)
)

temp_coahi = np.full(
    len(mhw_years),
    np.nan,
    dtype=float
)

if coahi_valid.sum() > 0:

    mhw_norm = minmax_01(
        mhw_freq_box[coahi_valid]
    )

    wind_norm = minmax_01(
        wspd_common[coahi_valid]
    )

    swell_norm = minmax_01(
        swh_common[coahi_valid]
    )

    temp_coahi[coahi_valid] = (
        mhw_norm
        + wind_norm
        + swell_norm
    ) / 3.0

print(
    "[INFO] Valid COAHI years:",
    int(coahi_valid.sum()),
    "out of",
    len(mhw_years)
)


# =====================================================
# 11. BUILD PANEL A: REGIONAL TIME SERIES
# =====================================================

print("\n[INFO] Computing Panel A (regional time series)...")

panel_a_rows = [

    analyze_1d_series(
        mhw_years,
        mhw_freq_box,
        "MHW frequency"
    ),

    analyze_1d_series(
        mhw_years,
        mhw_dur_box,
        "MHW mean duration"
    ),

    analyze_1d_series(
        mhw_years,
        mhw_int_box,
        "MHW mean max intensity"
    ),

    analyze_1d_series(
        era5_years,
        wspd_ann_box,
        "Annual mean wind speed"
    ),

    analyze_1d_series(
        era5_years,
        swh_ann_box,
        "Annual mean SWH"
    ),

    analyze_1d_series(
        mhw_years,
        temp_coahi,
        "Temporal composite index (COAHI)"
    )
]

panel_a_df = pd.DataFrame(
    panel_a_rows
)


# =====================================================
# 12. BUILD PANEL B: SPATIAL GRID TRENDS
# =====================================================

print(
    "\n[INFO] Computing Panel B "
    "(spatial grid-point fields and BH-FDR)..."
)

panel_b_rows = [

    analyze_3d_grid(
        mhw_years,
        mhw_freq_grid,
        "MHW frequency (annual)",
        "mhw_freq"
    ),

    analyze_3d_grid(
        mhw_years,
        mhw_dur_grid,
        "MHW mean duration (annual)",
        "mhw_dur"
    ),

    analyze_3d_grid(
        mhw_years,
        mhw_int_grid,
        "MHW mean max intensity (annual)",
        "mhw_int"
    ),

    analyze_3d_grid(
        era5_years,
        wspd_ann_grid,
        "Wind speed (annual)",
        "wind_ann"
    ),

    analyze_3d_grid(
        era5_years,
        wspd_jjas_grid,
        "Wind speed (JJAS)",
        "wind_jjas"
    ),

    analyze_3d_grid(
        era5_years,
        swh_ann_grid,
        "SWH (annual)",
        "swh_ann"
    ),

    analyze_3d_grid(
        era5_years,
        swh_jjas_grid,
        "SWH (JJAS)",
        "swh_jjas"
    )
]

panel_b_df = pd.DataFrame(
    panel_b_rows
)


# =====================================================
# 13. SAVE OUTPUTS
# =====================================================

print("\n[INFO] Saving supplementary trend tables...")

panel_a_csv = os.path.join(
    out_dir,
    "Table_SX_PanelA_Regional.csv"
)

panel_b_csv = os.path.join(
    out_dir,
    "Table_SX_PanelB_Spatial.csv"
)

panel_a_df.to_csv(
    panel_a_csv,
    index=False
)

panel_b_df.to_csv(
    panel_b_csv,
    index=False
)

excel_path = os.path.join(
    out_dir,
    "Supplementary_Table_SX_Trends_FDR.xlsx"
)

with pd.ExcelWriter(
    excel_path,
    engine="openpyxl"
) as writer:

    panel_a_df.to_excel(
        writer,
        sheet_name="PanelA_Regional",
        index=False
    )

    panel_b_df.to_excel(
        writer,
        sheet_name="PanelB_Spatial",
        index=False
    )


# =====================================================
# 14. PRINT RESULTS
# =====================================================

print("\n" + "=" * 70)
print("PANEL A: REGIONAL TIME SERIES")
print("=" * 70)

print(
    panel_a_df.to_string(index=False)
)

print("\n" + "=" * 70)
print("PANEL B: SPATIAL GRID TRENDS")
print("=" * 70)

print(
    panel_b_df.to_string(index=False)
)

print("\n" + "=" * 70)
print("[INFO] Supplementary trend analysis completed.")
print("[INFO] Output directory:", os.path.abspath(out_dir))
print("[INFO] Regional CSV:", panel_a_csv)
print("[INFO] Spatial CSV:", panel_b_csv)
print("[INFO] Excel workbook:", excel_path)
print("=" * 70)


# =====================================================
# 15. CLOSE DATASETS
# =====================================================

ds_sst.close()
ds_wind.close()

print("[INFO] Datasets closed.")
