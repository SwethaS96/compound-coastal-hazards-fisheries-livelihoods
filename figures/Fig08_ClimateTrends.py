"""
Fig08_ClimateTrends.py

Publication-quality 1x3 panel figure of long-term climate trends over the
Thangashery-Inayam study region (1981-2025):
  (a) Sea Surface Temperature Trend   (OISST)
  (b) Wind Speed Trend                (ERA5 u10, v10 -> wind_speed)
  (c) Significant Swell Height Trend  (ERA5 yearly files, var234 -> swell_height)

Trend estimator: Sen's slope (scipy.stats.theilslopes) on annual mean values,
reported as trend per decade. Statistical significance assessed via
Mann-Kendall test (pymannkendall if available, otherwise a Kendall-tau based
fallback using scipy.stats.kendalltau); grid cells with p < 0.05 are stippled.
"""

# =====================================================
# IMPORT LIBRARIES
# =====================================================
import os
import re
import sys
import glob
import datetime
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib as mpl
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.stats import theilslopes, kendalltau
from tqdm import tqdm

# Try to use pymannkendall for significance testing; fall back to a
# kendalltau-based implementation if it is not installed
try:
    import pymannkendall as mk
    HAVE_PYMANNKENDALL = True
except ImportError:
    HAVE_PYMANNKENDALL = False

# =====================================================
# FONT / STYLE SETTINGS (publication quality)
# =====================================================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["axes.linewidth"] = 1.0
mpl.rcParams["mathtext.default"] = "regular"

# =====================================================
# FILE PATHS
# =====================================================
sst_file = "/Users/kiru/Desktop/christ/work/fishespaper/data/oisst/OISST_1981_2026.nc"
wind_file = "/Users/kiru/Desktop/christ/work/fishespaper/data/wind/ERA5_Wind_1980_2026.nc"
swell_glob_pattern = "/Users/kiru/Desktop/christ/work/ERA5_all/*.nc"

out_fig_file = "../figures/Fig08_Climate_Trends.png"
os.makedirs(os.path.dirname(out_fig_file), exist_ok=True)

# =====================================================
# STUDY REGION AND COMMON PERIOD
# =====================================================
lon_min, lon_max = 74, 79
lat_min, lat_max = 6, 12

start_date = "1981-01-01"
end_date = "2025-12-31"

# Kochi location
kochi_lon = 76.27
kochi_lat = 9.97


# =====================================================
# HELPER: PROGRESS PRINTING
# =====================================================
def log(msg):
    """Print a timestamped progress message."""
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {msg}")


# =====================================================
# HELPER: VERIFY REQUIRED COORDS/VARS EXIST
# =====================================================
def verify_dataset(ds, required_coords, required_vars, label):
    """Check that a dataset has the required coordinates and variables."""
    ok = True
    for coord in required_coords:
        if coord not in ds.coords and coord not in ds.dims:
            print(f"ERROR: {label} is missing required coordinate '{coord}'.")
            ok = False
    for var in required_vars:
        if var not in ds.data_vars:
            print(f"ERROR: {label} is missing required variable '{var}'.")
            ok = False
    if not ok:
        raise SystemExit(f"ERROR: {label} failed verification. Exiting.")
    log(f"{label}: dataset verification passed.")


# =====================================================
# HELPER: STANDARDIZE COORD NAMES, SORT LAT, CROP REGION
# =====================================================
def standardize_and_crop(ds, lon_min, lon_max, lat_min, lat_max):
    """Rename common lat/lon aliases, sort latitude ascending, crop to region."""
    rename_map = {}
    if "latitude" in ds.coords:
        rename_map["latitude"] = "lat"
    if "longitude" in ds.coords:
        rename_map["longitude"] = "lon"
    if rename_map:
        ds = ds.rename(rename_map)

    if ds["lat"].values[0] > ds["lat"].values[-1]:
        ds = ds.sortby("lat")

    ds = ds.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
    return ds


# =====================================================
# LOAD SST DATA
# =====================================================
def load_sst_data():
    log("Loading SST dataset ...")
    ds = xr.open_dataset(sst_file)
    verify_dataset(ds, ["time", "lat", "lon"], ["sst"], "SST dataset")
    ds = standardize_and_crop(ds, lon_min, lon_max, lat_min, lat_max)
    ds = ds.sel(time=slice(start_date, end_date))
    return ds["sst"]


# =====================================================
# LOAD WIND DATA AND COMPUTE WIND SPEED
# =====================================================
def load_wind_data():
    log("Loading wind dataset ...")
    ds = xr.open_dataset(wind_file)
    verify_dataset(ds, ["time", "lat", "lon"], ["u10", "v10"], "Wind dataset")
    ds = standardize_and_crop(ds, lon_min, lon_max, lat_min, lat_max)
    ds = ds.sel(time=slice(start_date, end_date))

    log("Computing wind speed from u10, v10 ...")
    wind_speed = np.sqrt(ds["u10"] ** 2 + ds["v10"] ** 2)
    wind_speed.name = "wind_speed"
    return wind_speed


# =====================================================
# LOAD SWELL DATA (MERGE YEARLY FILES, RECONSTRUCT TIME)
# =====================================================
def extract_year_from_filename(filepath):
    """Extract a 4-digit year from a filename."""
    fname = os.path.basename(filepath)
    match = re.search(r"(19|20)\d{2}", fname)
    if match is None:
        raise ValueError(f"Could not extract a year from filename: {fname}")
    return int(match.group(0))


def load_swell_data():
    log("Searching for swell (ERA5) yearly files ...")
    swell_files = sorted(glob.glob(swell_glob_pattern))

    if len(swell_files) == 0:
        raise SystemExit(
            f"ERROR: No swell files found matching pattern '{swell_glob_pattern}'. Exiting."
        )

    log(f"Found {len(swell_files)} swell files. Loading and reconstructing time axis ...")

    yearly_datasets = []

    for filepath in tqdm(swell_files, desc="Loading swell files"):
        try:
            ds_year = xr.open_dataset(filepath)

            # Standardize coordinate names before checking variable
            if "var234" not in ds_year.data_vars:
                print(f"WARNING: 'var234' not found in {filepath}, skipping.")
                ds_year.close()
                continue

            # Rename var234 -> swell_height
            ds_year = ds_year.rename({"var234": "swell_height"})

            # Standardize lat/lon names and crop to study region early (saves memory)
            ds_year = standardize_and_crop(ds_year, lon_min, lon_max, lat_min, lat_max)

            # Reconstruct daily time coordinate from the filename's year
            year = extract_year_from_filename(filepath)
            n_time = ds_year.sizes.get("time", None)

            if n_time is None:
                # If there is no explicit 'time' dimension, try to infer from
                # the first non lat/lon dimension
                non_spatial_dims = [d for d in ds_year["swell_height"].dims if d not in ("lat", "lon")]
                if len(non_spatial_dims) == 0:
                    print(f"WARNING: Could not determine time dimension in {filepath}, skipping.")
                    ds_year.close()
                    continue
                time_dim_name = non_spatial_dims[0]
                n_time = ds_year.sizes[time_dim_name]
                ds_year = ds_year.rename({time_dim_name: "time"})

            new_time = pd.date_range(start=f"{year}-01-01", periods=n_time, freq="D")
            ds_year = ds_year.assign_coords(time=new_time)

            yearly_datasets.append(ds_year["swell_height"])

        except Exception as e:
            print(f"WARNING: Failed to load/process swell file {filepath} -- {e}")
            continue

    if len(yearly_datasets) == 0:
        raise SystemExit("ERROR: No valid swell data could be loaded. Exiting.")

    log("Merging all yearly swell datasets along time ...")
    swell_da = xr.concat(yearly_datasets, dim="time")
    swell_da = swell_da.sortby("time")
    swell_da = swell_da.sel(time=slice(start_date, end_date))

    return swell_da


# =====================================================
# COMPUTE ANNUAL MEAN VALUES
# =====================================================
def compute_annual_mean(da, time_dim="time"):
    """Compute annual mean values (skipping NaNs) for a (time, lat, lon) DataArray."""
    log(f"Computing annual means for '{da.name}' ...")
    annual_da = da.groupby(f"{time_dim}.year").mean(dim=time_dim, skipna=True)
    return annual_da


# =====================================================
# SIGNIFICANCE TEST HELPER (FALLBACK IF pymannkendall MISSING)
# =====================================================
def mann_kendall_pvalue(y):
    """
    Return the two-sided Mann-Kendall trend p-value for a 1D series.
    Uses pymannkendall if available; otherwise falls back to the
    Kendall-tau significance test from scipy.stats.kendalltau, which
    is mathematically equivalent for trend-significance purposes.
    """
    if HAVE_PYMANNKENDALL:
        result = mk.original_test(y)
        return result.p
    else:
        x = np.arange(len(y))
        _, p_value = kendalltau(x, y)
        return p_value


# =====================================================
# COMPUTE SEN'S SLOPE TREND (PER DECADE) + SIGNIFICANCE
# =====================================================
def compute_trend_and_significance(annual_da, var_label):
    """
    Loop over every grid cell of an annual-mean (year, lat, lon) DataArray,
    compute Sen's slope (Theil-Sen estimator) converted to per-decade units,
    and the Mann-Kendall significance (p < 0.05 -> significant).

    Returns:
        trend_per_decade : 2D numpy array (lat, lon)
        significant_mask : 2D boolean numpy array (lat, lon), True where p < 0.05
    """
    years = annual_da["year"].values.astype(np.float64)
    lat_vals = annual_da["lat"].values
    lon_vals = annual_da["lon"].values

    n_lat = len(lat_vals)
    n_lon = len(lon_vals)

    trend_per_decade = np.full((n_lat, n_lon), np.nan, dtype=np.float64)
    significant_mask = np.zeros((n_lat, n_lon), dtype=bool)

    data_values = annual_da.values  # shape: (year, lat, lon)

    log(f"Computing Sen's slope trend and Mann-Kendall significance for '{var_label}' ...")

    total_cells = n_lat * n_lon

    for i in tqdm(range(n_lat), desc=f"{var_label} trend (latitude progress)"):
        for j in range(n_lon):
            y_series = data_values[:, i, j].astype(np.float64)

            # Skip grid cells that are entirely NaN
            if np.all(np.isnan(y_series)):
                continue

            # Remove any NaN years from this cell's series (paired with years)
            valid_mask = ~np.isnan(y_series)
            if np.sum(valid_mask) < 4:
                # Not enough valid annual points for a meaningful trend
                continue

            y_valid = y_series[valid_mask]
            x_valid = years[valid_mask]

            try:
                # Sen's slope (Theil-Sen estimator): slope is per unit x (per year)
                slope, intercept, lo_slope, hi_slope = theilslopes(y_valid, x_valid)

                # Convert from per-year to per-decade
                trend_per_decade[i, j] = slope * 10.0

                # Mann-Kendall significance test
                p_value = mann_kendall_pvalue(y_valid)
                significant_mask[i, j] = p_value < 0.05

            except Exception as e:
                print(f"WARNING: Trend computation failed at lat={lat_vals[i]:.2f}, "
                      f"lon={lon_vals[j]:.2f} for '{var_label}' -- {e}")
                continue

    log(f"Finished trend computation for '{var_label}'.")
    return trend_per_decade, significant_mask, lat_vals, lon_vals


# =====================================================
# PLOTTING HELPER FOR A SINGLE PANEL
# =====================================================
def plot_trend_panel(ax, lon_vals, lat_vals, trend, significant_mask, cmap,
                      panel_title, colorbar_label, fig):
    """Plot one trend panel (filled contour + contour lines + significance stippling)."""

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    # ---------------------------------------------------
    # Determine symmetric contour levels automatically
    # ---------------------------------------------------
    finite_vals = trend[np.isfinite(trend)]
    if finite_vals.size == 0:
        vmax_abs = 1.0
    else:
        vmax_abs = np.nanmax(np.abs(finite_vals))
        if vmax_abs == 0 or not np.isfinite(vmax_abs):
            vmax_abs = 1.0

    n_levels = 25
    levels = np.linspace(-vmax_abs, vmax_abs, n_levels)

    # ---------------------------------------------------
    # Filled contour of trend
    # ---------------------------------------------------
    cf = ax.contourf(
        lon_vals,
        lat_vals,
        trend,
        levels=levels,
        cmap=cmap,
        extend="both",
        antialiased=True,
        transform=ccrs.PlateCarree(),
        zorder=1,
    )

    # ---------------------------------------------------
    # Overlay thin contour lines with labels
    # ---------------------------------------------------
    cs = ax.contour(
        lon_vals,
        lat_vals,
        trend,
        levels=levels[::3],
        colors="black",
        linewidths=0.4,
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2f")

    # ---------------------------------------------------
    # Stippling for statistically significant trend (p < 0.05)
    # ---------------------------------------------------
    lon_grid, lat_grid = np.meshgrid(lon_vals, lat_vals)
    sig_lons = lon_grid[significant_mask]
    sig_lats = lat_grid[significant_mask]

    if sig_lons.size > 0:
        ax.scatter(
            sig_lons,
            sig_lats,
            s=1.5,
            color="black",
            marker=".",
            transform=ccrs.PlateCarree(),
            zorder=3,
        )

    # ---------------------------------------------------
    # Map features
    # ---------------------------------------------------
    ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=4)
    ax.coastlines(resolution="10m", linewidth=1.0, zorder=5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=":", zorder=5)

    # ---------------------------------------------------
    # Gridlines (1 degree spacing, left/bottom labels only)
    # ---------------------------------------------------
    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.5,
        color="gray",
        alpha=0.6,
        linestyle="--",
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xlocator = mpl.ticker.MultipleLocator(1)
    gl.ylocator = mpl.ticker.MultipleLocator(1)
    gl.xlabel_style = {"size": 9}
    gl.ylabel_style = {"size": 9}

    # ---------------------------------------------------
    # Mark Kochi (study) location
    # ---------------------------------------------------
    ax.plot(
        kochi_lon,
        kochi_lat,
        marker="*",
        color="red",
        markersize=18,
        markeredgecolor="black",
        markeredgewidth=1.0,
        transform=ccrs.PlateCarree(),
        zorder=10,
    )

    # ---------------------------------------------------
    # Panel title (bold)
    # ---------------------------------------------------
    ax.set_title(panel_title, fontsize=13, fontweight="bold", fontname="Arial")

    # ---------------------------------------------------
    # Individual horizontal colorbar below the panel
    # ---------------------------------------------------
    cbar = fig.colorbar(
        cf,
        ax=ax,
        orientation="horizontal",
        fraction=0.05,
        pad=0.10,
        aspect=30,
    )
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label(colorbar_label, fontsize=9)


# =====================================================
# MAIN WORKFLOW
# =====================================================
def main():
    # -----------------------------------------------
    # Load raw data
    # -----------------------------------------------
    sst_da = load_sst_data()
    wind_speed_da = load_wind_data()
    swell_da = load_swell_data()

    # -----------------------------------------------
    # Compute annual means
    # -----------------------------------------------
    sst_annual = compute_annual_mean(sst_da)
    wind_annual = compute_annual_mean(wind_speed_da)
    swell_annual = compute_annual_mean(swell_da)

    # -----------------------------------------------
    # Compute Sen's slope trend + Mann-Kendall significance
    # -----------------------------------------------
    sst_trend, sst_sig, sst_lat, sst_lon = compute_trend_and_significance(sst_annual, "SST")
    wind_trend, wind_sig, wind_lat, wind_lon = compute_trend_and_significance(wind_annual, "Wind Speed")
    swell_trend, swell_sig, swell_lat, swell_lon = compute_trend_and_significance(swell_annual, "Swell Height")

    # -----------------------------------------------
    # Build the 1x3 panel figure
    # -----------------------------------------------
    log("Creating figure ...")

    fig, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(18, 6),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )

    fig.suptitle(
        "Long-Term Climate Trends over the\nThangashery\u2013Inayam Coastal Region (1981\u20132025)",
        fontsize=16,
        fontweight="bold",
        fontname="Arial",
        y=1.05,
    )

    plot_trend_panel(
        axes[0], sst_lon, sst_lat, sst_trend, sst_sig,
        cmap="RdBu_r",
        panel_title="(a) Sea Surface Temperature Trend",
        colorbar_label="Trend (\u00b0C decade\u207b\u00b9)",
        fig=fig,
    )

    plot_trend_panel(
        axes[1], wind_lon, wind_lat, wind_trend, wind_sig,
        cmap="PuOr",
        panel_title="(b) Wind Speed Trend",
        colorbar_label="Trend (m s\u207b\u00b9 decade\u207b\u00b9)",
        fig=fig,
    )

    plot_trend_panel(
        axes[2], swell_lon, swell_lat, swell_trend, swell_sig,
        cmap="BrBG",
        panel_title="(c) Significant Swell Height Trend",
        colorbar_label="Trend (m decade\u207b\u00b9)",
        fig=fig,
    )

    plt.subplots_adjust(wspace=0.15)

    # -----------------------------------------------
    # Save figure
    # -----------------------------------------------
    plt.savefig(out_fig_file, dpi=600, bbox_inches="tight")
    plt.close(fig)

    log(f"Figure saved to: {out_fig_file}")
    log("Script completed successfully.")


# =====================================================
# ENTRY POINT
# =====================================================
if __name__ == "__main__":
    main()
