"""
Fig09_Fisheries_Hazard_Index.py

FINAL publication-quality figure for:
"Integrated Assessment of Compound Ocean-Atmospheric Hazards Affecting
Coastal Fisheries Along the Thangashery-Inayam Coast"

Produces ONE integrated composite Fisheries Hazard Index (FHI) map by
combining four normalized, weighted environmental hazard layers:
  - Marine Heatwave Frequency   (weight 0.35)
  - Significant Swell Height    (weight 0.30)
  - Mean Wind Speed             (weight 0.20)
  - Lightning Flash Rate        (weight 0.15)

All layers are interpolated onto the Marine Heatwave Frequency grid before
combination. Output: a single hazard-index map (PNG) and a NetCDF file
containing the composite hazard_index field.
"""

# =====================================================
# IMPORT LIBRARIES
# =====================================================
import os
import re
import glob
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib as mpl
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from tqdm import tqdm

# =====================================================
# FONT / STYLE SETTINGS (publication quality)
# =====================================================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["axes.linewidth"] = 1.0
mpl.rcParams["mathtext.default"] = "regular"

# =====================================================
# FILE PATHS
# =====================================================
mhw_file = "../output/MHW_Frequency_1982_2026.nc"
wind_file = "../data/wind/ERA5_Wind_1980_2026.nc"
swell_glob_pattern = "/Users/kiru/Desktop/christ/work/ERA5_all/*.nc"
lightning_file = "../data/lightning/LISOTD_HRFC_V2.3.2015.nc"

out_fig_file = "../figures/Fig09_Fisheries_Hazard_Index.png"
out_nc_file = "../output/Fisheries_Hazard_Index.nc"

os.makedirs(os.path.dirname(out_fig_file), exist_ok=True)
os.makedirs(os.path.dirname(out_nc_file), exist_ok=True)

# =====================================================
# STUDY REGION AND COMMON PERIOD
# =====================================================
lon_min, lon_max = 74, 79
lat_min, lat_max = 6, 12

start_date = "1981-01-01"
end_date = "2025-12-31"

# Kochi / study location
kochi_lon = 76.27
kochi_lat = 9.97

# =====================================================
# HAZARD WEIGHTS
# =====================================================
WEIGHT_MHW = 0.35
WEIGHT_SWELL = 0.30
WEIGHT_WIND = 0.20
WEIGHT_LIGHTNING = 0.15

# =====================================================
# FISHING PORTS (approximate coordinates)
# =====================================================
fishing_ports = {
    "Kollam": (76.6141, 8.8932),
    "Vizhinjam": (76.9833, 8.3833),
    "Neendakara": (76.5667, 8.9426),
    "Poovar": (77.1000, 8.3167),
    "Colachel": (77.2585, 8.1743),
    "Inayam": (77.2833, 8.1667),
}


# =====================================================
# HELPER: PROGRESS PRINTING
# =====================================================
def log(msg):
    """Print a simple progress message."""
    print(f"[INFO] {msg}")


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
# HELPER: STANDARDIZE COORD NAMES (handles differing lat/lon aliases),
# SORT LAT ASCENDING, CROP TO STUDY REGION
# =====================================================
def standardize_and_crop(ds, lon_min, lon_max, lat_min, lat_max):
    """Rename common lat/lon aliases, sort latitude ascending, crop to region."""
    rename_map = {}
    if "latitude" in ds.coords:
        rename_map["latitude"] = "lat"
    if "longitude" in ds.coords:
        rename_map["longitude"] = "lon"
    if "Latitude" in ds.coords:
        rename_map["Latitude"] = "lat"
    if "Longitude" in ds.coords:
        rename_map["Longitude"] = "lon"
    if rename_map:
        ds = ds.rename(rename_map)

    if ds["lat"].values[0] > ds["lat"].values[-1]:
        ds = ds.sortby("lat")

    ds = ds.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
    return ds


# =====================================================
# LOAD (1) MARINE HEATWAVE FREQUENCY -- DEFINES THE COMMON GRID
# =====================================================
def load_mhw_frequency():
    log("Loading Marine Heatwave Frequency dataset (defines the common grid) ...")
    ds = xr.open_dataset(mhw_file)
    verify_dataset(ds, ["lat", "lon"], ["mhw_frequency"], "MHW Frequency dataset")
    ds = standardize_and_crop(ds, lon_min, lon_max, lat_min, lat_max)
    return ds["mhw_frequency"]


# =====================================================
# LOAD (2) WIND DATA AND COMPUTE CLIMATOLOGICAL MEAN WIND SPEED
# =====================================================
def load_wind_speed_climatology():
    log("Loading wind dataset ...")
    ds = xr.open_dataset(wind_file)
    verify_dataset(ds, ["time", "lat", "lon"], ["u10", "v10"], "Wind dataset")
    ds = standardize_and_crop(ds, lon_min, lon_max, lat_min, lat_max)
    ds = ds.sel(time=slice(start_date, end_date))

    log("Computing wind speed from u10, v10 ...")
    wind_speed = np.sqrt(ds["u10"] ** 2 + ds["v10"] ** 2)

    log("Computing 1981-2025 climatological mean wind speed ...")
    wind_speed_clim = wind_speed.mean(dim="time", skipna=True)
    wind_speed_clim.name = "wind_speed"
    return wind_speed_clim


# =====================================================
# LOAD (3) SWELL DATA (MERGE YEARLY FILES) AND COMPUTE CLIMATOLOGICAL MEAN
# =====================================================
def extract_year_from_filename(filepath):
    """Extract a 4-digit year from a filename."""
    fname = os.path.basename(filepath)
    match = re.search(r"(19|20)\d{2}", fname)
    if match is None:
        raise ValueError(f"Could not extract a year from filename: {fname}")
    return int(match.group(0))


def load_swell_climatology():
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

    log("Computing 1981-2025 climatological mean swell height ...")
    swell_clim = swell_da.mean(dim="time", skipna=True)
    swell_clim.name = "swell_height"
    return swell_clim


# =====================================================
# LOAD (4) LIGHTNING DATA
# =====================================================
def load_lightning_data():
    log("Loading lightning dataset ...")
    ds = xr.open_dataset(lightning_file)

    # Rename Latitude -> lat, Longitude -> lon explicitly, if present
    rename_map = {}
    if "Latitude" in ds.coords:
        rename_map["Latitude"] = "lat"
    if "Longitude" in ds.coords:
        rename_map["Longitude"] = "lon"
    if rename_map:
        ds = ds.rename(rename_map)

    verify_dataset(ds, ["lat", "lon"], ["HRFC_LIS_FR"], "Lightning dataset")
    ds = standardize_and_crop(ds, lon_min, lon_max, lat_min, lat_max)

    da = ds["HRFC_LIS_FR"]

    # Squeeze out any extra non-spatial dimensions (e.g. time/month)
    extra_dims = [d for d in da.dims if d not in ("lat", "lon")]
    if extra_dims:
        da = da.squeeze(dim=extra_dims, drop=True)

    da.name = "lightning_flash_rate"
    return da


# =====================================================
# INTERPOLATE ALL LAYERS ONTO THE MHW (COMMON) GRID
# =====================================================
def interpolate_to_common_grid(da, target_lat, target_lon, label):
    """Interpolate a DataArray onto the common (MHW) lat/lon grid using xarray.interp()."""
    log(f"Interpolating '{label}' onto the common MHW grid ...")
    da_interp = da.interp(lat=target_lat, lon=target_lon, method="linear")
    return da_interp


# =====================================================
# NORMALIZE A DATAARRAY TO [0, 1], SKIPPING NaNs SAFELY
# =====================================================
def normalize_layer(da, label):
    """Min-max normalize a DataArray to the range [0, 1], ignoring NaNs."""
    log(f"Normalizing '{label}' ...")
    x_min = da.min(skipna=True)
    x_max = da.max(skipna=True)

    denom = x_max - x_min
    # Guard against a degenerate (constant) field to avoid divide-by-zero
    denom_safe = xr.where(denom == 0, 1.0, denom)

    da_norm = (da - x_min) / denom_safe
    da_norm = da_norm.where(denom != 0, 0.0)  # constant field -> normalized to 0
    return da_norm


# =====================================================
# PLOTTING HELPER: RISK CLASS ANNOTATION TEXT BOX
# =====================================================
def add_risk_class_legend(ax):
    """Add a text annotation box describing the hazard risk classes."""
    risk_text = (
        "Risk Classes\n"
        "Low: 0.00\u20130.25\n"
        "Moderate: 0.25\u20130.50\n"
        "High: 0.50\u20130.75\n"
        "Very High: 0.75\u20131.00"
    )
    ax.text(
        0.02, 0.02, risk_text,
        transform=ax.transAxes,
        fontsize=8,
        fontname="Arial",
        verticalalignment="bottom",
        horizontalalignment="left",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="black", alpha=0.85),
        zorder=20,
    )


# =====================================================
# PLOTTING HELPER: FISHING PORT MARKERS AND LABELS
# =====================================================
def add_fishing_ports(ax):
    """Plot fishing port locations as blue circles with adjacent labels."""
    for port_name, (port_lon, port_lat) in fishing_ports.items():
        # Only plot ports that fall within the mapped extent
        if not (lon_min <= port_lon <= lon_max and lat_min <= port_lat <= lat_max):
            continue

        ax.plot(
            port_lon, port_lat,
            marker="o",
            markersize=6,
            markerfacecolor="blue",
            markeredgecolor="black",
            markeredgewidth=0.8,
            transform=ccrs.PlateCarree(),
            zorder=15,
        )
        ax.text(
            port_lon + 0.06, port_lat,
            port_name,
            fontsize=8,
            fontname="Arial",
            color="black",
            transform=ccrs.PlateCarree(),
            zorder=15,
            path_effects=None,
        )


# =====================================================
# MAIN WORKFLOW
# =====================================================
def main():
    # -----------------------------------------------
    # Load raw hazard layers
    # -----------------------------------------------
    mhw_freq_da = load_mhw_frequency()
    wind_speed_clim_da = load_wind_speed_climatology()
    swell_clim_da = load_swell_climatology()
    lightning_da = load_lightning_data()

    # -----------------------------------------------
    # Define common grid from the MHW dataset
    # -----------------------------------------------
    common_lat = mhw_freq_da["lat"]
    common_lon = mhw_freq_da["lon"]

    # -----------------------------------------------
    # Interpolate all other layers onto the MHW grid
    # -----------------------------------------------
    wind_speed_on_grid = interpolate_to_common_grid(
        wind_speed_clim_da, common_lat, common_lon, "Wind Speed"
    )
    swell_on_grid = interpolate_to_common_grid(
        swell_clim_da, common_lat, common_lon, "Swell Height"
    )
    lightning_on_grid = interpolate_to_common_grid(
        lightning_da, common_lat, common_lon, "Lightning Flash Rate"
    )

    # -----------------------------------------------
    # Normalize each hazard layer to [0, 1]
    # -----------------------------------------------
    mhw_norm = normalize_layer(mhw_freq_da, "Marine Heatwave Frequency")
    swell_norm = normalize_layer(swell_on_grid, "Swell Height")
    wind_norm = normalize_layer(wind_speed_on_grid, "Wind Speed")
    lightning_norm = normalize_layer(lightning_on_grid, "Lightning Flash Rate")

    # -----------------------------------------------
    # Compute the weighted Fisheries Hazard Index (FHI)
    # -----------------------------------------------
    log("Computing the composite Fisheries Hazard Index (FHI) ...")
    hazard_index = (
        WEIGHT_MHW * mhw_norm
        + WEIGHT_SWELL * swell_norm
        + WEIGHT_WIND * wind_norm
        + WEIGHT_LIGHTNING * lightning_norm
    )
    hazard_index.name = "hazard_index"

    log(f"FHI range: min={float(hazard_index.min(skipna=True)):.3f}, "
        f"max={float(hazard_index.max(skipna=True)):.3f}")

    # -----------------------------------------------
    # Save composite hazard index to NetCDF with metadata
    # -----------------------------------------------
    log("Saving Fisheries Hazard Index to NetCDF ...")
    ds_out = xr.Dataset(
        data_vars={"hazard_index": hazard_index},
        coords={"lat": common_lat, "lon": common_lon},
    )
    ds_out["hazard_index"].attrs["title"] = "Integrated Fisheries Hazard Index"
    ds_out["hazard_index"].attrs["units"] = "dimensionless"
    ds_out["hazard_index"].attrs["description"] = (
        "Composite climate hazard index for coastal fisheries"
    )
    ds_out.attrs["weights"] = (
        f"MHW={WEIGHT_MHW}, Swell={WEIGHT_SWELL}, "
        f"Wind={WEIGHT_WIND}, Lightning={WEIGHT_LIGHTNING}"
    )
    ds_out.to_netcdf(out_nc_file)
    log(f"NetCDF output saved to: {out_nc_file}")

    # -----------------------------------------------
    # Build the final composite map
    # -----------------------------------------------
    log("Creating final composite Fisheries Hazard Index figure ...")

    lon_vals = hazard_index["lon"].values
    lat_vals = hazard_index["lat"].values
    data_vals = hazard_index.values

    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    # -----------------------------------------------
    # Filled contour (25 levels), colormap: turbo (fallback RdYlBu_r reversed)
    # -----------------------------------------------
    try:
        cmap_hazard = plt.get_cmap("turbo")
    except ValueError:
        cmap_hazard = plt.get_cmap("RdYlBu_r")

    n_levels = 25
    vmin = np.nanmin(data_vals)
    vmax = np.nanmax(data_vals)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = 0.0, 1.0
    levels = np.linspace(vmin, vmax, n_levels)

    cf = ax.contourf(
        lon_vals,
        lat_vals,
        data_vals,
        levels=levels,
        cmap=cmap_hazard,
        extend="both",
        antialiased=True,
        transform=ccrs.PlateCarree(),
        zorder=1,
    )

    # -----------------------------------------------
    # Overlay black contour lines with labels
    # -----------------------------------------------
    cs = ax.contour(
        lon_vals,
        lat_vals,
        data_vals,
        levels=levels[::2],
        colors="black",
        linewidths=0.4,
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2f")

    # -----------------------------------------------
    # Coastline / land / ocean / borders
    # -----------------------------------------------
    ax.add_feature(cfeature.OCEAN, facecolor="white", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=3)
    ax.coastlines(resolution="10m", linewidth=1.0, zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.6, linestyle=":", zorder=4)

    # -----------------------------------------------
    # Gridlines
    # -----------------------------------------------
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

    # -----------------------------------------------
    # Fishing ports
    # -----------------------------------------------
    add_fishing_ports(ax)

    # -----------------------------------------------
    # Study location (Kochi)
    # -----------------------------------------------
    ax.plot(
        kochi_lon,
        kochi_lat,
        marker="*",
        color="red",
        markersize=20,
        markeredgecolor="black",
        markeredgewidth=1.0,
        transform=ccrs.PlateCarree(),
        zorder=16,
    )

    # -----------------------------------------------
    # Risk class legend
    # -----------------------------------------------
    add_risk_class_legend(ax)

    # -----------------------------------------------
    # Title
    # -----------------------------------------------
    ax.set_title(
        "Integrated Fisheries Climate Hazard Index\nThangashery\u2013Inayam Coast",
        fontsize=15,
        fontweight="bold",
        fontname="Arial",
    )

    # -----------------------------------------------
    # Horizontal colorbar
    # -----------------------------------------------
    cbar = fig.colorbar(
        cf,
        ax=ax,
        orientation="horizontal",
        fraction=0.05,
        pad=0.08,
        aspect=40,
    )
    cbar.ax.tick_params(labelsize=9)
    cbar.set_label("Integrated Fisheries Hazard Index", fontsize=11)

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
