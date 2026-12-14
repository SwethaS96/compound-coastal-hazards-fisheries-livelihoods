"""
Fig09_CompositeHazardIndex.py

Publication-quality Composite Ocean-Atmospheric Hazard Index (HI) map for the
Thangashery-Inayam coast, combining four equally-weighted, normalized hazard
layers on a common (Marine Heatwave) grid:
  - Marine Heatwave Frequency
  - Mean Wind Speed
  - Mean Significant Swell Height
  - Lightning Flash Rate

HI = (MHW_norm + Wind_norm + Swell_norm + Lightning_norm) / 4

NOTE ON DATA GAPS: the saved NetCDF (Composite_Hazard_Index.nc) always contains
the TRUE composite index, including NaN where any input layer had no valid data
(e.g. sparse/partial spatial coverage in the source MHW or lightning grids).
For the map only, a full 2D nearest-neighbour fill (scipy.ndimage distance
transform) is applied to a plotting COPY of the field so there are no white
data gaps over the ocean. Land is drawn on top of the filled field at a higher
zorder, so the true coastline is preserved and no land pixels are shown as
ocean data.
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
from scipy import ndimage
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

out_fig_file = "../figures/Fig09_CompositeHazardIndex.png"
out_nc_file = "../output/Composite_Hazard_Index.nc"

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
# FISHING PORTS (approximate coordinates + manual label offsets
# to avoid overlapping text for closely-spaced ports)
# =====================================================
fishing_ports = {
    "Kollam": {"lon": 76.6141, "lat": 8.8932, "dx": 0.08, "dy": 0.10},
    "Neendakara": {"lon": 76.5667, "lat": 8.9426, "dx": 0.08, "dy": -0.10},
    "Vizhinjam": {"lon": 76.9833, "lat": 8.3833, "dx": 0.08, "dy": 0.10},
    "Poovar": {"lon": 77.1000, "lat": 8.3167, "dx": 0.08, "dy": -0.02},
    "Colachel": {"lon": 77.2585, "lat": 8.1743, "dx": 0.08, "dy": 0.09},
    "Inayam": {"lon": 77.2833, "lat": 8.1667, "dx": 0.08, "dy": -0.11},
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
# LOAD MARINE HEATWAVE FREQUENCY -- DEFINES THE MASTER GRID
# =====================================================
def load_mhw_frequency():
    log("Loading Marine Heatwave Frequency dataset (master grid) ...")
    ds = xr.open_dataset(mhw_file)
    verify_dataset(ds, ["lat", "lon"], ["mhw_frequency"], "MHW Frequency dataset")
    ds = standardize_and_crop(ds, lon_min, lon_max, lat_min, lat_max)
    return ds["mhw_frequency"]


# =====================================================
# LOAD WIND DATA AND COMPUTE CLIMATOLOGICAL MEAN WIND SPEED
# =====================================================
def load_wind_speed_climatology():
    log("Loading wind dataset ...")
    ds = xr.open_dataset(wind_file)
    verify_dataset(ds, ["time", "lat", "lon"], ["u10", "v10"], "Wind dataset")
    ds = standardize_and_crop(ds, lon_min, lon_max, lat_min, lat_max)
    ds = ds.sel(time=slice(start_date, end_date))

    log("Computing wind speed from u10, v10 (vectorized) ...")
    wind_speed = np.sqrt(ds["u10"] ** 2 + ds["v10"] ** 2)

    log("Computing wind speed climatological mean ...")
    wind_speed_clim = wind_speed.mean(dim="time", skipna=True)
    wind_speed_clim.name = "wind_speed"
    return wind_speed_clim


# =====================================================
# LOAD SWELL DATA (MERGE YEARLY FILES) AND COMPUTE CLIMATOLOGICAL MEAN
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

    log("Computing swell height climatological mean ...")
    swell_clim = swell_da.mean(dim="time", skipna=True)
    swell_clim.name = "swell_height"
    return swell_clim


# =====================================================
# LOAD LIGHTNING DATA
# =====================================================
def load_lightning_data():
    log("Loading lightning dataset ...")
    ds = xr.open_dataset(lightning_file)

    # Explicit rename: Latitude -> lat, Longitude -> lon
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
# INTERPOLATE A LAYER ONTO THE MASTER (MHW) GRID
# =====================================================
def interpolate_to_master_grid(da, target_lat, target_lon, label):
    """Interpolate a DataArray onto the master MHW lat/lon grid using linear interpolation."""
    log(f"Interpolating '{label}' onto the master MHW grid (xarray.interp, linear) ...")
    da_interp = da.interp(lat=target_lat, lon=target_lon, method="linear")
    return da_interp


# =====================================================
# NORMALIZE A DATAARRAY TO [0, 1], SKIPPING NaNs SAFELY (VECTORIZED)
# =====================================================
def normalize_layer(da, label):
    """Min-max normalize a DataArray to the range [0, 1], ignoring NaNs, fully vectorized."""
    log(f"Normalizing '{label}' (vectorized, skipna=True) ...")
    x_min = da.min(skipna=True)
    x_max = da.max(skipna=True)

    denom = x_max - x_min
    # Guard against a degenerate (constant) field to avoid divide-by-zero
    denom_safe = xr.where(denom == 0, 1.0, denom)

    da_norm = (da - x_min) / denom_safe
    da_norm = da_norm.where(denom != 0, 0.0)  # constant field -> normalized to 0
    return da_norm


# =====================================================
# FULL 2D NEAREST-NEIGHBOUR GAP FILL (FOR VISUALIZATION ONLY)
# -----------------------------------------------------
# This eliminates ALL white ocean gaps in the plotted field, regardless of
# their cause (coastal masking, partial spatial coverage of a source
# dataset, or interpolation edge effects). For every NaN cell, the nearest
# valid value in true 2D grid-index distance is copied in. This is applied
# ONLY to a plotting copy -- the composite index saved to NetCDF, and every
# intermediate normalized layer used in the true HI calculation, are left
# completely untouched.
# =====================================================
def fill_nan_nearest_2d(data_2d):
    """Fill NaNs in a 2D numpy array using nearest-neighbour values (Euclidean)."""
    data = np.asarray(data_2d, dtype=np.float64)
    mask = np.isnan(data)

    if not np.any(mask):
        return data
    if np.all(mask):
        return data

    nearest_idx = ndimage.distance_transform_edt(
        mask,
        return_distances=False,
        return_indices=True,
    )
    filled = data[tuple(nearest_idx)]
    return filled


# =====================================================
# PLOTTING HELPER: FISHING PORT MARKERS
# =====================================================
def add_fishing_ports(ax):
    """Plot fishing port locations as blue circles, with offset labels to avoid overlap."""
    for port_name, info in fishing_ports.items():
        port_lon = info["lon"]
        port_lat = info["lat"]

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
            port_lon + info["dx"], port_lat + info["dy"],
            port_name,
            fontsize=8,
            fontname="Arial",
            color="black",
            transform=ccrs.PlateCarree(),
            zorder=15,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.6),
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
    # Define the master grid from the MHW dataset
    # -----------------------------------------------
    master_lat = mhw_freq_da["lat"]
    master_lon = mhw_freq_da["lon"]

    # -----------------------------------------------
    # Interpolate Wind, Swell, Lightning onto the master (MHW) grid
    # NOTE: grids are NOT merged directly -- each layer is
    # individually interpolated with xarray.interp(method="linear")
    # -----------------------------------------------
    wind_on_grid = interpolate_to_master_grid(
        wind_speed_clim_da, master_lat, master_lon, "Wind Speed"
    )
    swell_on_grid = interpolate_to_master_grid(
        swell_clim_da, master_lat, master_lon, "Swell Height"
    )
    lightning_on_grid = interpolate_to_master_grid(
        lightning_da, master_lat, master_lon, "Lightning Flash Rate"
    )

    # -----------------------------------------------
    # Normalize each hazard layer independently (interpolate BEFORE normalize)
    # -----------------------------------------------
    mhw_norm = normalize_layer(mhw_freq_da, "Marine Heatwave Frequency")
    wind_norm = normalize_layer(wind_on_grid, "Wind Speed")
    swell_norm = normalize_layer(swell_on_grid, "Swell Height")
    lightning_norm = normalize_layer(lightning_on_grid, "Lightning Flash Rate")

    # -----------------------------------------------
    # Compute the equal-weighted Composite Hazard Index (vectorized, no loops)
    # This is the TRUE index and may still contain NaN where an input layer
    # had no valid data -- these NaNs are preserved exactly in the NetCDF.
    # -----------------------------------------------
    log("Computing the composite Ocean-Atmospheric Hazard Index (HI) ...")
    hazard_index = (mhw_norm + wind_norm + swell_norm + lightning_norm) / 4.0
    hazard_index.name = "hazard_index"

    log(f"HI range (true data): min={float(hazard_index.min(skipna=True)):.3f}, "
        f"max={float(hazard_index.max(skipna=True)):.3f}")

    n_valid = int(np.sum(~np.isnan(hazard_index.values)))
    n_total = hazard_index.size
    log(f"Valid HI grid cells: {n_valid} / {n_total} "
        f"({100.0 * n_valid / n_total:.1f}% coverage before visualization fill)")

    # -----------------------------------------------
    # Save the TRUE composite hazard index to NetCDF with metadata
    # (NaNs preserved -- no gap filling applied to saved data)
    # -----------------------------------------------
    log("Saving Composite Hazard Index to NetCDF ...")
    ds_out = xr.Dataset(
        data_vars={"hazard_index": hazard_index},
        coords={"lat": master_lat, "lon": master_lon},
    )
    ds_out["hazard_index"].attrs["title"] = "Composite Ocean-Atmospheric Hazard Index"
    ds_out["hazard_index"].attrs["units"] = "dimensionless"
    ds_out["hazard_index"].attrs["description"] = (
        "Equal-weighted composite of normalized Marine Heatwave Frequency, "
        "Wind Speed, Swell Height, and Lightning Flash Rate"
    )
    ds_out.attrs["weights"] = "MHW=0.25, Wind=0.25, Swell=0.25, Lightning=0.25"
    ds_out.to_netcdf(out_nc_file)
    log(f"NetCDF output saved to: {out_nc_file}")

    # -----------------------------------------------
    # Build a gap-filled COPY of the index for plotting only
    # (2D nearest-neighbour fill closes all white data gaps)
    # -----------------------------------------------
    log("Filling data gaps in a plotting copy of the HI field (visualization only) ...")
    lon_vals = hazard_index["lon"].values
    lat_vals = hazard_index["lat"].values
    hi_values_plot = fill_nan_nearest_2d(hazard_index.values)

    # -----------------------------------------------
    # Build the final composite map
    # -----------------------------------------------
    log("Creating final Composite Hazard Index figure ...")

    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    cmap_hazard = plt.get_cmap("turbo")

    # -----------------------------------------------
    # Filled contour: fixed levels 0 to 1 in 41 steps
    # -----------------------------------------------
    levels_fill = np.linspace(0, 1, 41)

    cf = ax.contourf(
        lon_vals,
        lat_vals,
        hi_values_plot,
        levels=levels_fill,
        cmap=cmap_hazard,
        extend="both",
        antialiased=True,
        transform=ccrs.PlateCarree(),
        zorder=1,
    )

    # -----------------------------------------------
    # Overlay contour lines every 0.1, with labels
    # -----------------------------------------------
    levels_lines = np.arange(0, 1.0001, 0.1)

    cs = ax.contour(
        lon_vals,
        lat_vals,
        hi_values_plot,
        levels=levels_lines,
        colors="black",
        linewidths=0.5,
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f")

    # -----------------------------------------------
    # Coastline / land / ocean (LAND drawn ABOVE the filled contour
    # so any nearest-neighbour-filled values that fall on land are
    # visually masked -- true coastline is fully preserved)
    # -----------------------------------------------
    ax.add_feature(cfeature.OCEAN, facecolor="white", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=3)
    ax.coastlines(resolution="10m", linewidth=1.0, zorder=4)

    # -----------------------------------------------
    # Gridlines (bottom and left labels only)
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
    # Study location (Kochi) -- drawn last, highest zorder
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
    # Title
    # -----------------------------------------------
    ax.set_title(
        "Composite Ocean\u2013Atmospheric Hazard Index\nAlong the Thangashery\u2013Inayam Coast",
        fontsize=15,
        fontweight="bold",
        fontname="Arial",
    )

    # -----------------------------------------------
    # Horizontal colorbar, fixed range 0-1
    # -----------------------------------------------
    cbar = fig.colorbar(
        cf,
        ax=ax,
        orientation="horizontal",
        fraction=0.05,
        pad=0.08,
        aspect=40,
        ticks=np.linspace(0, 1, 11),
    )
    cbar.ax.tick_params(labelsize=9)
    cbar.set_label("Composite Ocean\u2013Atmospheric Hazard Index", fontsize=11)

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
