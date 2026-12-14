"""
Fig08_MHW_MeanIntensity.py

Figure 8: Spatial Distribution of Mean Marine Heatwave (MHW) Intensity (degree C)
Based on the Hobday et al. (2016) marine heatwave definition, using the
marineHeatWaves.py module (mhw.detect()).

Region: Lon 74-79E, Lat 6-12N
Climatology period: 1983-2012
Analysis period: full available record (labelled 1982-2026 per project convention)
"""

# =====================================================
# IMPORT LIBRARIES
# =====================================================
import os
import sys
import time
import datetime
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from tqdm import tqdm

# Import the marine heatwave detection module (must sit alongside this script)
import marineHeatWaves as mhw

# =====================================================
# FILE PATHS
# =====================================================
sst_file = "/Users/kiru/Desktop/christ/work/fishespaper/data/oisst/OISST_1981_2026.nc"
out_nc_file = "../output/MHW_MeanIntensity_1982_2026.nc"
out_fig_file = "../figures/Fig08_MHW_MeanIntensity.png"

# Make sure output directories exist
os.makedirs(os.path.dirname(out_nc_file), exist_ok=True)
os.makedirs(os.path.dirname(out_fig_file), exist_ok=True)

# =====================================================
# STUDY REGION
# =====================================================
lon_min, lon_max = 74, 79
lat_min, lat_max = 6, 12

# Kochi location
kochi_lon = 76.27
kochi_lat = 9.97

# =====================================================
# CLIMATOLOGY PERIOD (used by mhw.detect())
# =====================================================
clim_start_year = 1983
clim_end_year = 2012

# =====================================================
# LOAD SST DATA
# =====================================================
print("Loading SST dataset ...")
ds_sst = xr.open_dataset(sst_file)

# -----------------------------------------------------
# Verify required coordinates / variables exist
# -----------------------------------------------------
required_coords = ["time", "lat", "lon"]
required_vars = ["sst"]

data_ok = True
for coord in required_coords:
    if coord not in ds_sst.coords and coord not in ds_sst.dims:
        print(f"ERROR: SST dataset is missing required coordinate '{coord}'.")
        data_ok = False

for var in required_vars:
    if var not in ds_sst.data_vars:
        print(f"ERROR: SST dataset is missing required variable '{var}'.")
        data_ok = False

if not data_ok:
    print("ERROR: Required variables/coordinates missing. Exiting.")
    sys.exit(1)

print("Dataset verification passed.")

# -----------------------------------------------------
# Ensure latitude is ascending (robust to descending order)
# -----------------------------------------------------
if ds_sst["lat"].values[0] > ds_sst["lat"].values[-1]:
    ds_sst = ds_sst.sortby("lat")

# -----------------------------------------------------
# Crop to study region
# -----------------------------------------------------
ds_sst = ds_sst.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))

sst = ds_sst["sst"]

lat_vals = ds_sst["lat"].values
lon_vals = ds_sst["lon"].values
time_vals = ds_sst["time"].values

n_lat = len(lat_vals)
n_lon = len(lon_vals)

print(f"Grid size: {n_lat} latitudes x {n_lon} longitudes = {n_lat * n_lon} grid cells")

# =====================================================
# CONVERT TIME COORDINATE TO ORDINAL DATES
# (marineHeatWaves.detect() expects a numpy array of
#  Python date.toordinal() integers)
# =====================================================
print("Converting time coordinate to ordinal dates ...")

# Convert xarray time (datetime64) to Python datetime, then to ordinal
time_pd = ds_sst.indexes["time"].to_pydatetime()
t_ordinal = np.array([d.toordinal() for d in time_pd])

# Number of years spanned by the analysed record (kept for consistency / metadata)
start_year = time_pd[0].year
end_year = time_pd[-1].year
n_years = end_year - start_year + 1

print(f"Time range: {time_pd[0].date()} to {time_pd[-1].date()}  ({n_years} years)")

# Climatology period bounds, required by mhw.detect() as (start_year, end_year)
clim_period = [clim_start_year, clim_end_year]

# =====================================================
# LOAD SST VALUES INTO MEMORY (faster looping)
# =====================================================
print("Loading SST values into memory ...")
sst_values = sst.values  # shape: (time, lat, lon)

# =====================================================
# PREPARE OUTPUT ARRAY
# =====================================================
mhw_mean_intensity = np.full((n_lat, n_lon), np.nan, dtype=np.float64)

# =====================================================
# LOOP OVER EVERY GRID CELL AND DETECT MARINE HEATWAVES
# =====================================================
total_cells = n_lat * n_lon
processed_cells = 0
start_time = time.time()

print("Starting marine heatwave detection loop ...")

# Outer loop over latitude, with tqdm progress bar
for i in tqdm(range(n_lat), desc="Latitude progress"):

    # Print current latitude and remaining grid cells / estimated completion
    remaining_cells = total_cells - processed_cells
    elapsed = time.time() - start_time
    if processed_cells > 0:
        rate = processed_cells / elapsed  # cells per second
        eta_seconds = remaining_cells / rate if rate > 0 else np.nan
        eta_str = str(datetime.timedelta(seconds=int(eta_seconds))) if not np.isnan(eta_seconds) else "N/A"
    else:
        eta_str = "N/A"

    print(
        f"Latitude {i + 1}/{n_lat} ({lat_vals[i]:.2f} deg N) | "
        f"Remaining cells: {remaining_cells} | "
        f"Estimated time remaining: {eta_str}"
    )

    # Inner loop over longitude
    for j in range(n_lon):

        processed_cells += 1

        # Extract the daily SST time series for this grid cell
        sst_ts = sst_values[:, i, j].astype(np.float64)

        # -----------------------------------------------
        # Skip grid cells containing only NaN values
        # (e.g. land points masked in the SST dataset)
        # -----------------------------------------------
        if np.all(np.isnan(sst_ts)):
            continue

        # -----------------------------------------------
        # Run marine heatwave detection, catching exceptions
        # so a single problematic grid cell does not stop
        # the entire program
        # -----------------------------------------------
        try:
            mhw_result, clim_result = mhw.detect(
                t_ordinal,
                sst_ts,
                climatologyPeriod=clim_period,
            )

            # Only compute mean intensity if events were detected
            if mhw_result["n_events"] > 0:
                mean_intensity = np.mean(mhw_result["intensity_mean"])
                mhw_mean_intensity[i, j] = mean_intensity
            else:
                mhw_mean_intensity[i, j] = np.nan

        except Exception as e:
            # Log the error and continue with the next grid cell
            print(f"WARNING: MHW detection failed at lat={lat_vals[i]:.2f}, "
                  f"lon={lon_vals[j]:.2f} -- {e}")
            continue

total_elapsed = time.time() - start_time
print(f"Marine heatwave detection loop complete. Total time: "
      f"{str(datetime.timedelta(seconds=int(total_elapsed)))}")

# =====================================================
# SAVE SPATIAL MHW MEAN INTENSITY RESULT TO NETCDF
# =====================================================
print("Saving MHW mean intensity results to NetCDF ...")

ds_out = xr.Dataset(
    data_vars={
        "mhw_mean_intensity": (("lat", "lon"), mhw_mean_intensity),
    },
    coords={
        "lat": lat_vals,
        "lon": lon_vals,
    },
    attrs={
        "description": "Mean marine heatwave intensity (degree_C) based on Hobday et al. (2016)",
        "climatology_period": f"{clim_start_year}-{clim_end_year}",
        "analysis_period": f"{time_pd[0].date()} to {time_pd[-1].date()}",
        "source": sst_file,
    },
)

ds_out["mhw_mean_intensity"].attrs["units"] = "degree_C"
ds_out["mhw_mean_intensity"].attrs["long_name"] = "Mean Marine Heatwave Intensity"

ds_out.to_netcdf(out_nc_file)
print(f"NetCDF output saved to: {out_nc_file}")

# =====================================================
# PLOT SETTINGS
# =====================================================
# Filled contour levels determined automatically from the data range
levels = np.linspace(
    np.nanmin(mhw_mean_intensity),
    np.nanmax(mhw_mean_intensity),
    21
)
cmap = "Spectral_r"

# Contour line levels: every 0.2 degree C across the same data range
contour_line_levels = np.arange(
    np.nanmin(mhw_mean_intensity),
    np.nanmax(mhw_mean_intensity) + 0.2,
    0.2
)

# =====================================================
# CREATE FIGURE
# =====================================================
print("Creating figure ...")

fig = plt.figure(figsize=(9, 8))
ax = plt.axes(projection=ccrs.PlateCarree())

ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

# -----------------------------------------------------
# Filled contour of MHW mean intensity
# -----------------------------------------------------
cf = ax.contourf(
    lon_vals,
    lat_vals,
    mhw_mean_intensity,
    levels=levels,
    cmap=cmap,
    extend="both",
    transform=ccrs.PlateCarree(),
)

# -----------------------------------------------------
# Overlay contour lines with labels (every 0.2 degree C)
# -----------------------------------------------------
cs = ax.contour(
    lon_vals,
    lat_vals,
    mhw_mean_intensity,
    levels=contour_line_levels,
    colors="black",
    linewidths=0.5,
    transform=ccrs.PlateCarree(),
)
ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f")

# -----------------------------------------------------
# Map features
# -----------------------------------------------------
ax.coastlines(resolution="10m", linewidth=1)
ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=2)

gl = ax.gridlines(
    draw_labels=True,
    linewidth=0.5,
    color="gray",
    alpha=0.5,
    linestyle="--",
)
gl.top_labels = False
gl.right_labels = False

# -----------------------------------------------------
# Mark Kochi location
# -----------------------------------------------------
ax.plot(
    kochi_lon,
    kochi_lat,
    marker="*",
    color="red",
    markersize=20,
    markeredgecolor="black",
    transform=ccrs.PlateCarree(),
    zorder=5,
)

# -----------------------------------------------------
# Title
# -----------------------------------------------------
ax.set_title(
    "Spatial Distribution of Mean Marine Heatwave Intensity\n(1982\u20132026)",
    fontsize=14,
    fontweight="bold",
)

# =====================================================
# COLORBAR (horizontal)
# =====================================================
cbar = fig.colorbar(
    cf,
    ax=ax,
    orientation="horizontal",
    fraction=0.05,
    pad=0.08,
    aspect=40,
)
cbar.set_label("Mean Marine Heatwave Intensity (\u00b0C)", fontsize=12)

# =====================================================
# SAVE FIGURE
# =====================================================
plt.savefig(out_fig_file, dpi=600, bbox_inches="tight")
plt.close(fig)

print(f"Figure saved to: {out_fig_file}")
print("Script completed successfully.")
