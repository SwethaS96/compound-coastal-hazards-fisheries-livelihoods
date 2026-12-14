"""
Fig10_Lightning.py

Publication-quality figure: Spatial Distribution of Lightning Flash Rate
(LIS/OTD HRFC v2.3), cropped to the Thangashery-Inayam study region.

Input:
  /Users/kiru/Desktop/christ/work/fishespaper/data/lightning/LISOTD_HRFC_V2.3.2015.nc
  Variable: HRFC_COM_FR
  Coordinates: Latitude, Longitude
"""

# =====================================================
# IMPORT LIBRARIES
# =====================================================
import sys
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib as mpl
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Try to use cmocean colormap; fall back to Spectral_r if unavailable
try:
    import cmocean
    cmap_lightning = cmocean.cm.amp
except ImportError:
    cmap_lightning = "Spectral_r"

# =====================================================
# FONT / STYLE SETTINGS (publication quality)
# =====================================================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["axes.linewidth"] = 1.0
mpl.rcParams["mathtext.default"] = "regular"

# =====================================================
# FILE PATHS
# =====================================================
lightning_file = "/Users/kiru/Desktop/christ/work/fishespaper/data/lightning/LISOTD_HRFC_V2.3.2015.nc"
out_fig_file = "../figures/Fig10_Lightning.png"

# =====================================================
# STUDY REGION
# =====================================================
lon_min, lon_max = 74, 79
lat_min, lat_max = 6, 12

# Kochi location
kochi_lon = 76.27
kochi_lat = 9.97

# =====================================================
# LOAD LIGHTNING DATA
# =====================================================
print("Loading lightning dataset ...")
ds_lightning = xr.open_dataset(lightning_file)

# =====================================================
# VERIFY REQUIRED VARIABLES / COORDINATES EXIST
# =====================================================
required_coords = ["Latitude", "Longitude"]
required_vars = ["HRFC_COM_FR"]

data_ok = True
for coord in required_coords:
    if coord not in ds_lightning.coords and coord not in ds_lightning.dims:
        print(f"ERROR: Lightning dataset is missing required coordinate '{coord}'.")
        data_ok = False

for var in required_vars:
    if var not in ds_lightning.data_vars:
        print(f"ERROR: Lightning dataset is missing required variable '{var}'.")
        data_ok = False

if not data_ok:
    print("ERROR: Required variables/coordinates missing. Exiting.")
    sys.exit(1)

print("Dataset verification passed.")

# =====================================================
# RENAME COORDINATES TO STANDARD lat/lon
# =====================================================
ds_lightning = ds_lightning.rename({"Latitude": "lat", "Longitude": "lon"})

# =====================================================
# ENSURE LATITUDE IS ASCENDING (ROBUST TO DESCENDING LAT)
# =====================================================
if ds_lightning["lat"].values[0] > ds_lightning["lat"].values[-1]:
    ds_lightning = ds_lightning.sortby("lat")

# =====================================================
# CROP TO STUDY REGION
# =====================================================
ds_lightning = ds_lightning.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))

da_lightning = ds_lightning["HRFC_COM_FR"]

# If a time or other extra dimension exists, squeeze it out
extra_dims = [d for d in da_lightning.dims if d not in ("lat", "lon")]
if extra_dims:
    da_lightning = da_lightning.squeeze(dim=extra_dims, drop=True)

lon_vals = da_lightning["lon"].values
lat_vals = da_lightning["lat"].values
data_vals = da_lightning.values.astype(np.float64)

# =====================================================
# DETERMINE CONTOUR LEVELS AUTOMATICALLY FROM DATA
# =====================================================
vmin = np.nanmin(data_vals)
vmax = np.nanmax(data_vals)
if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
    vmin, vmax = 0.0, 1.0

n_levels = 25
levels = np.linspace(vmin, vmax, n_levels)

# =====================================================
# CREATE FIGURE
# =====================================================
print("Creating figure ...")

fig = plt.figure(figsize=(9, 8))
ax = plt.axes(projection=ccrs.PlateCarree())

ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

# -----------------------------------------------------
# Filled contour of lightning flash rate
# -----------------------------------------------------
cf = ax.contourf(
    lon_vals,
    lat_vals,
    data_vals,
    levels=levels,
    cmap=cmap_lightning,
    extend="both",
    antialiased=True,
    transform=ccrs.PlateCarree(),
    zorder=1,
)

# -----------------------------------------------------
# Overlay thin contour lines
# -----------------------------------------------------
cs = ax.contour(
    lon_vals,
    lat_vals,
    data_vals,
    levels=levels,
    colors="black",
    linewidths=0.3,
    transform=ccrs.PlateCarree(),
    zorder=2,
)

# =====================================================
# MAP FEATURES
# =====================================================
ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=3)
ax.coastlines(resolution="10m", linewidth=1.0, zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=":", zorder=4)

# -----------------------------------------------------
# Gridlines (1 degree spacing, left/bottom labels only)
# -----------------------------------------------------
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

# =====================================================
# MARK STUDY LOCATION (Kochi)
# =====================================================
ax.plot(
    kochi_lon,
    kochi_lat,
    marker="*",
    color="red",
    markersize=20,
    markeredgecolor="black",
    markeredgewidth=1.0,
    transform=ccrs.PlateCarree(),
    zorder=10,
)

# =====================================================
# TITLE
# =====================================================
ax.set_title(
    "Spatial Distribution of Lightning Flash Rate\n(LIS/OTD HRFC v2.3)",
    fontsize=14,
    fontweight="bold",
    fontname="Arial",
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
cbar.ax.tick_params(labelsize=9)
cbar.set_label("Lightning Flash Rate (flashes km\u207b\u00b2 yr\u207b\u00b9)", fontsize=11)

# =====================================================
# SAVE FIGURE
# =====================================================
plt.savefig(out_fig_file, dpi=600, bbox_inches="tight")
plt.close(fig)

print(f"Figure saved to: {out_fig_file}")
print("Script completed successfully.")
