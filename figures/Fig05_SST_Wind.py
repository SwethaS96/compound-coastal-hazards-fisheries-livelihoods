"""
Fig05_SST_Wind.py

Figure 5: Seasonal Mean Sea Surface Temperature (SST) with 10 m Surface Wind vectors
Panels: MAM, JJAS, OND
Region: Lon 70-80E, Lat 5-15N
Period: 1981-01-01 to 2025-12-31
"""

# =====================================================
# IMPORT LIBRARIES
# =====================================================
import sys
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# =====================================================
# FILE PATHS
# =====================================================
sst_file = "/Users/kiru/Desktop/christ/work/fishespaper/data/oisst/OISST_1981_2026.nc"
wind_file = "/Users/kiru/Desktop/christ/work/fishespaper/data/wind/ERA5_Wind_1980_2026.nc"
out_file = "../figures/Fig05_SST_Wind.png"

# =====================================================
# STUDY REGION AND COMMON PERIOD
# =====================================================
lon_min, lon_max = 70, 80
lat_min, lat_max = 5, 15

start_date = "1981-01-01"
end_date = "2025-12-31"

# Kochi location
kochi_lon = 76.27
kochi_lat = 9.97

# =====================================================
# LOAD SST DATA
# =====================================================
ds_sst = xr.open_dataset(sst_file)

# =====================================================
# LOAD WIND DATA
# (Wind dataset already uses lat/lon -- NO renaming needed)
# =====================================================
ds_wind = xr.open_dataset(wind_file)

# =====================================================
# VERIFY REQUIRED VARIABLES / COORDINATES EXIST
# =====================================================
sst_required_coords = ["time", "lat", "lon"]
sst_required_vars = ["sst"]

wind_required_coords = ["time", "lat", "lon"]
wind_required_vars = ["u10", "v10"]

sst_ok = True
wind_ok = True

for coord in sst_required_coords:
    if coord not in ds_sst.coords and coord not in ds_sst.dims:
        print(f"ERROR: SST dataset is missing required coordinate '{coord}'.")
        sst_ok = False

for var in sst_required_vars:
    if var not in ds_sst.data_vars:
        print(f"ERROR: SST dataset is missing required variable '{var}'.")
        sst_ok = False

for coord in wind_required_coords:
    if coord not in ds_wind.coords and coord not in ds_wind.dims:
        print(f"ERROR: Wind dataset is missing required coordinate '{coord}'.")
        wind_ok = False

for var in wind_required_vars:
    if var not in ds_wind.data_vars:
        print(f"ERROR: Wind dataset is missing required variable '{var}'.")
        wind_ok = False

if not (sst_ok and wind_ok):
    print("ERROR: One or more required variables/coordinates are missing. Exiting.")
    sys.exit(1)

print("Dataset verification passed: all required variables and coordinates are present.")

# =====================================================
# SELECT COMMON TIME PERIOD
# =====================================================
ds_sst = ds_sst.sel(time=slice(start_date, end_date))
ds_wind = ds_wind.sel(time=slice(start_date, end_date))

# =====================================================
# ENSURE LATITUDE IS ASCENDING (ROBUST TO DESCENDING LAT)
# =====================================================
if ds_sst["lat"].values[0] > ds_sst["lat"].values[-1]:
    ds_sst = ds_sst.sortby("lat")

if ds_wind["lat"].values[0] > ds_wind["lat"].values[-1]:
    ds_wind = ds_wind.sortby("lat")

# =====================================================
# CROP TO STUDY REGION
# =====================================================
ds_sst = ds_sst.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
ds_wind = ds_wind.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))

sst = ds_sst["sst"]
u10 = ds_wind["u10"]
v10 = ds_wind["v10"]

# =====================================================
# DEFINE SEASON GROUPS
# =====================================================
season_months = {
    "MAM": [3, 4, 5],
    "JJAS": [6, 7, 8, 9],
    "OND": [10, 11, 12],
}

# =====================================================
# COMPUTE SEASONAL CLIMATOLOGICAL MEANS
# =====================================================
sst_seasonal = {}
u_seasonal = {}
v_seasonal = {}

for season_name, months in season_months.items():
    sst_seasonal[season_name] = sst.sel(
        time=sst["time.month"].isin(months)
    ).mean(dim="time")

    u_seasonal[season_name] = u10.sel(
        time=u10["time.month"].isin(months)
    ).mean(dim="time")

    v_seasonal[season_name] = v10.sel(
        time=v10["time.month"].isin(months)
    ).mean(dim="time")

# =====================================================
# PLOT SETTINGS
# =====================================================
levels = np.arange(26, 31.5 + 0.2, 0.2)  # 26 to 31.5 deg C, 0.2 interval
cmap = "RdYlBu_r"

skip = 2       # quiver density reduction
q_scale = 70   # quiver scale
q_width = 0.003  # quiver arrow width

season_order = ["MAM", "JJAS", "OND"]
panel_titles = ["MAM", "JJAS", "OND"]

# =====================================================
# CREATE FIGURE
# =====================================================
fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(18, 6),
    subplot_kw={"projection": ccrs.PlateCarree()},
)

# Overall figure title
fig.suptitle(
    "Seasonal Mean Sea Surface Temperature and Surface Wind",
    fontsize=16,
    fontweight="bold",
    y=1.03,
)

# Placeholder to store last quiver handle for the quiver key
q = None
cf = None

# Loop through each season panel
for i, season_name in enumerate(season_order):
    ax = axes[i]

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    # -------------------------------------------------
    # Filled contour of SST
    # -------------------------------------------------
    cf = ax.contourf(
        sst_seasonal[season_name]["lon"],
        sst_seasonal[season_name]["lat"],
        sst_seasonal[season_name].values,
        levels=levels,
        cmap=cmap,
        extend="both",
        transform=ccrs.PlateCarree(),
    )

    # -------------------------------------------------
    # Wind vectors (subsampled using skip)
    # -------------------------------------------------
    lon_wind = u_seasonal[season_name]["lon"].values
    lat_wind = u_seasonal[season_name]["lat"].values
    u_plot = u_seasonal[season_name].values
    v_plot = v_seasonal[season_name].values

    q = ax.quiver(
        lon_wind[::skip],
        lat_wind[::skip],
        u_plot[::skip, ::skip],
        v_plot[::skip, ::skip],
        color="black",
        scale=q_scale,
        width=q_width,
        transform=ccrs.PlateCarree(),
    )

    # -------------------------------------------------
    # Map features
    # -------------------------------------------------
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

    # -------------------------------------------------
    # Mark Kochi location
    # -------------------------------------------------
    ax.plot(
        kochi_lon,
        kochi_lat,
        marker="*",
        color="red",
        markersize=18,
        markeredgecolor="black",
        transform=ccrs.PlateCarree(),
        zorder=5,
    )

    # -------------------------------------------------
    # Panel title
    # -------------------------------------------------
    ax.set_title(panel_titles[i], fontsize=14, fontweight="bold")

# =====================================================
# QUIVER KEY (reference arrow, added to last panel)
# =====================================================
axes[-1].quiverkey(
    q,
    X=0.85,
    Y=-0.12,
    U=5,
    label="5 m/s",
    labelpos="E",
    coordinates="axes",
    fontproperties={"size": 10},
)

# =====================================================
# COLORBAR (horizontal, shared across panels)
# =====================================================
cbar = fig.colorbar(
    cf,
    ax=axes,
    orientation="horizontal",
    fraction=0.05,
    pad=0.12,
    aspect=40,
)
cbar.set_label("Sea Surface Temperature (°C)", fontsize=12)

# =====================================================
# SAVE FIGURE
# =====================================================
plt.savefig(out_file, dpi=600, bbox_inches="tight")
plt.close(fig)

print(f"Figure saved to: {out_file}")
