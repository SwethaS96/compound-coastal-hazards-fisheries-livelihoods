"""
Fig06_08_MHW_Panel.py

Publication-quality 1x3 panel figure combining:
  (a) Marine Heatwave Frequency      (MHW_Frequency_1982_2026.nc      -> mhw_frequency)
  (b) Marine Heatwave Days           (MHW_Days_1982_2026.nc           -> mhw_days)
  (c) Mean Marine Heatwave Intensity (MHW_MeanIntensity_1982_2026.nc  -> mhw_mean_intensity)

Coastal NaN pixels are fully closed for visualization using a 2D nearest-neighbour
fill (scipy.ndimage distance transform), so there are NO white gaps anywhere in
the plotted field -- including directly under/around the Kochi star marker. The
underlying saved NetCDF data are never modified; the fill is applied only to an
in-memory copy used for contourf/contour. Land is then redrawn on top (higher
zorder) so any filled values that fall under land are visually masked by the
LAND polygon, exactly reproducing the true coastline -- no ocean data are ever
masked or altered.
"""

# =====================================================
# IMPORT LIBRARIES
# =====================================================
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib as mpl
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# 2D nearest-neighbour fill (robust, closes gaps regardless of shape/extent)
from scipy import ndimage

# Try to use cmocean colormaps; fall back to Spectral_r if unavailable
try:
    import cmocean
    cmap_frequency = cmocean.cm.thermal
    cmap_days = cmocean.cm.amp
    cmap_intensity = cmocean.cm.thermal
except ImportError:
    cmap_frequency = "Spectral_r"
    cmap_days = "Spectral_r"
    cmap_intensity = "Spectral_r"

# =====================================================
# FONT / STYLE SETTINGS (publication quality)
# =====================================================
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["axes.linewidth"] = 1.0
mpl.rcParams["mathtext.default"] = "regular"

# =====================================================
# FILE PATHS
# =====================================================
freq_file = "../output/MHW_Frequency_1982_2026.nc"
days_file = "../output/MHW_Days_1982_2026.nc"
intensity_file = "../output/MHW_MeanIntensity_1982_2026.nc"

out_fig_file = "../figures/Fig06_08_MHW_Panel.png"

# =====================================================
# STUDY REGION
# =====================================================
lon_min, lon_max = 74, 79
lat_min, lat_max = 6, 12

# Kochi location
kochi_lon = 76.27
kochi_lat = 9.97

# =====================================================
# LOAD DATASETS
# =====================================================
print("Loading NetCDF files ...")
ds_freq = xr.open_dataset(freq_file)
ds_days = xr.open_dataset(days_file)
ds_intensity = xr.open_dataset(intensity_file)

# =====================================================
# VERIFY REQUIRED VARIABLES / COORDINATES EXIST
# =====================================================
checks = [
    (ds_freq, "mhw_frequency", freq_file),
    (ds_days, "mhw_days", days_file),
    (ds_intensity, "mhw_mean_intensity", intensity_file),
]

data_ok = True
for ds_check, var_check, fname in checks:
    for coord in ["lat", "lon"]:
        if coord not in ds_check.coords and coord not in ds_check.dims:
            print(f"ERROR: {fname} is missing required coordinate '{coord}'.")
            data_ok = False
    if var_check not in ds_check.data_vars:
        print(f"ERROR: {fname} is missing required variable '{var_check}'.")
        data_ok = False

if not data_ok:
    raise SystemExit("ERROR: Required variables/coordinates missing. Exiting.")

print("Dataset verification passed.")

# =====================================================
# ENSURE LATITUDE IS ASCENDING (ROBUST TO DESCENDING LAT)
# =====================================================
ds_freq = ds_freq.sortby("lat")
ds_days = ds_days.sortby("lat")
ds_intensity = ds_intensity.sortby("lat")

# =====================================================
# CROP TO STUDY REGION
# =====================================================
ds_freq = ds_freq.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
ds_days = ds_days.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
ds_intensity = ds_intensity.sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))

# =====================================================
# EXTRACT DATA ARRAYS
# =====================================================
da_freq = ds_freq["mhw_frequency"]
da_days = ds_days["mhw_days"]
da_intensity = ds_intensity["mhw_mean_intensity"]

# =====================================================
# FULL 2D NEAREST-NEIGHBOUR GAP FILL (FOR VISUALIZATION ONLY)
# -----------------------------------------------------
# This completely eliminates white gaps -- including small pockets that a
# 1D interpolate_na (along lon only, then lat only) cannot reach, such as
# isolated coastal cells surrounded by NaN in both directions (this was the
# cause of the white patch under the Kochi star in the previous version).
# For every NaN cell, the nearest valid data value (in true 2D grid distance)
# is copied in. This does NOT change any existing valid ocean value, and the
# saved NetCDF files (and the arrays da_freq/da_days/da_intensity) are left
# untouched -- only a plotting copy is filled.
# =====================================================
print("Filling all coastal/interior NaN gaps via 2D nearest-neighbour interpolation (plotting copy only) ...")

def fill_nan_nearest_2d(data_array):
    """
    Fill NaNs in a 2D numpy array using nearest-neighbour values,
    based on true Euclidean distance in grid-index space.
    """
    data = np.asarray(data_array, dtype=np.float64)

    mask = np.isnan(data)

    # Nothing to fill
    if not np.any(mask):
        return data

    # Nothing valid to fill from -- return as-is
    if np.all(mask):
        return data

    # For every NaN cell, find the index of the nearest non-NaN cell
    nearest_idx = ndimage.distance_transform_edt(
        mask,
        return_distances=False,
        return_indices=True,
    )

    filled = data[tuple(nearest_idx)]
    return filled

def fill_coastal_gaps(da):
    """
    Wrapper that fills NaNs in an xarray DataArray (lat, lon) using the
    2D nearest-neighbour fill above, returning a new DataArray with the
    same coordinates. Original DataArray is not modified.
    """
    filled_values = fill_nan_nearest_2d(da.values)
    da_filled = xr.DataArray(
        filled_values,
        coords=da.coords,
        dims=da.dims,
        name=da.name,
        attrs=da.attrs,
    )
    return da_filled

da_freq_plot = fill_coastal_gaps(da_freq)
da_days_plot = fill_coastal_gaps(da_days)
da_intensity_plot = fill_coastal_gaps(da_intensity)

# =====================================================
# PLOT SETTINGS PER PANEL
# =====================================================
panel_data = [da_freq_plot, da_days_plot, da_intensity_plot]
panel_cmaps = [cmap_frequency, cmap_days, cmap_intensity]
panel_letters = ["(a)", "(b)", "(c)"]
panel_titles = [
    "(a) Marine Heatwave Frequency\n(events year\u207b\u00b9)",
    "(b) Marine Heatwave Days\n(days year\u207b\u00b9)",
    "(c) Mean Marine Heatwave Intensity\n(\u00b0C)",
]
colorbar_labels = [
    "Marine Heatwave Frequency (events year\u207b\u00b9)",
    "Marine Heatwave Days (days year\u207b\u00b9)",
    "Mean Marine Heatwave Intensity (\u00b0C)",
]

n_levels = 25

# =====================================================
# CREATE FIGURE
# =====================================================
print("Creating figure ...")

fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(18, 6),
    subplot_kw={"projection": ccrs.PlateCarree()},
)

# Loop through each panel
for i in range(3):
    ax = axes[i]
    da_plot = panel_data[i]
    cmap = panel_cmaps[i]

    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    lon_vals = da_plot["lon"].values
    lat_vals = da_plot["lat"].values
    data_vals = da_plot.values

    # -------------------------------------------------
    # Determine contour levels automatically from the
    # ORIGINAL (unfilled) data range, so the colour scale
    # reflects true data, not the fill
    # -------------------------------------------------
    original_vals = np.asarray(
        [da_freq, da_days, da_intensity][i].values, dtype=np.float64
    )
    vmin = np.nanmin(original_vals)
    vmax = np.nanmax(original_vals)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = 0.0, 1.0
    levels = np.linspace(vmin, vmax, n_levels)

    # -------------------------------------------------
    # Filled contour (antialiased), no NaN gaps remain
    # -------------------------------------------------
    cf = ax.contourf(
        lon_vals,
        lat_vals,
        data_vals,
        levels=levels,
        cmap=cmap,
        extend="both",
        antialiased=True,
        transform=ccrs.PlateCarree(),
        zorder=1,
    )

    # -------------------------------------------------
    # Overlay thin black contour lines with labels
    # -------------------------------------------------
    cs = ax.contour(
        lon_vals,
        lat_vals,
        data_vals,
        levels=levels[::2],  # thin subset of levels for readable labels
        colors="black",
        linewidths=0.4,
        transform=ccrs.PlateCarree(),
        zorder=2,
    )
    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2f")

    # -------------------------------------------------
    # Map features (LAND drawn ABOVE the filled contour so
    # any nearest-neighbour-filled values that fall on land
    # are visually masked -- true coastline is preserved)
    # -------------------------------------------------
    ax.add_feature(cfeature.OCEAN, facecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="lightgray", zorder=3)
    ax.coastlines(resolution="10m", linewidth=1.0, zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=":", zorder=4)

    # -------------------------------------------------
    # Gridlines (dashed grey, 1 degree spacing, left/bottom labels only)
    # -------------------------------------------------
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

    # -------------------------------------------------
    # Mark Kochi (study) location -- drawn LAST with the
    # highest zorder so it always sits cleanly on top of
    # the filled contour, contour lines, and land polygon
    # -------------------------------------------------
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

    # -------------------------------------------------
    # Panel title (bold)
    # -------------------------------------------------
    ax.set_title(panel_titles[i], fontsize=13, fontweight="bold", fontname="Arial")

    # -------------------------------------------------
    # Individual horizontal colorbar below each panel
    # -------------------------------------------------
    cbar = fig.colorbar(
        cf,
        ax=ax,
        orientation="horizontal",
        fraction=0.05,
        pad=0.10,
        aspect=30,
    )
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label(colorbar_labels[i], fontsize=9)

# =====================================================
# TIGHTEN LAYOUT (no unnecessary whitespace)
# =====================================================
plt.subplots_adjust(wspace=0.15)

# =====================================================
# SAVE FIGURE
# =====================================================
plt.savefig(out_fig_file, dpi=600, bbox_inches="tight")
plt.close(fig)

print(f"Figure saved to: {out_fig_file}")
print("Script completed successfully.")

