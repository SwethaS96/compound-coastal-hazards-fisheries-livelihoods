import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# -------------------------------------------------------
# Load wind data
# -------------------------------------------------------

wind = xr.open_dataset(
    "/Users/kiru/Desktop/christ/work/fishespaper/data/ERA5_Wind_1980_2026.nc"
)

u10 = wind["u10"]
v10 = wind["v10"]

windspeed = np.sqrt(u10**2 + v10**2)

# -------------------------------------------------------
# Seasons
# -------------------------------------------------------

seasons = {
    "MAM": [3, 4, 5],
    "JJAS": [6, 7, 8, 9],
    "OND": [10, 11, 12],
}

# -------------------------------------------------------
# Study Area
# -------------------------------------------------------

lon_min = 74
lon_max = 79

lat_min = 6
lat_max = 12

# -------------------------------------------------------
# Plot
# -------------------------------------------------------

fig, axes = plt.subplots(
    1,
    3,
    figsize=(18, 6),
    subplot_kw=dict(projection=ccrs.PlateCarree()),
)

levels = np.arange(0, 12.5, 0.5)

for ax, (season, months) in zip(axes, seasons.items()):

    ws = windspeed.where(
        windspeed.time.dt.month.isin(months),
        drop=True
    ).mean("time")

    uu = u10.where(
        u10.time.dt.month.isin(months),
        drop=True
    ).mean("time")

    vv = v10.where(
        v10.time.dt.month.isin(months),
        drop=True
    ).mean("time")

    ws = ws.sel(
        longitude=slice(lon_min, lon_max),
        latitude=slice(lat_max, lat_min)
    )

    uu = uu.sel(
        longitude=slice(lon_min, lon_max),
        latitude=slice(lat_max, lat_min)
    )

    vv = vv.sel(
        longitude=slice(lon_min, lon_max),
        latitude=slice(lat_max, lat_min)
    )

    im = ax.contourf(
        ws.longitude,
        ws.latitude,
        ws,
        levels=levels,
        cmap="YlGnBu",
        extend="max",
        transform=ccrs.PlateCarree(),
    )

    skip = 3

    ax.quiver(
        ws.longitude.values[::skip],
        ws.latitude.values[::skip],
        uu.values[::skip, ::skip],
        vv.values[::skip, ::skip],
        color="black",
        scale=140,
        width=0.0025,
        transform=ccrs.PlateCarree(),
    )

    ax.coastlines("10m")

    ax.add_feature(cfeature.LAND, facecolor="lightgray")

    ax.set_extent(
        [lon_min, lon_max, lat_min, lat_max],
        crs=ccrs.PlateCarree(),
    )

    gl = ax.gridlines(draw_labels=True)

    gl.top_labels = False
    gl.right_labels = False

    ax.set_title(
        season,
        fontsize=14,
        weight="bold",
    )

    # Kochi fishing harbour

    ax.plot(
        76.27,
        9.97,
        marker="*",
        color="red",
        markersize=12,
        transform=ccrs.PlateCarree(),
    )

cbar = fig.colorbar(
    im,
    ax=axes,
    orientation="horizontal",
    pad=0.08,
    fraction=0.05,
)

cbar.set_label(
    "Wind Speed (m s$^{-1}$)",
    fontsize=12,
)

plt.suptitle(
    "Seasonal Mean Surface Wind (1980–2022)",
    fontsize=18,
    weight="bold",
)

plt.savefig(
    "../figures/Fig03_Seasonal_Wind.png",
    dpi=600,
    bbox_inches="tight",
)

plt.show()
