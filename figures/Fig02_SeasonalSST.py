# ==========================================================
# FIGURE 2
# Seasonal Sea Surface Temperature Climatology
# OISST 1981-2022
# ==========================================================

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ----------------------------
# Load OISST
# ----------------------------

FILE="/Users/kiru/Desktop/christ/work/fishespaper/OISST_1981_2022_subset.nc"

ds=xr.open_dataset(FILE)

print(ds)

# -------------------------------------------------
# CHANGE THIS ONLY IF VARIABLE NAME IS DIFFERENT
# -------------------------------------------------

sst=ds["SST_IND"]

lat=ds["LAT201_480"]

lon=ds["LON121_480"]

# ----------------------------
# Seasons
# ----------------------------

seasons={

    "MAM":[3,4,5],

    "JJAS":[6,7,8,9],

    "OND":[10,11,12]

}

# ----------------------------
# Figure
# ----------------------------

fig,axes=plt.subplots(

    1,

    3,

    figsize=(18,6),

    subplot_kw=dict(

        projection=ccrs.PlateCarree()

    )

)

# ----------------------------
# Loop
# ----------------------------

for ax,(season,months) in zip(axes,seasons.items()):

    clim=sst.where(

        sst.TIME.dt.month.isin(months),

        drop=True

    ).mean("TIME")

    im=ax.contourf(

        lon,

        lat,

        clim,

        levels=np.arange(24,33,0.25),

        cmap="turbo",

        extend="both",

        transform=ccrs.PlateCarree()

    )

    ax.coastlines("10m",linewidth=0.8)

    ax.add_feature(cfeature.LAND,color="lightgray")

    ax.set_extent([74,79,6,12])

    ax.gridlines(draw_labels=True)

    ax.plot(

        76.56,

        8.89,

        marker="*",

        color="red",

        markersize=14,

        transform=ccrs.PlateCarree()

    )

    ax.set_title(season,fontweight="bold",fontsize=15)

cbar=fig.colorbar(

    im,

    ax=axes,

    orientation="horizontal",

    fraction=0.05,

    pad=0.08

)

cbar.set_label("Sea Surface Temperature (°C)")

plt.suptitle(

    "Seasonal SST Climatology (1981–2022)",

    fontsize=18,

    fontweight="bold"

)

plt.savefig(

    "../figures/Fig02_SeasonalSST.png",

    dpi=600,

    bbox_inches="tight"

)

plt.show()
