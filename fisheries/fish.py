# ==========================================================
# FIGURE 9
# Marine Fish Landings and Marine Heatwave Days
# ==========================================================

import pandas as pd
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# FILES
# ==========================================================

fish_file = "/Users/kiru/Desktop/christ/work/fishespaper/data/fisheries/SAU EEZ 356 v50-1/SAU EEZ 356 v50-1.csv"

mhw_file = "/Users/kiru/Desktop/christ/work/fishespaper/output/MHW_Days_1982_2026.nc"

# ==========================================================
# READ FISH DATA
# ==========================================================

fish = pd.read_csv(
    fish_file,
    low_memory=False
)

# ----------------------------------------------------------
# FILTER
# ----------------------------------------------------------

fish = fish[
    fish["catch_type"] == "Landings"
]

fish = fish[
    fish["fishing_sector"].isin(
        [
            "Artisanal",
            "Industrial"
        ]
    )
]

fish = fish[
    (fish.year >= 1982) &
    (fish.year <= 2019)
]

# ----------------------------------------------------------
# ANNUAL LANDINGS
# ----------------------------------------------------------

annual_fish = (

    fish

    .groupby("year")["tonnes"]

    .sum()

    .reset_index()

)

annual_fish["Mt"] = annual_fish["tonnes"] / 1e6

# ==========================================================
# READ MHW DATA
# ==========================================================

ds = xr.open_dataset(mhw_file)

# ----------------------------------------------------------
# SPATIAL MEAN
# ----------------------------------------------------------

mhw = ds["mhw_days"].mean(
    dim=["lat", "lon"]
)

years = np.arange(1982,2027)

mhw = pd.DataFrame({

    "year":years,

    "days":mhw.values

})

# ----------------------------------------------------------
# MATCH PERIOD
# ----------------------------------------------------------

mhw = mhw[
    mhw.year <= 2019
]

# ==========================================================
# CREATE FIGURE
# ==========================================================

fig, ax = plt.subplots(

    2,

    1,

    figsize=(12,8),

    sharex=True

)

# ==========================================================
# PANEL A
# ==========================================================

ax[0].plot(

    annual_fish.year,

    annual_fish.Mt,

    color="navy",

    lw=2.5

)

ax[0].fill_between(

    annual_fish.year,

    annual_fish.Mt,

    color="steelblue",

    alpha=0.30

)

ax[0].set_ylabel(

    "Catch (Million tonnes)",

    fontsize=12

)

ax[0].set_title(

    "(a) Annual Marine Fish Landings\nIndia Mainland EEZ (Sea Around Us)",

    fontsize=13,

    weight="bold"

)

ax[0].grid(

    alpha=0.3

)

# ==========================================================
# PANEL B
# ==========================================================

ax[1].plot(

    mhw.year,

    mhw.days,

    color="darkred",

    lw=2.5

)

ax[1].fill_between(

    mhw.year,

    mhw.days,

    color="salmon",

    alpha=0.30

)

ax[1].set_ylabel(

    "MHW Days (days yr$^{-1}$)",

    fontsize=12

)

ax[1].set_xlabel(

    "Year",

    fontsize=12

)

ax[1].set_title(

    "(b) Annual Marine Heatwave Days\nStudy Region",

    fontsize=13,

    weight="bold"

)

ax[1].grid(

    alpha=0.3

)

# ==========================================================
# MAIN TITLE
# ==========================================================

plt.suptitle(

    "Temporal Evolution of Marine Fish Landings and Marine Heatwave Days",

    fontsize=16,

    weight="bold"

)

plt.tight_layout()

plt.savefig(

    "../figures/Fig09_Fisheries_MHW_TimeSeries.png",

    dpi=600,

    bbox_inches="tight"

)

plt.show()
