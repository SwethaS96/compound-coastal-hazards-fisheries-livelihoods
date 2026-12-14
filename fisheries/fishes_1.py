import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------
# READ DATA
# ----------------------------

df = pd.read_csv(
    "/Users/kiru/Desktop/christ/work/fishespaper/data/fisheries/SAU EEZ 356 v50-1/SAU EEZ 356 v50-1.csv",
    low_memory=False
)

# ----------------------------
# FILTER
# ----------------------------

df = df[
    (df["year"] >= 1981) &
    (df["year"] <= 2019) &
    (df["catch_type"] == "Landings")
]

# ----------------------------
# TOP 6 COMMERCIAL GROUPS
# ----------------------------

top6 = (
    df.groupby("commercial_group")["tonnes"]
      .sum()
      .nlargest(6)
      .index
)

df = df[
    df["commercial_group"].isin(top6)
]

# ----------------------------
# PIVOT TABLE
# ----------------------------

table = (
    df.pivot_table(
        index="year",
        columns="commercial_group",
        values="tonnes",
        aggfunc="sum",
        fill_value=0
    )
)

table = table / 1e6

# ----------------------------
# PLOT
# ----------------------------

plt.figure(figsize=(12,6))

plt.stackplot(
    table.index,
    table.T.values,
    labels=table.columns
)

plt.legend(
    loc="upper left",
    fontsize=10
)

plt.ylabel("Catch (Million tonnes)")

plt.xlabel("Year")

plt.title(
    "Annual Marine Fish Landings",
    fontsize=14,
    weight="bold"
)

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "../figures/Fig09_Fish_CommercialGroups.png",
    dpi=600
)

plt.show()
