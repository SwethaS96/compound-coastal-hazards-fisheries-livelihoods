import glob
import xarray as xr

WIND_DIR = "/Users/kiru/Desktop/christ/work/ERA5_all"

files = sorted(glob.glob(f"{WIND_DIR}/*_wind.grib"))

print(files)

u_list = []
v_list = []

for f in files:

    print("Reading", f)

    ds = xr.open_dataset(
        f,
        engine="cfgrib"
    )

    u_list.append(ds["u10"])
    v_list.append(ds["v10"])

u10 = xr.concat(u_list, dim="time")
v10 = xr.concat(v_list, dim="time")


print(u10)

wind = xr.Dataset(
    {
        "u10": u10,
        "v10": v10
    }
)

wind = wind.rename({
    "latitude": "lat",
    "longitude": "lon"
})

wind.to_netcdf(
    "/Users/kiru/Desktop/christ/work/fishespaper/data/ERA5_Wind_1980_2026.nc"
)


