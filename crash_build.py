"""Build monthly counts of NYC police-reported crashes involving e-bikes, bicycles,
e-scooters and mopeds from the NYPD Motor Vehicle Collisions tables (NYC Open Data).

This is a check outside the main analysis (crash_check.py); run_all.sh does not run it. CRASH below is a folder set in
config.py (FINDINGS_CRASH).

Inputs (CRASH/raw/, downloaded 2026-10-07, crash_date >= 2023-01-01, CSV pages saved unchanged):
  crashes_part*.csv   h9gi-nx95  Motor Vehicle Collisions - Crashes
  vehicles_part*.csv  bm4k-52h4  Motor Vehicle Collisions - Vehicles
  persons_part*.csv   f55k-p6yu  Motor Vehicle Collisions - Person
  boro_gthc-hcne.geojson         Borough Boundaries (DCP), used only when the borough field is blank
Outputs, in CRASH: vehicle-type-mapping.csv, monthly.csv, daily_summer.csv, crash_groups.csv
Run: python crash_build.py   (from the folder of this file, so that config.py is found)
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath

from config import CRASH as HERE

RAW = HERE / "raw"


def load(name, cols=None):
    files = sorted(glob.glob(str(RAW / f"{name}_part*.csv")))
    return pd.concat([pd.read_csv(f, dtype=str, usecols=cols) for f in files], ignore_index=True)


# ---------------------------------------------------------------- vehicle classes
UNKNOWN_KEYS = {"", "UNK", "UNKNOWN", "UNKN", "UNKOWN", "UKNOWN", "UNNOWN", "UNKWOWN", "UNKW", "UK",
                "UNKNOWNVE", "UNKNOWNCA", "UNKVEHICL", "UNKOWNVEH", "UNKMOTOR", "LEFTSCENE", "OTHER",
                "PEDESTRIAN", "FOOT", "MOTORIZED", "MOTORIZEDS", "0", "00", "000", "0000"}


def classify(raw):
    """Return (class, rule) for one raw vehicle_type string."""
    if raw is None or str(raw).strip() == "":
        return "unknown", "blank"
    k = re.sub(r"[^A-Z0-9]", "", str(raw).upper())
    if k in UNKNOWN_KEYS or k.startswith("UNKNOWN"):
        return "unknown", "unknown, other or ambiguous motorized"
    # e-bike: E-Bike (NYPD category to April 2026), EBIK (code from May 2026), free text, electric bike
    if k.startswith("EBIK") or k.startswith("ELECTRICB") or k.startswith("ELETRICB"):
        return "ebike", "starts with E-BIK / EBIK / ELECTRIC B"
    # conventional bicycle: Bike (category to May 2026), BICY (code from April 2026), bicycle, pedal bike, Citi bike
    if k in {"BIKE", "BICY", "PEDALBIKE", "CITIBIKE"} or k.startswith("BICYC"):
        return "bicycle", "Bike / BICY / bicycle / pedal bike / Citi bike"
    # e-scooter: E-Scooter (category to June 2025), Standing S[cooter] (from June 2025),
    # ESST / ESSI (codes from May 2026), electric scooter, Lime scooter, seated scooter
    if (k.startswith("ESCOOT") or k in {"ESST", "ESSI", "NINEBOT", "SEGWAY"}
            or k.startswith("STANDINGS") or k.startswith("STANDUPS") or k.startswith("ELECTRICS")
            or k.startswith("LIMESCOOT") or k.startswith("SEATEDSCO")):
        return "escooter", "E-Scooter / Standing scooter / ESST / ESSI / electric scooter"
    # moped and motor scooter (gas or electric, seated)
    if (k.startswith("MOP") or "MOPED" in k or k.startswith("MOOP") or k in {"MOPER", "MOPAD", "VESPA", "GASBIKE"}
            or k.startswith("MOTORSCOO") or k.startswith("MOTOSCOO") or k.startswith("GASSCOO")
            or k.startswith("SCOOTERG") or k.startswith("SCOOTERMO") or k.startswith("GASPWRSC")
            or k.startswith("REVEL") or k.startswith("ELECTRICM") or k.startswith("ELECRICMO")
            or k.startswith("GASBICYC") or k.startswith("SITINGMOP")):
        return "moped", "moped / motor scooter / gas scooter / electric moped / gas bicycle"
    if (k in {"MOTORCYCLE", "MOTORBIKE", "MINIBIKE", "MINICYCLE", "MC", "MCY", "MC1"}
            or k.startswith("DIRTB") or k.startswith("GASDIRTB") or k.startswith("EMOTORCYC")
            or k.startswith("MNIMOTORC") or k.startswith("MINIMOTOR")):
        return "motorcycle", "motorcycle / motorbike / minibike / dirt bike"
    # other small or human-powered devices; plain "scooter" is ambiguous (e-scooter, moped or kick scooter)
    if (k.startswith("PEDICAB") or "UNICY" in k or k.startswith("ELECTRICUN") or k.startswith("ONEWHEEL")
            or k.startswith("MOTORUNIC") or k.startswith("SINGLEUNI") or "SKATE" in k or k.startswith("EVOLVESKAT")
            or k.startswith("HOVERBOARD") or "WHEELCH" in k or k.startswith("EWHEELCHA") or k.startswith("KICKSCOOT")
            or k.startswith("PUSHSCOOT") or k.startswith("MANUALSCO") or k.startswith("RAZORSCOO")
            or k.startswith("SCOOT") or k in {"REDSCOOTE", "BLACKSCOO", "BEYONDSCO", "ROLLERBLAD", "TWOWHEEL",
                                              "MOTORWHEE", "QUADRICYCL", "HANDICAPS", "MOBILITYS", "MOBILITY"}):
        return "other_micromobility", "pedicab, unicycle, skateboard, wheelchair, kick scooter, plain scooter"
    return "motor_vehicle", "default: car, truck, bus, van, special vehicle"


MICRO = ["ebike", "bicycle", "escooter", "moped"]  # rider = person attached to one of these vehicles
GROUPS = ["ebike", "bicycle", "escooter", "moped"]  # crash groups, mutually exclusive in this order


def main():
    veh = load("vehicles", ["unique_id", "collision_id", "crash_date", "vehicle_type", "vehicle_make"])
    crs = load("crashes")
    per = load("persons", ["unique_id", "collision_id", "crash_date", "vehicle_id", "person_type",
                           "person_injury", "ped_role"])

    # ---------------- mapping table
    veh["vt"] = veh["vehicle_type"].str.strip()
    veh["month"] = veh["crash_date"].str[:7]
    g = veh.assign(vtk=veh["vt"].fillna("<blank>")).groupby("vtk")
    mp = pd.DataFrame({"n_vehicles": g.size(), "first_month": g["month"].min(), "last_month": g["month"].max()})
    cl = [classify(None if s == "<blank>" else s) for s in mp.index]
    mp["class"] = [c for c, _ in cl]
    mp["rule"] = [r for _, r in cl]
    mp = mp.reset_index().rename(columns={"vtk": "vehicle_type_raw"})
    mp = mp.sort_values(["class", "n_vehicles"], ascending=[True, False])
    mp.to_csv(HERE / "vehicle-type-mapping.csv", index=False, encoding="utf-8")
    cmap = dict(zip(mp["vehicle_type_raw"], mp["class"]))
    veh["cls"] = veh["vt"].fillna("<blank>").map(cmap)
    print("vehicle rows by class:\n", veh["cls"].value_counts().to_string())

    # ---------------- crash flags
    flag = pd.crosstab(veh["collision_id"], veh["cls"]).gt(0)
    for c in ["ebike", "bicycle", "escooter", "moped", "motor_vehicle", "motorcycle", "unknown",
              "other_micromobility"]:
        if c not in flag:
            flag[c] = False
    crs = crs.set_index("collision_id")
    flag = flag.reindex(crs.index, fill_value=False)
    grp = np.select([flag["ebike"], flag["bicycle"], flag["escooter"], flag["moped"]], GROUPS, default="none")
    crs["group"] = grp
    # no motor vehicle: every vehicle row is an e-bike, bicycle, e-scooter or other micromobility device
    crs["no_motor_vehicle"] = ~(flag["moped"] | flag["motor_vehicle"] | flag["motorcycle"] | flag["unknown"])
    crs["ped_injured_any"] = pd.to_numeric(crs["number_of_pedestrians_injured"]).fillna(0) > 0
    crs["month"] = crs["crash_date"].str[:7]
    crs["date"] = crs["crash_date"].str[:10]

    # ---------------- Manhattan: borough field, else coordinates in DCP borough polygons
    gj = json.load(open(RAW / "boro_gthc-hcne.geojson", encoding="utf-8"))
    lat = pd.to_numeric(crs["latitude"], errors="coerce")
    lon = pd.to_numeric(crs["longitude"], errors="coerce")
    pts = np.column_stack([lon.fillna(0).to_numpy(), lat.fillna(0).to_numpy()])
    geo = np.full(len(pts), None, dtype=object)
    for f in gj["features"]:
        name = (f["properties"].get("boroname") or f["properties"].get("boro_name")).upper()
        inside = np.zeros(len(pts), bool)
        for poly in f["geometry"]["coordinates"]:
            inside |= MPath(np.asarray(poly[0])).contains_points(pts)  # outer ring; holes ignored
        geo[inside & pd.isna(geo)] = name
    geo = pd.Series(geo, index=crs.index)
    both = crs["borough"].notna() & geo.notna()
    agree = (crs.loc[both, "borough"] == geo[both]).mean()
    print(f"borough field vs coordinates agree on {agree:.4f} of {both.sum()} crashes with both")
    crs["boro_final"] = crs["borough"].fillna(geo)
    crs["boro_source"] = np.where(crs["borough"].notna(), "field", np.where(geo.notna(), "coords", "none"))
    print("borough source:\n", crs["boro_source"].value_counts().to_string())

    # ---------------- persons: rider / pedestrian / other
    vcls = veh.set_index("unique_id")["cls"]
    per["vcls"] = per["vehicle_id"].map(vcls)
    per["role"] = np.where(per["person_type"] == "Pedestrian", "ped",
                           np.where(per["vcls"].isin(MICRO), "rider", "other"))
    print("person_type by vehicle class (injured or killed only):")
    hurt = per[per["person_injury"].isin(["Injured", "Killed"])]
    print(pd.crosstab(hurt["vcls"].fillna("<no vehicle>"), hurt["person_type"]).to_string())
    per["group"] = per["collision_id"].map(crs["group"])
    per["month"] = per["crash_date"].str[:7]

    # ---------------- monthly table
    months = sorted(crs["month"].unique())
    out = pd.DataFrame(index=pd.Index(months, name="month"))
    out["crashes_all"] = crs.groupby("month").size()
    out["persons_injured_all"] = per[per["person_injury"] == "Injured"].groupby("month").size()
    for gname in GROUPS:
        cg = crs[crs["group"] == gname]
        out[f"{gname}_crashes"] = cg.groupby("month").size()
        out[f"{gname}_crashes_manhattan"] = cg[cg["boro_final"] == "MANHATTAN"].groupby("month").size()
        out[f"{gname}_crashes_outside_manhattan"] = cg[cg["boro_final"].notna() & (cg["boro_final"] != "MANHATTAN")].groupby("month").size()
        out[f"{gname}_crashes_borough_unknown"] = cg[cg["boro_final"].isna()].groupby("month").size()
        out[f"{gname}_crashes_no_motor_vehicle"] = cg[cg["no_motor_vehicle"]].groupby("month").size()
        pg = per[per["group"] == gname]
        for inj, tag in [("Injured", "injured"), ("Killed", "killed")]:
            ph = pg[pg["person_injury"] == inj]
            for role in ["rider", "ped", "other"]:
                out[f"{gname}_{tag}_{role}"] = ph[ph["role"] == role].groupby("month").size()
        if gname in ("ebike", "bicycle"):
            out[f"{gname}_crashes_ped_injured"] = cg[cg["ped_injured_any"]].groupby("month").size()
        # crash-table totals (NYPD's person counts on the crash record), as a cross-check
        for col, tag in [("number_of_cyclist_injured", "ct_cyclist_injured"),
                         ("number_of_pedestrians_injured", "ct_ped_injured"),
                         ("number_of_motorist_injured", "ct_motorist_injured")]:
            out[f"{gname}_{tag}"] = pd.to_numeric(cg[col]).groupby(cg["month"]).sum()
    out = out.fillna(0).astype(int)
    out.to_csv(HERE / "monthly.csv")

    # ---------------- daily table, June to August of every year
    d = crs[crs["date"].str[5:7].isin(["06", "07", "08"])]
    daily = pd.crosstab(d["date"], d["group"]).reindex(columns=GROUPS, fill_value=0)
    daily.columns = [f"{c}_crashes" for c in GROUPS]
    daily.insert(0, "crashes_all", d.groupby("date").size())
    daily.index.name = "date"
    daily.to_csv(HERE / "daily_summer.csv")

    # ---------------- crash-level groups (for further analysis)
    cols = ["date", "crash_time", "boro_final", "boro_source", "latitude", "longitude", "group",
            "no_motor_vehicle", "number_of_persons_injured", "number_of_persons_killed",
            "number_of_pedestrians_injured", "number_of_cyclist_injured", "number_of_motorist_injured"]
    cg = crs.loc[crs["group"] != "none", cols]
    cg = cg.join(flag[["ebike", "bicycle", "escooter", "moped"]].add_prefix("has_"))
    cg.sort_values(["date", "crash_time"]).to_csv(HERE / "crash_groups.csv")
    print("crash groups:\n", crs["group"].value_counts().to_string())


if __name__ == "__main__":
    main()
