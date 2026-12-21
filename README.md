# Code for "Time, Trips and Safety under a Lower Assistance Cut-off Speed for Shared Electric Bicycles in New York City"

This repository holds the code that computes every number of the paper "Time, Trips and Safety under a Lower Assistance
Cut-off Speed for Shared Electric Bicycles in New York City" and of its supplemental information. On 20 June 2025 New York
City lowered the speed up to which the motor of Citi Bike's electric bicycles assists the rider, from 29 to 24 km/h
(18 to 15 mph). The paper compares the gap between electric and classic trip times on the same routes in New York with
four other bike-share systems of the same operator, in the ten weeks before and after the change and against the same
weeks of 2024. It then extends the effect to rider-hours a year, sets that time against the deaths and injuries that
the cap would need to prevent, and measures whether riders kept using electric bicycles.

The code reads the public trip records of the five systems and the street network of OpenStreetMap. The values of
time and of safety, the city's count of deaths and injuries, and the exponents of the power model come from published
sources, which the paper cites, and are written into `safety.py`.

## Requirements

The programs were run with Python 3.14.7 and the packages in `requirements.txt` (numpy, pandas, scipy, matplotlib,
pyarrow and pyshp). Install them with

    pip install -r requirements.txt

A full run reads about 30 GB of zipped trip files and 3.8 GB of map extracts, writes about 6 GB of working data and
needs about 8 GB of memory.

## Settings

`config.py` sets five folders. Each can be changed by an environment variable.

| Setting | Environment variable | Default | Contents |
|---|---|---|---|
| `RAW` | `FINDINGS_RAW` | `data/raw` | the raw trip files, as downloaded |
| `OSM` | `FINDINGS_OSM` | `data/osm` | the OpenStreetMap extracts, as downloaded |
| `WORK` | `FINDINGS_WORK` | `data/work` | the working data that the programs build |
| `CRASH` | `FINDINGS_CRASH` | `data/crash` | the police crash records, for one check only |
| `OUT` | `FINDINGS_OUT` | `outputs` | every result |

The folders `data` and `outputs` are not part of the repository.

Three further environment variables serve checks only. `FINDINGS_ONEWAY=1` rides each one-way road in its legal
direction only. `FINDINGS_DISTANCE=straight` replaces the street distance by the straight-line distance between
stations, as in the first version of the paper. `FINDINGS_BLOCK` sets the weeks in a block of the bootstrap of
`switching.py`, 2 by default. A check should write to its own `FINDINGS_OUT`. `config.py` also sets `FAST_KMH`, the
speed above which an electric trip counts as fast, at 24 km/h, and `STORES`, a name that the stores carry. The operators
do not cut their monthly files in one way. The files of Jersey City, Washington, Boston and San Francisco hold the
trips that start in their month up to May 2024, and those that end in it from June 2024. New York's files hold the
trips that end in their month, except those of April 2026, which hold the trips that start in it, as the other
systems' files of that month do. A trip that crosses midnight at a boundary therefore sits in two files at the end of
May 2024 in the four systems and at the end of April 2026 in all five, and in no file at the end of March 2026.
`repeats.py` counts a trip held by two files once; a trip held by none cannot be recovered.

## The trip records

Each operator publishes its trip records as monthly files.

| System | City | Page |
|---|---|---|
| Citi Bike | New York, and Jersey City and Hoboken | https://citibikenyc.com/system-data |
| Capital Bikeshare | Washington | https://capitalbikeshare.com/system-data |
| Bluebikes | Boston | https://bluebikes.com/system-data |
| Bay Wheels | San Francisco | https://www.lyft.com/bikes/bay-wheels/system-data |

Keep the file names as they are on the server, and place the files in these folders under `RAW`:

    RAW/
      citibike/
        2021-citibike-tripdata.zip            New York, yearly archives that hold one zip per month
        2022-citibike-tripdata.zip
        2023-citibike-tripdata.zip
        202401-citibike-tripdata.zip          New York, one file per month, January 2024 to September 2026
        ...
        202609-citibike-tripdata.zip
        JC-202104-citibike-tripdata.csv.zip   Jersey City, one file per month
        ...
      capital-bikeshare-washington/raw/
        202104-capitalbikeshare-tripdata.zip
        ...
      bluebikes-boston/raw/
        202403-bluebikes-tripdata.zip
        ...
      baywheels-san-francisco/raw/
        202104-baywheels-tripdata.csv.zip
        ...

A program finds the file of a month by its name. New York's files start with `YYYYMM-citibike-tripdata`, Jersey City's
with `JC-YYYYMM-`, and the files of the other systems with `YYYYMM-`. A file may be a zip of one or more CSV files or a
CSV file. Some files carry small differences of name on the server (for example `JC-202207-citbike-tripdata.csv.zip`,
or `202609-lyftbikes-tripdata.zip` for Bay Wheels), and these are found all the same.

These months are needed:

| System | Months |
|---|---|
| New York | the yearly archives of 2021, 2022 and 2023, and every month from January 2024 to September 2026 |
| Jersey City | April to September of 2021, 2022 and 2023, and March to September of 2024, 2025 and 2026 |
| Washington | April to September of 2021, 2022 and 2023, and March to September of 2024, 2025 and 2026 |
| Boston | March to September of 2024, 2025 and 2026 |
| San Francisco | April to September of 2021, 2022 and 2023, and March to September of 2024, 2025 and 2026 |

New York's months of November and December 2023 come from the yearly archive of 2023.

## The street network

The distance of a route is its shortest path on the street network of OpenStreetMap (`network.py`). The network comes
from the free shapefiles that Geofabrik publishes at https://download.geofabrik.de/. The paper uses the extracts of 18
December 2026. Place these seven files, with their names as on the server, in `OSM`:

    district-of-columbia-latest-free.shp.zip
    maryland-latest-free.shp.zip
    massachusetts-latest-free.shp.zip
    new-jersey-latest-free.shp.zip
    new-york-latest-free.shp.zip
    norcal-latest-free.shp.zip
    virginia-latest-free.shp.zip

Geofabrik replaces the files each day, and it keeps no dated copies of these free extracts, so a later download gives
slightly different distances. `osm-SHA256SUMS` lists the SHA-256 sums of the files that the paper used, so a copy can
be checked against them. The map data are copyright OpenStreetMap contributors and are published under the Open
Database License.

The programs that keep stores of routes in `WORK` name each store by a tag of the network's settings and of the name,
size and time of each extract. A change of extracts or settings therefore builds new stores and never reuses old ones.
The shortest paths are cached in `WORK` as well.

## Running the programs

`run_all.sh` runs every program in order and writes the printed results of each into `OUT`:

    sh run_all.sh

The programs can also be run one at a time, in this order. The times are those of one run on a desktop computer, with
the raw files on a network drive. A first run, which builds the networks and the stores, takes about 90 minutes. A
second run, with the working data in place, takes about 25 minutes.

| Step | Program | What it does |
|---|---|---|
| 1 | `extract.py` | extracts members' weekday trips in New York, March to September of 2024 and 2025, into `WORK/trips` |
| 2 | `extract_all.py` | extracts all trips in New York, November 2023 to September 2026, into `WORK/trips-all` |
| 3 | `control_cities.py` | builds the routes of the five systems in 2024 to 2026, the shares of fast trips and the checks of the network |
| 4 | `placebo_years.py` | builds the routes of 2021 to 2023 |
| 5 | `tenweek_variants.py` | the variants of the design: the earlier window, electric and classic trips apart, casual riders |
| 6 | `tenweek_design.py` | the effect of the cap, its bootstrap intervals and its checks |
| 7 | `stations.py` | the coordinates of New York's stations from the trip records |
| 8 | `hours.py` | the added rider-hours from July 2025 to June 2026 |
| 9 | `switching.py` | the trips that moved from electric to classic bicycles |
| 10 | `shock_interval.py` | the placebos, the intervals with system-year shocks and the ranks |
| 11 | `exposure.py` | the monthly count of electric trips, for the baseline of harm |
| 12 | `safety.py` | the cost of the added time, the break-even deaths and injuries, the predictions, and the figure |
| 13 | `usage.py` | electric trips per weekday and the electric share |
| 14 | `feasibility.py` | the share of fast trips on weekdays, and the slowing of the fastest and the median electric trips on busy routes |
| 15 | `speeds.py` | the monthly share of fast trips, and the shares at other thresholds |
| 16 | `weekly.py` | the weekly gap and the weekly share of fast trips, and their figures |

Steps 3, 4, 5 and 16 read the raw files once and keep what they need in a store in `WORK`. Steps 1 and 2 skip every
month that is already extracted. Step 11 reads raw files on every run. Each program reads only the outputs of
the steps before it.

## The check against the police crash records

The supplement sets the comparison with safety beside the crashes that the police recorded. Two programs make that
check, and `run_all.sh` does not run them. `crash_build.py` builds monthly counts of crashes and injuries involving
electric and pedal bicycles from the three tables of the NYPD Motor Vehicle Collisions on NYC Open Data (Crashes,
h9gi-nx95; Vehicles, bm4k-52h4; Person, f55k-p6yu), and from the borough boundaries (gthc-hcne). The paper used the
rows from 1 January 2023, downloaded on 7 October 2026 through the Socrata API as CSV pages of 50,000 rows, placed in
`CRASH/raw` as `crashes_part000.csv`, `vehicles_part000.csv`, `persons_part000.csv` and so on, with the boundaries as
`boro_gthc-hcne.geojson`. `crash_check.py` then fits the steps at the cap and at the citywide rule:

    python crash_build.py
    python crash_check.py > outputs/crash-check-results.txt

The police amend their records, so a later download gives slightly different counts.

The bootstrap and every other random draw use fixed seeds, so a run gives the same numbers every time.

## Where each number is

| Number in the paper or the supplement | File in `OUT` | Where in the file |
|---|---|---|
| The effect and its bootstrap intervals | `tenweek-results.txt` | rows "the effect" |
| New York's change net of 2024 and the simple mean of the controls | `tenweek-results.txt` | rows "New York net of 2024" and "mean of the four controls" |
| Each control's change net of 2024, in logarithms as in the placebos | `tenweek-results.txt` and `shock-interval-results.txt` | the table by system, and the first table |
| The shares of fast trips before and after, by system | `control-cities-results.txt` | columns `fast_before_pct` and `fast_after_pct` |
| The checks of the street network | `control-cities-results.txt` | last lines |
| The weights of the controls, and the checks of the effect | `tenweek-results.txt` | the checks |
| The window ending on 5 June, electric and classic trips apart, and casual riders | `tenweek-variants-results.txt` | rows "New York net of 2024 and of the controls" |
| The placebos, the two models of the shocks and their intervals (the supplement calls the model of differences "the calculation that assumes permanent shocks" and the model of levels "the calculation that assumes transitory shocks") | `shock-interval-results.txt` | first and second tables, and the lines of the model of levels |
| The interval of the hours | `shock-interval-results.txt`, `hours-interval.csv` | lines "hours" and "the interval of the hours reported" |
| The two ranks | `shock-interval-results.txt` | lines "rank" |
| The rider-hours by band and in all, the counts of trips, and the hours before the citywide rule | `hours-results.txt` | lines by band, "total" and the last lines |
| Electric trips per weekday and the electric share | `usage-results.txt` | "all trips" and the bands |
| The trips moved to classic bicycles | `switching-results.txt` | lines "all bands, percent of members' trips in the year" |
| The slowing of the fastest and the median electric trips on busy routes, and the 90th percentiles of speed | `feasibility-results.txt` | years 2025 and 2024 |
| The monthly shares of fast trips, and the shares at 20, 22, 24 and 25 km/h | `speeds-results.txt` | the monthly table and the last lines |
| The cost of the added time, the break-even, the baseline of harm and the predictions | `safety-results.txt`, `safety.csv` | every line |
| The figure of the comparison with safety | `safety.pdf`, `safety.jpg` | |
| The weekly figures | `weekly-gap.pdf`, `weekly-fast.pdf` and their `.jpg` | |
| The weekly gap and the weekly share of fast trips, by system | `weekly-results.txt` | every line |
| The placebo years, and the shares of fast trips of 2021 to 2023 | `placebo-years.csv` | one row a system-year |
| The monthly count of electric trips | `exposure-results.txt` | every line |
| The steps in the police records at the cap and at the citywide rule | `crash-check-results.txt` | every line |
| The check with one-way streets ridden in their legal direction | the files of a run with `FINDINGS_ONEWAY=1` | as in the main run |
| The effect with straight-line distances | `tenweek-effects.csv`, from a run of `control_cities.py`, `placebo_years.py` and `tenweek_design.py` with `FINDINGS_DISTANCE=straight`; it gives 2.41, 3.11 and 4.15 percent, as the first version did | |

## License

The code is released under the MIT License (see `LICENSE`). The trip records belong to their operators and are
published under each operator's data license. The map data are published under the Open Database License.
