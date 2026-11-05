# Code for "Will Slower Shared Electric Bicycles Cost Riders Time or Trips? Evidence from New York City"

This repository holds the code that computes every number of the paper "Will Slower Shared Electric Bicycles Cost
Riders Time or Trips? Evidence from New York City" and of its supplemental information. On 20 June 2025 New York City
lowered the speed at which the motor of Citi Bike's electric bicycles stops assisting the rider, from 29 to 24 km/h
(18 to 15 mph). The paper compares the gap between electric and classic trip times on the same routes in New York with
four other bike-share systems of the same operator, in the ten weeks before and after the change and against the same
weeks of 2024. It then converts the effect into rider-hours a year and measures whether riders kept using electric
bicycles.

The code reads only the public trip records of the five systems. It needs no other data.

## Requirements

The programs were run with Python 3.14.7 and the packages in `requirements.txt` (numpy, pandas, scipy, matplotlib and
pyarrow). Install them with

    pip install -r requirements.txt

A full run reads about 30 GB of zipped trip files, writes about 5.5 GB of working data and needs about 8 GB of
memory.

## Settings

`config.py` sets three folders. Each can be changed by an environment variable.

| Setting | Environment variable | Default | Contents |
|---|---|---|---|
| `RAW` | `FINDINGS_RAW` | `data/raw` | the raw trip files, as downloaded |
| `WORK` | `FINDINGS_WORK` | `data/work` | the working data that the programs build |
| `OUT` | `FINDINGS_OUT` | `outputs` | every result |

The folders `data` and `outputs` are not part of the repository.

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

## Running the programs

`run_all.sh` runs every program in order and writes the printed results of each into `OUT`:

    sh run_all.sh

The programs can also be run one at a time, in this order. The times are those of one run on a desktop computer, with the
raw files on a network drive. The whole run took 43 minutes, and a second run, with the working data in place, took 9
minutes.

| Step | Program | What it does | Time |
|---|---|---|---|
| 1 | `extract.py` | extracts members' weekday trips in New York, March to September of 2024 and 2025, into `WORK/trips` | 4 minutes |
| 2 | `extract_all.py` | extracts all trips in New York, November 2023 to September 2026, into `WORK/trips-all` | 9 minutes |
| 3 | `control_cities.py` | builds the routes of the five systems in 2024 to 2026 and the shares of fast trips | 8 minutes |
| 4 | `placebo_years.py` | builds the routes of 2021 to 2023 | 5 minutes |
| 5 | `tenweek_variants.py` | the variants of the design: the earlier window, electric and classic trips apart, casual riders | 9 minutes |
| 6 | `tenweek_design.py` | the effect of the lower speed, its bootstrap intervals and its checks | 6 seconds |
| 7 | `stations.py` | the coordinates of New York's stations from the trip records | 20 seconds |
| 8 | `hours.py` | the added rider-hours from July 2025 to June 2026 | 1 minute |
| 9 | `switching.py` | the trips that moved from electric to classic bicycles | 3 minutes |
| 10 | `shock_interval.py` | the placebos, the intervals with system-year shocks and the rank tests | 10 seconds |
| 11 | `usage.py` | electric trips per weekday and the electric share | 1 minute |
| 12 | `feasibility.py` | Figure 1, and the slowing of the fastest and the median electric trips on busy routes | 1 minute |
| 13 | `speeds.py` | the monthly share of fast trips | 3 minutes |

Steps 3, 4 and 5 read the raw files once and keep what they need in a store in `WORK`. A later run reuses the store and
takes less than a minute. Steps 1 and 2 skip every month that is already extracted. Each program reads only the outputs of
the steps before it.

The bootstrap and every other random draw use fixed seeds, so a run gives the same numbers every time.

## Where each number is

| Number in the paper or the supplement | File in `OUT` | Where in the file |
|---|---|---|
| The effect, 2.4, 3.1 and 4.1 percent, and its bootstrap intervals (Table 2) | `tenweek-results.txt` | rows "the effect" |
| New York's change net of 2024 and the simple mean of the controls, with intervals (Table 1) | `tenweek-results.txt` | rows "New York net of 2024" and "mean of the four controls" |
| Each control's change net of 2024, with intervals (Table 1) | `control-cities-results.txt` | second table |
| The shares of fast trips before and after (Table 1, and the rank test) | `control-cities-results.txt` | columns `fast_before_pct` and `fast_after_pct` of 2025 |
| The weights of the controls (supplement) | `tenweek-results.txt` | the checks, row "net of the controls weighted by precision" |
| The controls weighted equally, the mean of 2024 and 2026 as the base year, New York 2026 less 2024, and each control left out (supplement) | `tenweek-results.txt` | the checks |
| The window ending on 5 June, electric and classic trips apart, and casual riders (supplement) | `tenweek-variants-results.txt` | rows "New York net of 2024 and of the controls" |
| The placebos (Table S1) | `shock-interval-results.txt` | first table |
| The intervals with system-year shocks (Table 2), the shock standard deviations and the placebo counts | `shock-interval-results.txt` | second table |
| The intervals with 4 degrees of freedom (supplement) | `shock-interval-results.txt` | line "the same interval with 4 degrees of freedom" |
| The interval of the hours, with shocks that move together and with independent shocks | `shock-interval-results.txt` | line "hours" |
| The check of the hours interval on the scale of hours | `shock-interval-results.txt` | line "check" |
| The two rank tests | `shock-interval-results.txt` | lines "rank test" |
| The rider-hours by band and in all, about 181,000 (Table 2) | `hours-results.txt` | lines by band and "total" |
| The seconds per member trip, the counts of trips, and the totals with casual riders at no effect and at the full effect (supplement) | `hours-results.txt` | last lines |
| Electric trips per weekday and the electric share, for all trips and by distance | `usage-results.txt` | "all trips" and the bands |
| The trips moved to classic bicycles, ten weeks on weekdays and six weeks on all days, against 2024 and 2026 | `switching-results.txt` | lines "all bands, percent of members' trips in the year" |
| Figure 1, the share of fast trips on weekdays before and after, the 90th percentiles of speed, and the slowing of the fastest and the median electric trips on busy routes (supplement) | `feasibility.pdf`, `feasibility-results.txt` | years 2025 and 2024 |
| The monthly shares of fast trips (supplement) | `speeds-results.txt` | column `electric_fast20_pct` |

## License

The code is released under the MIT License (see `LICENSE`). The trip records belong to their operators and are
published under each operator's data license.
