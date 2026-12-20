#!/bin/sh
# Run every program of the release in order. Run it from the folder of this file:
#
#     sh run_all.sh
#
# The locations of the raw trip files, the working data and the results are set in config.py or by the environment
# variables FINDINGS_RAW, FINDINGS_WORK, FINDINGS_OSM, FINDINGS_CRASH and FINDINGS_OUT. The Python interpreter is "python" unless PYTHON is set.
# The extraction steps and the programs that keep stores of routes skip every month or system-year whose working data
# already exist. exposure.py reads raw files on every run. The check against the police crash records
# (crash_build.py and crash_check.py) is not run here; see README.md.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
OUTDIR=$("$PY" -c "import config; print(config.OUT)")

run() {   # the program and the file that receives its printed results
    echo "$(date +%H:%M:%S) $1"
    "$PY" "$1" > "$OUTDIR/$2"
}

echo "$(date +%H:%M:%S) extract.py"
"$PY" extract.py 202403 202404 202405 202406 202407 202408 202409 \
    202503 202504 202505 202506 202507 202508 202509
echo "$(date +%H:%M:%S) extract_all.py"
"$PY" extract_all.py 202311 202312 202401 202402 202403 202404 202405 202406 202407 202408 202409 202410 202411 \
    202412 202501 202502 202503 202504 202505 202506 202507 202508 202509 202510 202511 202512 202601 202602 \
    202603 202604 202605 202606 202607 202608 202609

run control_cities.py control-cities-results.txt
run placebo_years.py placebo-years-results.txt
run tenweek_variants.py tenweek-variants-results.txt
run tenweek_design.py tenweek-results.txt
run stations.py stations-results.txt
run hours.py hours-results.txt
run switching.py switching-results.txt
run shock_interval.py shock-interval-results.txt
run exposure.py exposure-results.txt
run safety.py safety-results.txt
run usage.py usage-results.txt
run feasibility.py feasibility-results.txt
run speeds.py speeds-results.txt
run weekly.py weekly-results.txt
echo "$(date +%H:%M:%S) done"
