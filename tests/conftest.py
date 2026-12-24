"""Settings of the tests. Every folder of config.py points to a temporary folder, so a test never reads or writes the
real data or results. Distances are straight lines, except in the test of the street network."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="findings-tests-"))
for name in ("RAW", "WORK", "OSM", "OUT"):
    (TMP / name).mkdir()
    os.environ[f"FINDINGS_{name}"] = str(TMP / name)
os.environ["FINDINGS_DISTANCE"] = "straight"
os.environ["FINDINGS_ONEWAY"] = "0"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
