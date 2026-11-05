"""Set the locations of the data, which every program shares.

RAW holds the public trip files as downloaded (see README.md for the layout). WORK holds the working data that the
programs build from them: the extracted trips and the stores of trips by route. OUT receives every result. Each location
can be set by an environment variable; otherwise it is a folder of this repository:

    FINDINGS_RAW    the raw trip files              (default: data/raw)
    FINDINGS_WORK   the working data                (default: data/work)
    FINDINGS_OUT    the results                     (default: outputs)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = Path(os.environ.get("FINDINGS_RAW", ROOT / "data" / "raw"))
WORK = Path(os.environ.get("FINDINGS_WORK", ROOT / "data" / "work"))
OUT = Path(os.environ.get("FINDINGS_OUT", ROOT / "outputs"))
OUT.mkdir(parents=True, exist_ok=True)
