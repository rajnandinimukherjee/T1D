"""Copy the shipped per-subject parameter JSONs into doc/figures/subjects/."""

import shutil
from pathlib import Path

SOURCE = Path("/Users/rmukherj/Work/T1D/AZTID/Optimized CBG Model Parameters")
DEST = Path(__file__).resolve().parents[1] / "figures" / "subjects"

DEST.mkdir(parents=True, exist_ok=True)
copied = 0
for path in sorted(SOURCE.glob("Subject *.json")):
    shutil.copy2(path, DEST / path.name)
    copied += 1
summary = SOURCE / "fit_summary.json"
if summary.is_file():
    shutil.copy2(summary, DEST.parent / "fit_summary.json")
print(f"copied {copied} subject files and the summary into {DEST}")
