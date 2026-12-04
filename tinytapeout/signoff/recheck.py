"""Repeat detailed routing, extraction and signoff from the released physical checkpoint."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="new directory for the LibreLane run")
parser.add_argument("--pdk-root", type=Path, default=os.environ.get("PDK_ROOT"))
args = parser.parse_args()
if not args.pdk_root:
    parser.error("provide --pdk-root or set PDK_ROOT to the directory containing gf180mcuD")
output = args.output.resolve()
if output.exists():
    parser.error("choose a new output directory to preserve earlier runs")
output.mkdir(parents=True)
root = Path(__file__).resolve().parent
checkpoint = root / "checkpoint"
with tempfile.TemporaryDirectory() as temp:
    temp = Path(temp)
    state = {"metrics": {}}
    for view, name in json.loads((checkpoint / "views.json").read_text()).items():
        target = temp / name
        with gzip.open(checkpoint / (name + ".gz"), "rb") as source, target.open("wb") as dest:
            shutil.copyfileobj(source, dest)
        state[view] = str(target)
    initial = temp / "state.json"
    initial.write_text(json.dumps(state))
    subprocess.run([
        "librelane", "-j", "2", "--manual-pdk", "--pdk-root", str(args.pdk_root.resolve()),
        "-p", "gf180mcuD", "--design-dir", str(root), "--run-tag", "recheck", "--force-run-dir", str(output),
        "--from", "OpenROAD.DetailedRouting", "-i", str(initial), "--full", str(root / "config.json"),
    ], check=True)
metrics = json.loads((output / "final/metrics.json").read_text())
for key in ("route__drc_errors", "magic__drc_error__count", "design__lvs_error__count",
            "antenna__violating__nets", "antenna__violating__pins"):
    if metrics[key] != 0:
        raise SystemExit(f"{key} = {metrics[key]}")
for corner in json.loads((root / "config.json").read_text())["STA_CORNERS"]:
    for base in ("design__max_fanout_violation__count", "design__max_cap_violation__count",
                 "design__max_slew_violation__count", "timing__setup_vio__count", "timing__hold_vio__count"):
        key = f"{base}__corner:{corner}"
        if metrics[key] != 0:
            raise SystemExit(f"{key} = {metrics[key]}")
print(f"Signoff passed. Results are in {output / 'final'}")
