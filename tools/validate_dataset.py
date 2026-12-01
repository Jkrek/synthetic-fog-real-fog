"""Check that a dataset meets the fogbench contract before anyone evaluates on it.

    python tools/validate_dataset.py --images data/dawn/images --ann data/dawn/annotations.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fogbench.data import validate  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--images", required=True)
p.add_argument("--ann", required=True)
args = p.parse_args()

errors, warnings, summary = validate(args.ann, args.images)
for w in warnings:
    print("warning:", w)
for e in errors:
    print("ERROR:", e)
if summary:
    print(json.dumps(summary, indent=2))
print("FAILED" if errors else "OK: dataset meets the contract")
sys.exit(1 if errors else 0)
