"""Run all stages, or train offline from the included cycle table."""
import argparse
import hashlib
import subprocess
import sys
from urllib.request import urlopen

from prepare import ROOT, RAW, SOURCE, BLOBS


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for cell, expected in BLOBS.items():
        path = RAW / f"{cell}.mat"
        if path.exists():
            continue  # prepare.py verifies every local input before processing
        print(f"Downloading {path.name}", flush=True)
        with urlopen(SOURCE + path.name, timeout=120) as response:
            content = response.read()
        header = f"blob {len(content)}\0".encode()
        if hashlib.sha1(header + content).hexdigest() != expected:
            raise ValueError(f"Unexpected source file for {cell}")
        with path.open("xb") as stream:
            stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true",
                        help="Only train on the bundled feature table. Skip raw-data checks, noise and plots.")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation.")
    args = parser.parse_args()
    if args.offline:
        steps = ["train.py"]
    else:
        fetch()
        steps = ["prepare.py", "train.py", "voltage_test.py", "check_models.py"]
        if not args.no_plots:
            steps.extend(["charts.py", "model_charts.py"])
    for script in steps:
        print(f"\nRunning {script}", flush=True)
        subprocess.run([sys.executable, script], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
