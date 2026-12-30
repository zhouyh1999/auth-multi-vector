"""Publish a fresh R4 fixture and run the independent regression from the repository root."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def run(command, output=None):
    print("+", *command, flush=True)
    if output is None:
        subprocess.run(command, check=True)
    else:
        with output.open("xb") as stream:
            subprocess.run(command, check=True, stdout=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new output directory")
    parser.add_argument("--toolchain", help="Rustup toolchain, e.g. 1.91.1")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    dst = args.directory.resolve()
    dst.mkdir(parents=True, exist_ok=False)
    src = dst / "synthetic"
    py = [sys.executable, "-B"]
    cargo = ["cargo"]
    if args.toolchain:
        cargo.append("+" + args.toolchain)
    cargo += ["run", "--release", "--locked", "--offline", "-j", "4", "-p", "gem-v2-e2e"]
    run(py + ["tools/make_integrated_fixture.py", src])
    for stage in ("publish", "run"):
        run(cargo + ["--bin", "gem-integrated", "--", stage, src / (stage + ".json")])
    run(py + ["tools/summarize_integrated.py", src / "requests.jsonl", src / "summary.json"])
    run(py + ["tools/check_r4_report.py", src / "requests.jsonl"], dst / "report-check.json")
    run(cargo + ["--example", "r4_observe", "--", src], dst / "observations.jsonl")
    run(py + ["tools/review_r4.py", dst])


if __name__ == "__main__":
    main()
