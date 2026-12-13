"""Compare run databases in one HTML page of charts.

    PYTHONPATH=src python scripts/report.py fanout-1.7b.db fanout-4b.db
    PYTHONPATH=src python scripts/report.py fanout-*.db --out report.html

Open the HTML file in a browser. Run it again after every new run.
"""

import argparse
import sys

from query_fanout_lab.report import MAX_RUNS, build_html, load_run


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("databases", nargs="+", help="run databases, for example fanout-1.7b.db fanout-4b.db")
    parser.add_argument("--out", default="report.html")
    args = parser.parse_args()

    runs = []
    for path in args.databases:
        try:
            run = load_run(path)
        except FileNotFoundError:
            print(f"skipped {path}: file not found")
            continue
        if run is None:
            print(f"skipped {path}: no question with both a fan-out and a baseline answer yet")
            continue
        runs.append(run)
    if not runs:
        print("nothing to report")
        return 1
    if len(runs) > MAX_RUNS:
        print(f"only the first {MAX_RUNS} runs are shown")

    page = build_html(runs)  # build first, so a failure never leaves an empty file behind
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {args.out} with {min(len(runs), MAX_RUNS)} run(s): {', '.join(r['label'] for r in runs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
