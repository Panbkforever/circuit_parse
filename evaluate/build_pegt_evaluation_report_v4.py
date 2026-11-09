"""Render only the five public PEGT metrics without re-scoring inputs."""
import argparse
from pathlib import Path

from pegt_five_metrics import load, write_outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--manual-json", type=Path)
    parser.add_argument("--baseline-json", type=Path, help="Compatibility option; historical baselines are not public metrics")
    parser.add_argument("--metrics-json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_outputs(args.report_json, args.output, args.manual_json, args.metrics_json)


if __name__ == "__main__":
    main()
