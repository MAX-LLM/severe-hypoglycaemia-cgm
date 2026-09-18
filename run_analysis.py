from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from shypo_repro.analysis import run_all_analyses
from shypo_repro.data import (
    load_analysis_data,
    load_equal_duration_data,
    sha256,
    validate_expected_counts,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def require_input_files(*paths: Path) -> None:
    missing = [path for path in paths if not path.is_file()]
    if not missing:
        return
    formatted = "\n".join(f"  - {path}" for path in missing)
    raise SystemExit(
        "Required analysis file(s) not found:\n"
        f"{formatted}\n\n"
        "Copy the separately shared files into the data folder, or provide "
        "their locations with --data and --equal-duration-data."
    )


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the severe hypoglycaemia CGM analyses and figures."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data/analysis_data.csv.gz",
        help="Analysis-ready input file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Directory for tables, figures and run metadata.",
    )
    parser.add_argument(
        "--equal-duration-data",
        type=Path,
        default=PROJECT_ROOT / "data/equal_duration_tbr_blocks.csv.gz",
        help="Analysis-ready six-hour TBR block file.",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Run statistical models without drawing figures.",
    )
    return parser.parse_args()


def write_run_manifest(
    data_path: Path, equal_duration_path: Path, output_dir: Path
) -> None:
    packages = ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "matplotlib")
    manifest = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "input_file": data_path.name,
        "input_sha256": sha256(data_path),
        "equal_duration_input_file": equal_duration_path.name,
        "equal_duration_input_sha256": sha256(equal_duration_path),
        "package_versions": {package: version(package) for package in packages},
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = arguments()
    data_path = args.data.resolve()
    equal_duration_path = args.equal_duration_data.resolve()
    output_dir = args.output.resolve()
    require_input_files(data_path, equal_duration_path)
    data = load_analysis_data(data_path)
    equal_duration_data = load_equal_duration_data(equal_duration_path)
    validate_expected_counts(data)
    tables = run_all_analyses(data, output_dir, equal_duration_data)
    if not args.skip_figures:
        from shypo_repro.figures import make_main_figures, make_sample_flow_figure

        make_main_figures(tables, output_dir / "figures")
        make_sample_flow_figure(
            tables["sample_flow.csv"], output_dir / "figures/sample_flow.png"
        )
    write_run_manifest(data_path, equal_duration_path, output_dir)
    print(f"Analysis complete. Results written to {output_dir}")


if __name__ == "__main__":
    main()
