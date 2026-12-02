#!/usr/bin/env python3
"""Fit the feature-wise min-max state normaliser on real ns-3 runs.

Without a fitted state calibration file, :class:`EnergySavingEnv` uses the
generous fallback bounds in ``_DEFAULT_KPI_RANGES``, which compress several
real features (such as ``throughput_dl``, ``ee_ratio``, and ``tb_64qam``) below
``0.04``.  Fitting quantiles strictly on the training split removes that
compression without peeking at validation/test runs.

Usage::

    python examples/fit_state_calibration.py \
        --runs-dir examples/output/dl_v2/baselines \
        --output examples/output/dl_v2/state_calibration.npz
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np  # noqa: E402

from _model_cli import (  # noqa: E402
    add_environment_model_arguments,
    model_from_args,
)
from environments.es_env import (  # noqa: E402
    N_CELLS,
    STATE_FEATURE_NAMES,
    STATE_FEATURES_PER_CELL,
    MinMaxNormalizer,
    default_state_ranges,
    max_cell_power_w,
)
from nsoran.drl.real_data import (  # noqa: E402
    load_scenario_config,
    raw_observations_from_ns3_runs,
)

DEFAULT_CONFIG = (
    _REPO_ROOT / "src/environments/scenario_configurations/paper_es_use_case.json"
)

_FIXED_RANGES: dict[str, tuple[float, float]] = {
    "cell_state": (0.0, 1.0),
    "es_on_cost": (0.0, 1.0),
    "tb_64qam_ratio": (0.0, 1.0),
    "prb_percentage": (0.0, 100.0),
    "rlf_percentage": (0.0, 100.0),
}


def _find_run_dirs(root: Path) -> list[Path]:
    if (root / "database.db").is_file():
        return [root]
    return sorted(
        child.parent
        for child in root.rglob("database.db")
        if child.parent.is_dir()
    )


def _has_indications(run_dir: Path) -> bool:
    try:
        conn = sqlite3.connect(f"file:{run_dir / 'database.db'}?mode=ro", uri=True)
    except sqlite3.Error:
        return False
    try:
        for table in ("grafana", "du"):
            try:
                count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            except sqlite3.Error:
                continue
            if count:
                return True
        return False
    finally:
        conn.close()


def fit_state_ranges(
    raw_obs: np.ndarray,
    *,
    low_quantile: float = 0.0,
    high_quantile: float = 0.995,
    energy_max: float | None = None,
) -> dict[str, tuple[float, float]]:
    """Compute per-feature ``(low, high)`` bounds from raw 85-dim observations."""

    if not 0.0 <= float(low_quantile) < float(high_quantile) <= 1.0:
        raise ValueError(
            "quantiles must satisfy 0.0 <= low_quantile < high_quantile <= 1.0"
        )
    array = np.asarray(raw_obs, dtype=float)
    if array.ndim != 2 or array.shape[1] != len(STATE_FEATURE_NAMES):
        raise ValueError(
            f"expected shape [N, {len(STATE_FEATURE_NAMES)}], got {array.shape}"
        )

    defaults = default_state_ranges(energy_max=energy_max)
    ranges: dict[str, tuple[float, float]] = {}

    for index, name in enumerate(STATE_FEATURE_NAMES):
        if name == "bs_on":
            ranges[name] = (0.0, float(N_CELLS))
            continue
        base_feature = name.rsplit("_", 1)[0]
        if base_feature in _FIXED_RANGES:
            ranges[name] = _FIXED_RANGES[base_feature]
            continue

        col = array[:, index]
        col = col[np.isfinite(col)]
        if col.size == 0:
            ranges[name] = defaults[name]
            continue

        low = float(np.quantile(col, float(low_quantile)))
        high = float(np.quantile(col, float(high_quantile)))
        if float(low_quantile) == 0.0 and base_feature != "energy":
            low = min(0.0, low)
        if not (math.isfinite(low) and math.isfinite(high) and high > low):
            ranges[name] = defaults[name]
        else:
            ranges[name] = (low, high)

    return ranges


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fit_state_calibration.py",
        description=(
            "Fit the 85-feature MinMaxNormalizer calibration on real ns-3 runs."
        ),
    )
    parser.add_argument(
        "--run-dir", action="append", default=[], help="A run folder (repeatable)."
    )
    parser.add_argument(
        "--runs-dir", default=None, help="Folder that contains the run folders."
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional campaign manifest.json (uses only status='ok' runs).",
    )
    parser.add_argument(
        "--output", default="state_calibration.npz", help="Output .npz path."
    )
    parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG), help="Scenario JSON of the runs."
    )
    parser.add_argument(
        "--low-quantile",
        type=float,
        default=0.0,
        help="Lower quantile used for open-ended KPMs (default: 0.0).",
    )
    parser.add_argument(
        "--high-quantile",
        type=float,
        default=0.995,
        help="Upper quantile used for open-ended KPMs (default: 0.995).",
    )
    add_environment_model_arguments(parser)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    run_dirs: list[Path] = []

    def add_runs(paths: list[Path]) -> None:
        for path in paths:
            if path not in run_dirs:
                run_dirs.append(path)

    for item in args.run_dir:
        path = Path(item)
        if not path.is_dir():
            print(f"error: --run-dir is not a directory: {path}", file=sys.stderr)
            return 2
        add_runs(_find_run_dirs(path))
    if args.runs_dir:
        root = Path(args.runs_dir)
        if not root.is_dir():
            print(f"error: --runs-dir does not exist: {root}", file=sys.stderr)
            return 2
        add_runs(_find_run_dirs(root))
    if args.manifest:
        manifest_path = Path(args.manifest)
        if not manifest_path.is_file():
            print(f"error: --manifest does not exist: {manifest_path}", file=sys.stderr)
            return 2
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for job in manifest.get("jobs", []):
            if str(job.get("status", "")).lower() != "ok":
                continue
            for raw_path in job.get("run_dirs") or []:
                candidate = Path(raw_path)
                if not candidate.is_absolute():
                    for base in (_REPO_ROOT, _REPO_ROOT.parent):
                        resolved = base / candidate
                        if (resolved / "database.db").is_file():
                            candidate = resolved
                            break
                if (candidate / "database.db").is_file():
                    add_runs([candidate])

    if not run_dirs:
        print("error: no run folders given", file=sys.stderr)
        return 2

    run_dirs = [d for d in run_dirs if _has_indications(d)]
    if not run_dirs:
        print("error: none of the given runs holds an E2 indication", file=sys.stderr)
        return 2

    config = load_scenario_config(args.config) if args.config else None
    if config is None:
        config = {"simTime": [10], "ues": [9], "indicationPeriodicity": [0.1]}
    model = model_from_args(args)
    energy_max = (
        max_cell_power_w(model.power_model) if model.energy_model == "watts" else None
    )

    print(
        f"Fitting state calibration on {len(run_dirs)} run(s) "
        f"(q=[{args.low_quantile:g}, {args.high_quantile:g}], model={model.summary()}) ..."
    )
    raw_obs = raw_observations_from_ns3_runs(
        run_dirs,
        scenario_configuration=config,
        model=model,
    )
    ranges = fit_state_ranges(
        raw_obs,
        low_quantile=args.low_quantile,
        high_quantile=args.high_quantile,
        energy_max=energy_max,
    )
    normalizer = MinMaxNormalizer(ranges, feature_names=STATE_FEATURE_NAMES)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    normalizer.save(str(output))

    print(f"Wrote {output} ({raw_obs.shape[0]} indications x {raw_obs.shape[1]} features)")
    for feature in STATE_FEATURES_PER_CELL:
        idxs = [i for i, n in enumerate(STATE_FEATURE_NAMES) if n.rsplit("_", 1)[0] == feature]
        lows = [normalizer.min_[i] for i in idxs]
        highs = [normalizer.max_[i] for i in idxs]
        print(
            f"  {feature:<16} low_mean={np.mean(lows):.4g}  "
            f"high_mean={np.mean(highs):.4g}  high_max={np.max(highs):.4g}"
        )
    print(f"  {'bs_on':<16} low_mean={normalizer.min_[-1]:.4g}  high_mean={normalizer.max_[-1]:.4g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
