"""BEAM: Energy-Efficient O-RAN Control with Multi-Agent Multi-Armed Bandits.

Faithful reimplementation of the NOMS 2026 paper (Ahmad, Raftopoulos,
Schembra) on top of our ns-3/ns-O-RAN environment:

- ``C`` independent two-armed bandits (one per controlled NR RU/cell), acting
  concurrently at every E2 epoch (100 ms);
- empirical-mean incremental update with step size ``1/n`` (paper Eq. 6-7),
  applied only to the arm each RU played;
- decaying epsilon-greedy sampler (paper Eq. 8):
  ``eps_t = max(eps_min, eps_0 * exp(-kappa * t))`` with the paper schedule
  ``eps_0=1 -> eps_min=0.05`` over ``decay_epochs=1000`` epochs, uniform
  tie-breaks;
- shared scalar reward (paper Eq. 4) computed from the same KPM totals the
  environment already exposes::

      r(t) = w_phi * PHI - w_theta * THETA - w_psi * PSI - w_xi * XI

  with the paper weights ``0.51 / 0.19 / 0.20 / 0.10`` (identical to Table I
  PPO-1 of Bordin et al.), where

  - ``PHI`` is the aggregate downlink throughput;
  - ``THETA`` is the augmented scheduling load of paper Eq. 1-2:
    ``mean_c(B_c / B_max) + sleep_ratio`` with ``B_max = 139`` PRBs — already
    dimensionless in ``[0, 2]``, scaled by ``1/2`` here (documented choice) so
    every component lives in ``[0, 1]`` under the shared normalization;
  - ``PSI`` is the aggregate RLF count;
  - ``XI`` is the aggregate activation cost ``sum_c delta_c`` (the paper Eq. 3
    is the same exponential dwell-time cost ``0.9 ** (0.01 * T_on_ms)`` already
    implemented in the environment).

``PHI``/``PSI``/``XI`` are normalized to ``[0, 1]`` with the *uniform quantile*
scale measured on our real ns-3 runs (``reward_calibration_d1d3`` quantiles,
:data:`DEFAULT_QUANTILES`); ``THETA`` is dimensionless by construction.  This
keeps the comparison to Bordin et al. apples-to-apples: same weights, same
normalization family, only the learner changes (bandit vs. offline DRL).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .config import CELL_IDS, N_CELLS, cells_to_action

#: Uniform-quantile scale (p0, p100) of the raw reward components.  These values were
#: measured on the runs of the deprecated uplink scenario (``trafficModel=4``); they are
#: kept only as a placeholder for the unit tests.  For the paper scenario
#: (``trafficModel=5``, downlink) always pass ``--quantiles-file`` with the scale measured
#: on the baseline runs of the same scenario (``deriva_valores.py`` writes that file).
DEFAULT_QUANTILES: dict[str, tuple[float, float]] = {
    "phi": (0.0, 130_258.0),   # aggregate DL throughput (bytes per indication)
    "psi": (0.0, 44.0),        # aggregate RLF count per indication
    "xi": (0.0, 6.3),          # aggregate dwell-time activation cost
}


@dataclass
class BeamConfig:
    """Parameters of the BEAM bandit (paper Table I defaults)."""

    n_cells: int = N_CELLS
    w_phi: float = 0.51
    w_theta: float = 0.19
    w_psi: float = 0.20
    w_xi: float = 0.10
    prb_max: float = 139.0
    theta_metric: str = "prb"
    tb_max: float = 1000.0
    epsilon0: float = 1.0
    epsilon_min: float = 0.05
    decay_epochs: int = 1000
    seed: int = 0

    @property
    def kappa(self) -> float:
        """Exponential decay rate so that ``eps_0 * exp(-kappa * T) = eps_min``."""

        return math.log(self.epsilon0 / self.epsilon_min) / self.decay_epochs

    def epsilon(self, epoch: int) -> float:
        """Paper Eq. 8 exploration schedule at global epoch ``epoch``."""

        return max(self.epsilon_min, self.epsilon0 * math.exp(-self.kappa * epoch))


class BeamBandit:
    """C independent two-armed (sleep/active) incremental-mean bandits."""

    def __init__(self, config: Optional[BeamConfig] = None) -> None:
        self.config = config or BeamConfig()
        self.mu = np.zeros((self.config.n_cells, 2), dtype=float)
        self.counts = np.zeros((self.config.n_cells, 2), dtype=np.int64)
        self.epoch = 0
        self._rng = np.random.default_rng(self.config.seed)

    # -- acting -------------------------------------------------------------

    def act(self, *, mode: str = "train") -> tuple[np.ndarray, int]:
        """Joint action for the current epoch.

        ``mode='train'`` follows the decaying epsilon-greedy schedule (paper
        Eq. 8, uniform tie-breaks); ``mode='eval'`` is the greedy policy with
        no exploration and no further updates.
        """

        epsilon = self.config.epsilon(self.epoch) if mode == "train" else 0.0
        bits = np.empty(self.config.n_cells, dtype=int)
        for cell in range(self.config.n_cells):
            if self._rng.random() < epsilon:
                bits[cell] = int(self._rng.integers(0, 2))
            else:
                # argmax with uniform tie-break
                best = np.flatnonzero(self.mu[cell] == self.mu[cell].max())
                bits[cell] = int(self._rng.choice(best)) if best.size > 1 else int(best[0])
        if mode == "train":
            self.epoch += 1
        return bits, cells_to_action(dict(zip(CELL_IDS, (int(b) for b in bits))))

    # -- learning (paper Eq. 6-7) --------------------------------------------

    def update(self, bits: Sequence[int], reward: float) -> None:
        """Incremental mean update, only for the arms that were played."""

        for cell, bit in enumerate(bits):
            self.counts[cell, bit] += 1
            step = 1.0 / self.counts[cell, bit]
            self.mu[cell, bit] += step * (reward - self.mu[cell, bit])

    # -- persistence ---------------------------------------------------------

    def save(self, path: Path | str) -> None:
        payload = {
            "config": asdict(self.config),
            "mu": self.mu.tolist(),
            "counts": self.counts.tolist(),
            "epoch": int(self.epoch),
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "BeamBandit":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {field.name for field in fields(BeamConfig)}
        cfg_values = {
            k: v for k, v in payload.get("config", {}).items() if k in known
        }
        bandit = cls(BeamConfig(**cfg_values))
        bandit.mu = np.asarray(payload["mu"], dtype=float)
        bandit.counts = np.asarray(payload["counts"], dtype=np.int64)
        bandit.epoch = int(payload["epoch"])
        return bandit


# ---------------------------------------------------------------------------
# Reward (paper Eq. 4)
# ---------------------------------------------------------------------------

def beam_components(
    totals: Mapping[str, Any],
    prb_used_per_cell: Sequence[float],
    *,
    denom: float = 139.0,
) -> dict[str, float]:
    """Raw BEAM components from the environment's ``raw_kpms``.

    ``totals`` is ``info["raw_kpms"]["totals"]`` (throughput/rlf/es_on_cost/
    bs_on) and ``prb_used_per_cell`` is the per-cell scheduling load vector
    (scheduled PRBs normalised by ``139.0``, or ``tb_total`` normalised by
    ``tb_max`` when ``theta_metric="tb"``).
    """

    n = len(prb_used_per_cell)
    if n == 0:
        raise ValueError("prb_used_per_cell must have one entry per cell")
    if float(denom) <= 0.0:
        raise ValueError("denom must be positive")
    b_bar = sum(float(v) for v in prb_used_per_cell) / n / float(denom)
    sleep_ratio = 1.0 - float(totals.get("bs_on", n)) / n
    theta = b_bar + sleep_ratio  # paper Eq. 1-2, dimensionless in [0, 2]
    return {
        "phi": float(totals.get("throughput", 0.0)),
        "theta": theta / 2.0,  # documented choice: bring Eq. 1-2 to [0, 1]
        "psi": float(totals.get("rlf", 0.0)),
        "xi": float(totals.get("es_on_cost", 0.0)),
    }


def _uniform(value: float, scale: tuple[float, float]) -> float:
    low, high = scale
    if high <= low:
        return 0.0
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def compute_beam_reward(
    components: Mapping[str, float],
    quantiles: Optional[Mapping[str, tuple[float, float]]] = None,
    weights: Optional[BeamConfig] = None,
) -> tuple[float, dict[str, float]]:
    """Paper Eq. 4 on normalized components; returns ``(r, normalized)``."""

    weights = weights or BeamConfig()
    quantiles = quantiles or DEFAULT_QUANTILES
    normalized = {
        "phi": _uniform(components["phi"], quantiles["phi"]),
        "theta": float(np.clip(components["theta"], 0.0, 1.0)),
        "psi": _uniform(components["psi"], quantiles["psi"]),
        "xi": _uniform(components["xi"], quantiles["xi"]),
    }
    reward = (
        weights.w_phi * normalized["phi"]
        - weights.w_theta * normalized["theta"]
        - weights.w_psi * normalized["psi"]
        - weights.w_xi * normalized["xi"]
    )
    return reward, normalized
