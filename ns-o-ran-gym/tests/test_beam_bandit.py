"""Unit tests for the BEAM bandit (NOMS 2026) reimplementation.

Pure-algorithm tests (no ns-3, no environment) — allowed by the project data
policy: they test code, not results.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

from nsoran.drl.beam import (  # noqa: E402
    BeamBandit,
    BeamConfig,
    beam_components,
    compute_beam_reward,
)
from nsoran.drl.config import N_CELLS, cells_to_action  # noqa: E402


def test_epsilon_schedule_matches_paper():
    cfg = BeamConfig()
    assert cfg.epsilon0 == 1.0 and cfg.epsilon_min == 0.05
    assert cfg.epsilon(0) == pytest.approx(1.0)
    # paper Table I: 1 -> 0.05 over 1000 epochs
    assert cfg.epsilon(1000) == pytest.approx(0.05)
    assert cfg.epsilon(5000) == pytest.approx(0.05)  # clamped
    assert cfg.epsilon(500) > cfg.epsilon(1000) > cfg.epsilon_min


def test_incremental_update_is_running_mean():
    bandit = BeamBandit(BeamConfig(seed=0))
    bits = [1] * N_CELLS
    bandit.update(bits, 1.0)
    assert bandit.counts[0, 1] == 1
    assert bandit.mu[0, 1] == pytest.approx(1.0)
    bandit.update(bits, 0.5)
    # 1/n step size -> mean of the two rewards
    assert bandit.mu[0, 1] == pytest.approx(0.75)
    assert bandit.counts[0, 0] == 0
    assert bandit.mu[0, 0] == 0.0


def test_greedy_eval_follows_argmax_without_updates():
    bandit = BeamBandit(BeamConfig(seed=3))
    bandit.mu[:, 1] = 10.0  # ON clearly better everywhere
    bandit.mu[:, 0] = -10.0
    bandit.epoch = 10_000  # epsilon would be 0.05 in train, 0 in eval
    bits, action = bandit.act(mode="eval")
    assert bits.tolist() == [1] * N_CELLS
    assert action == 127
    assert action == cells_to_action(dict(zip((2, 3, 4, 5, 6, 7, 8), bits.tolist())))
    assert bandit.epoch == 10_000  # eval mode never advances training epoch
    bandit.act(mode="train")
    assert bandit.epoch == 10_001
    bandit.update(bits, -5.0)  # caller must not update in eval; if it does:
    assert bandit.counts[0, 1] == 1  # documented: update only advances played arm


def test_save_load_roundtrip_preserves_state():
    bandit = BeamBandit(BeamConfig(seed=7, epsilon0=0.5))
    bandit.update([1, 0, 1, 0, 1, 0, 1], 0.25)
    bandit.epoch = 4321
    path = Path(__file__).parent / "_beam_state_test.json"
    bandit.save(path)
    restored = BeamBandit.load(path)
    assert restored.epoch == 4321
    assert np.allclose(restored.mu, bandit.mu)
    assert np.array_equal(restored.counts, bandit.counts)
    assert restored.config.seed == 7
    path.unlink()


def test_beam_components_theta_literal():
    # all cells OFF, zero PRB: B_bar=0, sleep_ratio=1 -> raw theta=1.0 -> /2 = 0.5
    comps = beam_components({"bs_on": 0, "throughput": 1.0, "rlf": 0, "es_on_cost": 0},
                            [0.0] * N_CELLS)
    assert comps["theta"] == pytest.approx(0.5)
    # all cells ON at full PRB load: B_bar=1, sleep_ratio=0 -> raw 1.0 -> 0.5
    comps = beam_components({"bs_on": N_CELLS}, [139.0] * N_CELLS)
    assert comps["theta"] == pytest.approx(0.5)
    # all ON at half load: B_bar=0.5, sleep=0 -> raw 0.5 -> 0.25
    comps = beam_components({"bs_on": N_CELLS}, [69.5] * N_CELLS)
    assert comps["theta"] == pytest.approx(0.25)
    # half load, half sleep: B_bar=3/7, sleep=4/7 -> raw 1.0 -> 0.5
    prb = [139.0] * 3 + [0.0] * 4
    comps = beam_components({"bs_on": 3}, prb)
    assert comps["theta"] == pytest.approx(0.5)

    # transport-block denominator variant (literal BEAM Eq. 2)
    tb_vals = [500.0] * N_CELLS
    comps_tb = beam_components({"bs_on": N_CELLS}, tb_vals, denom=1000.0)
    assert comps_tb["theta"] == pytest.approx(0.25)

    with pytest.raises(ValueError, match="positive"):
        beam_components({"bs_on": N_CELLS}, tb_vals, denom=0.0)


def test_load_legacy_bandit_json_without_new_config_fields(tmp_path):
    import json

    legacy = {
        "config": {
            "n_cells": N_CELLS,
            "w_phi": 0.51,
            "w_theta": 0.19,
            "w_psi": 0.2,
            "w_xi": 0.1,
            "prb_max": 139.0,
            "epsilon0": 1.0,
            "epsilon_min": 0.05,
            "decay_epochs": 1000,
            "seed": 0,
            "unknown_legacy_key": 42,
        },
        "mu": [[0.0, 0.1]] * N_CELLS,
        "counts": [[1, 2]] * N_CELLS,
        "epoch": 495,
    }
    p = tmp_path / "legacy_bandit.json"
    p.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = BeamBandit.load(p)
    assert loaded.epoch == 495
    assert loaded.config.theta_metric == "prb"


def test_reward_signs_and_clipping():
    r_max, _ = compute_beam_reward(
        {"phi": 130_258.0, "theta": 0.0, "psi": 0.0, "xi": 0.0}
    )
    r_min, _ = compute_beam_reward(
        {"phi": 0.0, "theta": 1.0, "psi": 100.0, "xi": 100.0}
    )
    assert r_max == pytest.approx(0.51)
    assert r_min == pytest.approx(-0.19 - 0.20 - 0.10)
    # weights match the paper (and Table I PPO-1 of Bordin et al.)
    cfg = BeamConfig()
    assert (cfg.w_phi, cfg.w_theta, cfg.w_psi, cfg.w_xi) == (0.51, 0.19, 0.20, 0.10)
