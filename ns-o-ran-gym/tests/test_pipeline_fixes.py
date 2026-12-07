"""Tests for the 2026-12-02 pipeline, CMDP, BEAM and state-calibration fixes.

Uses fake datalakes (``setup_sim=False``) and tiny synthetic batches strictly as
code-level unit tests (no ns-3 simulation is executed and no scientific metric
is claimed).
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
_EXAMPLES = _REPO_ROOT / "examples"
_SCRIPTS = _REPO_ROOT / "scripts"
for _p in (str(_SRC), str(_EXAMPLES), str(_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from environments.es_env import (  # noqa: E402
    CELL_IDS,
    STATE_DIM,
    EnergySavingEnv,
    MinMaxNormalizer,
    build_observation,
    cell_kpis_from_dataframe,
)
from nsoran.datalake import SQLiteDatabaseAPI  # noqa: E402
from nsoran.drl.config import STATE_DIM_COMPACT70  # noqa: E402
from nsoran.drl.offline import (  # noqa: E402
    OfflineDataset,
    OfflineReplayEnv,
    save_offline_dataset,
    synthetic_dataset,
)
from nsoran.drl.real_data import (  # noqa: E402
    dataset_from_ns3_run,
    raw_observations_from_ns3_runs,
)

TIMESTAMP0 = 1_700_000_000_100


def _make_populated_run(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    dl = SQLiteDatabaseAPI(str(directory), 3)
    timestamps = [TIMESTAMP0 + i * 100 for i in range(6)]
    lines = ["timestamp,cellId,hoAllowed"]
    for idx, ts in enumerate(timestamps):
        for cell in CELL_IDS:
            state = 0 if (idx == 2 and cell == 8) else 1
            lines.append(f"{ts},{cell},{state}")
            thr = (80_000.0 + 10_000.0 * idx) if state else 0.0
            dl.insert_du(
                {
                    "timestamp": ts,
                    "ueImsiComplete": cell * 10,
                    "nrCellId": cell,
                    "TB.TotNbrDl.1": 400.0 + 10 * idx,
                    "TB.TotNbrDlInitial.64Qam": 120.0,
                    "TB.TotNbrDlInitial.Qpsk": 20.0,
                    "TB.TotNbrDlInitial.16Qam": 30.0,
                    "RRU.PrbUsedDl": 50.0,
                    "QosFlow.PdcpPduVolumeDL_Filter": thr,
                }
            )
            dl.insert_gnb_cu_cp(
                {
                    "timestamp": ts,
                    "ueImsiComplete": cell * 10,
                    "cellId": cell,
                    "L3 serving SINR": 8.0,
                }
            )
    conn = sqlite3.connect(directory / "database.db")
    cur = conn.cursor()
    cur.execute(
        "CREATE TABLE IF NOT EXISTS bsState "
        "(timestamp INTEGER, ueImsiComplete INTEGER, cellId INTEGER, state INTEGER)"
    )
    cur.execute(
        "CREATE TABLE IF NOT EXISTS grafana "
        "(timestamp INTEGER, ueImsiComplete INTEGER, time_grafana INTEGER, step INTEGER,"
        " throughput REAL, en_cons REAL, rlf REAL, on_cost REAL, reward REAL)"
    )
    for idx, ts in enumerate(timestamps):
        for cell in CELL_IDS:
            state = 0 if (idx == 2 and cell == 8) else 1
            cur.execute("INSERT INTO bsState VALUES (?, ?, ?, ?)", (ts, None, cell, state))
        cur.execute(
            "INSERT INTO grafana VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ts, None, ts, idx + 1, 500_000.0, 900.0, 0.0, 1.0, 0.2),
        )
    conn.commit()
    conn.close()
    (directory / "EsActions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def test_es_env_exposes_tb_total_without_changing_obs_85():
    rows = []
    for idx, cell in enumerate(CELL_IDS):
        rows.append(
            {
                "ueImsiComplete": f"ue-{cell}",
                "nrCellId": cell,
                "QosFlow.PdcpPduVolumeDL_Filter": 50_000.0,
                "TB.TotNbrDl.1": 320.0 + idx,
                "RRU.PrbUsedDl": 40.0,
                "TB.TotNbrDlInitial.Qpsk": 10.0,
                "TB.TotNbrDlInitial.16Qam": 10.0,
                "TB.TotNbrDlInitial.64Qam": 30.0,
                "L3 serving SINR": 5.0,
            }
        )
    cell_df = cell_kpis_from_dataframe(pd.DataFrame(rows), timestamp=TIMESTAMP0)
    assert cell_df.loc[2, "tb_total"] == pytest.approx(320.0)
    assert build_observation(cell_df, {c: 1 for c in CELL_IDS}).shape == (STATE_DIM,)

    env = EnergySavingEnv(
        ns3_path="",
        scenario_configuration={"simTime": [10], "ues": [1], "indicationPeriodicity": [0.1]},
        output_folder=".",
        optimized=False,
        setup_sim=False,
    )
    raw = env._build_raw_kpms(
        cell_df,
        build_observation(cell_df, {c: 1 for c in CELL_IDS}),
        {c: 1 for c in CELL_IDS},
        TIMESTAMP0,
        TIMESTAMP0,
        {"bsstate_timestamp_unix": TIMESTAMP0},
    )
    assert raw["cells"]["2"]["tb_total"] == pytest.approx(320.0)


def test_fit_state_calibration_and_dataset_roundtrip(tmp_path):
    import fit_state_calibration

    run_dir = _make_populated_run(tmp_path / "run_cal")
    cfg = {"simTime": [10], "ues": [1], "indicationPeriodicity": [0.1]}
    raw_obs = raw_observations_from_ns3_runs([run_dir], scenario_configuration=cfg)
    assert raw_obs.shape == (6, STATE_DIM)

    cal_path = tmp_path / "state_cal.npz"
    rc = fit_state_calibration.main(
        ["--run-dir", str(run_dir), "--output", str(cal_path)]
    )
    assert rc == 0 and cal_path.is_file()
    loaded_norm = MinMaxNormalizer.load(str(cal_path))
    assert len(loaded_norm.feature_names) == STATE_DIM

    ds70 = dataset_from_ns3_run(
        run_dir,
        scenario_configuration=cfg,
        state_variant="compact",
        state_calibration_file=cal_path,
    )
    assert ds70.observations.shape == (6, STATE_DIM_COMPACT70)
    assert ds70.metadata["state_calibration_file"] == str(cal_path.resolve())
    # Throughput feature (col 0) is no longer compressed near zero.
    assert float(ds70.observations[:, 0].max()) > 0.5


def test_compact70_train_evaluate_and_checkpoint_autodetect(tmp_path):
    pytest.importorskip("torch")
    from nsoran.drl import evaluate, train

    ds70 = synthetic_dataset(num_transitions=48, episode_length=12, obs_dim=70, seed=11)
    ds70.raw_components = np.ones((48, 5), dtype=np.float32)
    ds70.metadata["state_variant"] = "compact"
    cal_file = tmp_path / "dummy_state_cal.npz"
    MinMaxNormalizer().save(str(cal_file))
    ds70.metadata["state_calibration_file"] = str(cal_file)

    ds_path = tmp_path / "ds70.npz"
    save_offline_dataset(ds_path, ds70)

    out_iql = tmp_path / "iql70"
    parser = train.build_parser()
    args = parser.parse_args(
        [
            "--algo", "ppo",
            "--agent", "PPO-2",
            "--dataset", str(ds_path),
            "--output-dir", str(out_iql),
            "--total-timesteps", "6",
            "--batch-size", "8",
            "--eval-freq", "3",
            "--min-timesteps", "1",
            "--device", "cpu",
            "--quiet",
        ]
    )
    summary = train._run(args)
    assert summary["iql_config"]["obs_dim"] == 70
    assert summary["iql_config"]["state_variant"] == "compact"
    assert summary["iql_config"]["state_calibration_file"] == str(cal_file)

    # extract_step_metrics succeeds with raw_kpms on compact70 and raises without info.
    ok_metrics = evaluate.extract_step_metrics(
        np.zeros(70, dtype=np.float32),
        {"raw_kpms": {"totals": {"throughput": 10.0, "energy": 5.0, "rlf": 1.0, "es_on_cost": 2.0, "bs_on": 6.0}}},
    )
    assert ok_metrics["throughput"] == pytest.approx(10.0)
    with pytest.raises(ValueError, match="85"):
        evaluate.extract_step_metrics(np.zeros(70, dtype=np.float32), {})

    # Auto-detection of state_variant / state_calibration_file / skip_build for ns-3 env kwargs.
    eval_args = evaluate._build_parser().parse_args(
        ["--algo", "iql", "--model", str(out_iql / "best_model.pt"), "--skip-build"]
    )
    env_kwargs = evaluate._environment_model_kwargs(eval_args)
    assert env_kwargs["state_variant"] == "compact"
    assert env_kwargs["state_calibration_file"] == str(cal_file)
    assert env_kwargs["skip_build"] is True

    # Offline replay evaluation of compact70 checkpoint runs cleanly.
    res = evaluate.evaluate_policy(
        "iql",
        out_iql / "best_model.pt",
        OfflineReplayEnv(ds70, mode="deterministic", seed=0),
        episodes=1,
    )
    assert res.episodes[0].steps == 12


def test_canonical_iql_no_early_stop_and_legacy_v1_load(tmp_path):
    torch = pytest.importorskip("torch")
    from nsoran.drl.iql import IQLAgent, IQLConfig, train_iql

    cfg = IQLConfig(hidden_dims=(16, 16), batch_size=8, device="cpu", seed=0)
    agent = IQLAgent(cfg)
    assert hasattr(agent, "q1_target") and hasattr(agent, "q2_target")
    assert not hasattr(agent, "value_target")
    assert hasattr(agent, "q_optimizer") and hasattr(agent, "v_optimizer") and hasattr(agent, "policy_optimizer")

    batch = {
        "observations": np.random.rand(8, 85).astype(np.float32),
        "actions": np.random.randint(0, 128, size=8),
        "rewards": np.random.randn(8).astype(np.float32),
        "next_observations": np.random.rand(8, 85).astype(np.float32),
        "terminals": np.zeros(8, dtype=np.float32),
    }
    q_t_before = agent.q_values(batch["observations"], target=True).clone()
    agent.update(batch)
    q_online = agent.q_values(batch["observations"], target=False)
    q_t_after = agent.q_values(batch["observations"], target=True)
    assert not torch.allclose(q_online, q_t_after)
    assert not torch.allclose(q_t_before, q_t_after)

    # Load mocked v1 checkpoint without q1_target/q2_target state dicts.
    v1_path = tmp_path / "v1.pt"
    torch.save(
        {
            "format_version": 1,
            "algo": "iql",
            "config": cfg.as_dict(),
            "q1_state_dict": agent.q1.state_dict(),
            "q2_state_dict": agent.q2.state_dict(),
            "value_state_dict": agent.value.state_dict(),
            "policy_state_dict": agent.policy.state_dict(),
            "value_target_state_dict": agent.value.state_dict(),
            "global_step": 1,
        },
        v1_path,
    )
    loaded = IQLAgent.load(v1_path)
    assert torch.allclose(
        loaded.q_values(batch["observations"], target=False),
        loaded.q_values(batch["observations"], target=True),
    )

    # early_stop=False runs full requested_steps and bounds lambda_history length.
    ds = synthetic_dataset(num_transitions=48, episode_length=12, seed=4)
    ds.raw_components = np.ones((len(ds), 5), dtype=np.float32)
    ds.raw_components[:, 0] = 50_000.0
    summary = train_iql(
        ds,
        iql_config=IQLConfig(
            hidden_dims=(16, 16),
            batch_size=8,
            device="cpu",
            seed=0,
            qos_throughput_min=100_000.0,
            qos_lambda_lr=0.01,
        ),
        output_dir=tmp_path / "no_es",
        total_timesteps=20,
        eval_freq=5,
        min_timesteps=5,
        patience=1,
        early_stop=False,
        verbose=0,
    )
    assert summary["completed_steps"] == 20
    assert summary["early_stopped"] is False
    assert len(summary["qos"]["lambda_history"]) <= 6


def test_safe_iql_cost_critic_filter_and_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from nsoran.drl.iql import IQLAgent, IQLConfig

    cfg = IQLConfig(
        hidden_dims=(16, 16),
        batch_size=8,
        device="cpu",
        seed=0,
        gamma=0.99,
        qos_throughput_min=100.0,
        qos_lambda_init=0.5,
        qos_lambda_lr=0.1,
        qos_lambda_max=10.0,
        qos_tolerance=0.05,
        use_cost_critic=True,
        cost_tau=0.3,
        safe_action_filter=True,
    )
    agent = IQLAgent(cfg)
    raw_comp = np.zeros((8, 5), dtype=np.float32)
    raw_comp[:4, 0] = 0.0    # violation cost = 1.0
    raw_comp[4:, 0] = 200.0  # feasible cost = 0.0
    batch = {
        "observations": np.random.rand(8, 85).astype(np.float32),
        "actions": np.random.randint(0, 128, size=8),
        "rewards": np.zeros(8, dtype=np.float32),
        "next_observations": np.random.rand(8, 85).astype(np.float32),
        "terminals": np.zeros(8, dtype=np.float32),
        "raw_components": raw_comp,
    }
    # Safe-IQL preserves reward target (does not subtract lambda * cost in _to_tensors).
    tensors = agent._to_tensors(batch)
    assert torch.allclose(tensors["rewards"], torch.zeros(8))

    losses = agent.compute_losses(batch)
    assert {"qc_loss", "vc_loss", "policy_expected_cost"} <= set(losses)
    agent.update(batch)

    # Verify safe action filter respects QoS feasibility and lowest-cost fallback.
    obs = np.zeros(85, dtype=np.float32)
    with torch.no_grad():
        for net in (agent.policy, agent.qc1_target, agent.qc2_target):
            for p in net.parameters():
                p.zero_()
        # Make action 5 highest policy logit, but high cost (> 0.05 after *0.01 -> >5.0)
        # Action 12 has second highest logit and low cost (feasible <= 0.05).
        agent.policy[-1].bias[5] = 10.0
        agent.policy[-1].bias[12] = 5.0
        agent.qc1_target[-1].bias.fill_(20.0)
        agent.qc2_target[-1].bias.fill_(20.0)
        agent.qc1_target[-1].bias[12] = 1.0
        agent.qc2_target[-1].bias[12] = 1.0
        assert agent.act(obs) == 12

        # If ALL actions exceed tolerance, fallback picks minimum cost action (action 7).
        agent.qc1_target[-1].bias.fill_(50.0)
        agent.qc2_target[-1].bias.fill_(50.0)
        agent.qc1_target[-1].bias[7] = 10.0
        agent.qc2_target[-1].bias[7] = 10.0
        assert agent.act(obs) == 7

    ckpt = agent.save(tmp_path / "safe.pt")
    loaded = IQLAgent.load(ckpt)
    assert loaded.act(obs) == 7


def test_barrier_dataset_rescoring_resets_window_per_episode(tmp_path):
    pytest.importorskip("torch")
    from nsoran.drl import train

    # Episode 0 starts high, Episode 1 starts low (window must reset between episodes).
    ds = synthetic_dataset(num_transitions=6, episode_length=3, seed=1)
    assert ds.episode_ids.tolist() == [0, 0, 0, 1, 1, 1]
    ds.reward_components = np.array(
        [[0.5, 0.4, 0.1, 0.2, 0.8]] * 6, dtype=np.float32
    )
    ds.raw_components = np.array(
        [
            [200.0, 900.0, 0.0, 1.0, 7.0],
            [200.0, 900.0, 0.0, 1.0, 7.0],
            [200.0, 900.0, 0.0, 1.0, 7.0],
            [10.0, 900.0, 0.0, 1.0, 7.0],
            [10.0, 900.0, 0.0, 1.0, 7.0],
            [10.0, 900.0, 0.0, 1.0, 7.0],
        ],
        dtype=np.float32,
    )
    rescored = ds.with_barrier_rewards("PPO-2", tau_sla=100.0, gate_window=10)
    # Episode 0: gate open (gate=1 -> PPO-2 = 0.4*0.5 - 0.4*0.4 - 0.1*0.1 - 0.1*0.2 - 0.4*0.8 = -0.31)
    assert rescored.rewards[0] == pytest.approx(-0.31, abs=1e-5)
    # Episode 1: window resets -> avg is 10 < 100 -> gate closed (0.4*0.5 - 0.1*0.1 - 0.1*0.2 = 0.17)
    assert rescored.rewards[3] == pytest.approx(0.17, abs=1e-5)

    # train._run(--cmdp-mode barrier) succeeds when --qos-throughput-min is supplied.
    ds_path = tmp_path / "barrier_ds.npz"
    save_offline_dataset(ds_path, ds)
    args = train.build_parser().parse_args(
        [
            "--algo", "ppo",
            "--agent", "PPO-2",
            "--dataset", str(ds_path),
            "--output-dir", str(tmp_path / "barrier_run"),
            "--cmdp-mode", "barrier",
            "--qos-throughput-min", "100",
            "--gate-window", "3",
            "--gate-temperature", "10",
            "--total-timesteps", "4",
            "--batch-size", "4",
            "--eval-freq", "4",
            "--min-timesteps", "1",
            "--device", "cpu",
            "--quiet",
        ]
    )
    summary = train._run(args)
    assert summary["cmdp_mode"] == "barrier"
    assert summary["barrier"]["gate_temperature"] == pytest.approx(10.0)


def test_summarize_tierM_paired_seed_deltas_and_tab_i_labels(tmp_path, monkeypatch):
    import summarize_tierM as stm

    fake_eval = tmp_path / "eval/tabela_i_tierM"
    fake_ao = tmp_path / "baselines"
    for s in (555, 556):
        (fake_ao / f"always_on_seed{s}/u{s}").mkdir(parents=True)
        (fake_ao / f"always_on_seed{s}/u{s}/database.db").write_text("", encoding="utf-8")
        (fake_ao / f"always_on_seed{s}/u{s}/bsState.txt").write_text("h\n" * 705, encoding="utf-8")

        (fake_eval / f"ppo_1_s0_r{s}/r{s}").mkdir(parents=True)
        (fake_eval / f"ppo_1_s0_r{s}/r{s}/database.db").write_text("", encoding="utf-8")
        (fake_eval / f"ppo_1_s0_r{s}/r{s}/bsState.txt").write_text("h\n" * 705, encoding="utf-8")

    def fake_run_metrics(dirs, config):
        s_path = str(dirs[0])
        # Seed 555: AO thr=1000, E=1000; agent thr=1000 (0%), E=800 (20% saving)
        # Seed 556: AO thr=500, E=800;   agent thr=500 (0%),  E=640 (20% saving)
        if "always_on_seed555" in s_path:
            return {"throughput_mean": 1000.0, "energy_mean": 1000.0, "rlf_mean": 5.0, "rlf_max": 10.0, "pdcp_latency_p95": 50.0, "bs_on_mean": 7.0}
        if "always_on_seed556" in s_path:
            return {"throughput_mean": 500.0, "energy_mean": 800.0, "rlf_mean": 5.0, "rlf_max": 10.0, "pdcp_latency_p95": 50.0, "bs_on_mean": 7.0}
        if "r555" in s_path:
            return {"throughput_mean": 1000.0, "energy_mean": 800.0, "rlf_mean": 5.0, "rlf_max": 10.0, "pdcp_latency_p95": 50.0, "bs_on_mean": 5.0}
        return {"throughput_mean": 500.0, "energy_mean": 640.0, "rlf_mean": 5.0, "rlf_max": 10.0, "pdcp_latency_p95": 50.0, "bs_on_mean": 5.0}

    monkeypatch.setattr(stm, "RAIZ", tmp_path)
    monkeypatch.setattr(stm, "EVAL_TAB_I", fake_eval)
    monkeypatch.setattr(stm, "EVAL_SEEDS", [555, 556])
    monkeypatch.setattr(stm, "run_metrics", fake_run_metrics)

    ref = stm.reference({})
    assert set(ref["by_seed"]) == {555, 556}
    # Pooled ref thr = 750, but paired seed-by-seed gives exact 0% dThr on BOTH 555 and 556!
    table = "\n".join(stm.section_eval_tab_i({}, ref))
    assert "| PPO-1 | 0 | 2 |" in table
    assert "| +0.0 ± 0.0 | +20.0 ± 0.0 |" in table


def test_tier_m_progresso_counts_phase1_and_phase2_unique_jobs(tmp_path, capsys):
    import tier_m_progresso as tmp_mod

    ds = tmp_path / "dataset_runs"

    def make_run(rel: str, lines: int, with_db: bool = True) -> None:
        run_dir = ds / rel
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "bsState.txt").write_text("h\n" * lines, encoding="utf-8")
        if with_db:
            (run_dir / "database.db").write_text("", encoding="utf-8")

    # 1. Phase-1 depth-2 complete job + older aborted attempt -> 1 complete, 0 partial
    make_run("keep_seed1000/u0", lines=120, with_db=True)
    make_run("keep_seed1000/u1", lines=705, with_db=True)

    # 2. Phase-2 depth-3 complete jobs (uniform and xi) -> 2 more complete
    make_run("static/static_4_2_0_1_seed4000/u1", lines=708, with_db=True)
    make_run("dynamic_xi1/dynamic_3_2_0_2_seed5100/u1", lines=708, with_db=True)

    # 3. Incomplete job with two partial attempts -> 1 partial
    make_run("random_seed2033/u1", lines=113, with_db=True)
    make_run("random_seed2033/u2", lines=113, with_db=True)

    # 4. Job with >= 700 lines in bsState.txt but missing database.db -> 1 partial
    make_run("random_seed2034/u1", lines=705, with_db=False)

    # 5. Archived run under '_' directory -> ignored
    make_run("_abortados/old_seed1/u1", lines=705, with_db=True)

    counts = tmp_mod.contar_progresso(tmp_path)
    assert counts["completos"] == 3
    assert counts["parciais"] == 2

    planejados = counts["planejados"]
    rc1 = tmp_mod.main(["--raiz", str(tmp_path)])
    assert rc1 == 0
    out1 = capsys.readouterr().out.strip()
    assert out1 == f"completos=3 parciais=2 planejados={planejados}"

    rc2 = tmp_mod.main(["--raiz", str(tmp_path), "--campo", "completos"])
    assert rc2 == 0
    out2 = capsys.readouterr().out.strip()
    assert out2 == "3"
