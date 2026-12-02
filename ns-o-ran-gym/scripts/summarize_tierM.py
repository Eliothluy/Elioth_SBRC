#!/usr/bin/env python3
"""Resumo automatico dos treinos e avaliacoes do Tier M (dataset_tierM_final.npz).

Quatro secoes, todas a partir de artefatos no disco:
  1. Tabela I do artigo base (IQL PPO-1..5 + REM-DQN/CQL) treinada no Tier M;
  2. grade CMDP (lambda x piso de SLA x seeds) treinada no Tier M;
  3. avaliacoes live (ns-3, seeds 555-559) dos agentes da Tabela I vs Always-On, por
     seed de treino;
  4. avaliacoes live dos agentes do CMDP (nossa proposta) vs Always-On.

As secoes 1 e 2 sao CARACTERIZACAO OFFLINE da politica (que acoes ela escolhe
sobre estados reais do dataset). Nao sao medida de desempenho: o estado
seguinte sob a acao da politica so existe na simulacao (secoes 3 e 4).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for sub in ("src", "examples"):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

from compare_runs import run_metrics  # noqa: E402
from nsoran.drl.config import select_state_features  # noqa: E402
from nsoran.drl.iql import IQLAgent  # noqa: E402
from nsoran.drl.real_data import (  # noqa: E402
    load_scenario_config,
    raw_reward_components_from_ns3_runs,
)
from nsoran.drl.rem_dqn import REMDQNAgent  # noqa: E402

import os  # noqa: E402

RAIZ = REPO / os.environ.get("DL_ROOT", "examples/output/dl_v2")
DATASET = RAIZ / "dataset_tierM_final.npz"
TAB_I = RAIZ / "training/tabela_i_tierM"
GRID = RAIZ / "training/cmdp_final"
GRID_FINO = RAIZ / "training/cmdp_fino"
EVAL_TAB_I = RAIZ / "eval/tabela_i_tierM"
EVAL_CMDP = RAIZ / "eval/cmdp_live"
OUT = RAIZ / "tierM_SUMMARY.md"

# Pisos de vazao = delta * mu_AO, derivados das linhas de base do cenario corrigido
# (deriva_valores.py -> sla_values.json); o piso primario vem primeiro.
def _pisos() -> tuple[float, ...]:
    arquivo = RAIZ / "sla_values.json"
    if arquivo.is_file():
        sla = json.loads(arquivo.read_text(encoding="utf-8"))
        primario = sla["pisos_vazao_BporInd"][f"{sla['delta_primario']:g}"]
        return (float(primario),) + tuple(float(v) for v in sla["pisos_vazao_BporInd"].values() if v != primario)
    return ()
TAUS = _pisos()
TAU_MAIN = TAUS[0] if TAUS else 0.0
LAMBDAS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
# 2ª etapa da grade: a transição colapso -> nunca desligar aconteceu entre 0 e 0,5.
LAMBDAS_FINO = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
SEEDS = [0, 1, 2]
EVAL_SEEDS = [555, 556, 557, 558, 559]
# Criterio de outage: media <= mu+1sigma do Always-On e maximo <= o maior maximo do
# Static (4,2,0,1), ambos derivados das linhas de base (deriva_valores.py -> sla_values.json).
def _limites_outagem() -> tuple[float | None, float | None]:
    arquivo = RAIZ / "sla_values.json"
    if not arquivo.is_file():
        return None, None
    lim = json.loads(arquivo.read_text(encoding="utf-8")).get("limites_outagem", {})
    return lim.get("media"), lim.get("maximo")


KAPPA_MEAN, KAPPA_MAX = _limites_outagem()
MIN_EVALS_FOR_VERDICT = 5
T9 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
AGENTS = [("ppo_1", "PPO-1"), ("ppo_2", "PPO-2"), ("ppo_3", "PPO-3"),
          ("ppo_4", "PPO-4"), ("ppo_5", "PPO-5"), ("dqn", "DQN (REM+CQL)")]


def load_any(path: Path):
    try:
        return IQLAgent.load(path)
    except ValueError:
        return REMDQNAgent.load(path)


def characterize(path: Path, sample: np.ndarray, violating: np.ndarray) -> dict:
    try:
        agent = load_any(path)
        obs_in = sample
        if sample.shape[1] != agent.config.obs_dim:
            if sample.shape[1] == 85:
                obs_in = np.asarray(
                    select_state_features(sample, agent.config.state_variant),
                    dtype=np.float32,
                )
            else:
                return {
                    "error": (
                        f"obs_dim mismatch dataset={sample.shape[1]} "
                        f"model={agent.config.obs_dim}"
                    )
                }
        acts = np.array([int(agent.act(o)) for o in obs_in])
    except Exception as exc:  # modelo ausente ou incompativel: registra e segue
        return {"error": f"{type(exc).__name__}: {exc}"[:120]}
    cells_on = np.array([bin(a).count("1") for a in acts])
    return {
        "all_on_pct": 100.0 * float((acts == 127).mean()),
        "unique": int(len(np.unique(acts))),
        "cells_on_mean": float(cells_on.mean()),
        "cells_on_violating": float(cells_on[violating].mean()),
        "cells_on_ok": float(cells_on[~violating].mean()),
    }


def mean_of(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def fmt_mean(values, fmt: str = "{:.1f}") -> str:
    m = mean_of(values)
    return fmt.format(m) if m is not None else "—"


def fmt_ic95(values, fmt: str = "{:+.1f}") -> str:
    """media +- IC95 (t de Student); so a media com menos de 2 valores."""
    values = [v for v in values if v is not None]
    if not values:
        return "—"
    text = fmt.format(float(np.mean(values)))
    if len(values) < 2:
        return text
    half = T9[min(len(values), 5)] * float(np.std(values, ddof=1)) / np.sqrt(len(values))
    return f"{text} ± {half:.1f}"


def lambdas_do_piso(tau: float) -> list[float]:
    """A grade fina (multas entre 0 e 0,5) só foi treinada no piso primário."""
    return sorted(LAMBDAS + LAMBDAS_FINO) if tau == TAU_MAIN else LAMBDAS


def pasta_modelo(tau: float, lam: float, seed: int) -> Path:
    nome = f"PPO-2_lambda{lam:g}_s{seed}"
    primeira = GRID / f"tau{tau:g}" / nome
    return primeira if primeira.is_dir() else GRID_FINO / f"tau{tau:g}" / nome


def complete_run_dirs(parent: Path) -> list[Path]:
    """Pastas de run com database.db E bsState.txt com >= 700 linhas.

    O ns-3 as vezes encerra com erro depois de gravar todos os dados; a
    checagem por conteudo aceita esses runs e descarta os truncados.
    """
    dirs = []
    for db in parent.glob("*/database.db"):
        state = db.parent / "bsState.txt"
        try:
            if state.is_file() and sum(1 for _ in state.open()) >= 700:
                dirs.append(db.parent)
        except OSError:
            continue
    return sorted(dirs)


def reference(config: dict):
    by_seed = {}
    all_dirs = []
    for s in EVAL_SEEDS:
        s_dirs = complete_run_dirs(RAIZ / f"baselines/always_on_seed{s}")
        if s_dirs:
            by_seed[s] = run_metrics(s_dirs, config)
            all_dirs.extend(s_dirs)
    dirs = sorted(set(all_dirs))
    if not dirs:
        return None
    return {**run_metrics(dirs, config), "n_runs": len(dirs), "by_seed": by_seed}


def deltas(metrics: dict, ref: dict) -> tuple[float, float]:
    d_thr = 100.0 * (metrics["throughput_mean"] - ref["throughput_mean"]) / ref["throughput_mean"]
    saving = 100.0 * (ref["energy_mean"] - metrics["energy_mean"]) / ref["energy_mean"]
    return d_thr, saving


def section_tabela_i(sample: np.ndarray, violating: np.ndarray) -> list[str]:
    out = ["## 1. Tabela I do artigo base, treinada no dataset do Tier M", "",
           "Caracterização offline sobre 2.000 estados reais (amostra fixa, igual para",
           "todos os modelos). Não é medida de desempenho.", "",
           "| agente | treinos | passos (mín–máx) | tudo ligado (%) | ações distintas | células ligadas (média) | ligadas se o estado viola o piso | ligadas se cumpre |",
           "|---|---|---|---|---|---|---|---|"]
    for folder, label in AGENTS:
        chars, steps, n = [], [], 0
        for seed in SEEDS:
            base = TAB_I / folder / f"s{seed}"
            if not (base / "training_summary.json").is_file() or not (base / "best_model.pt").is_file():
                continue
            n += 1
            info = json.loads((base / "training_summary.json").read_text())
            steps.append(int(info.get("completed_steps", 0)))
            chars.append(characterize(base / "best_model.pt", sample, violating))
        ok = [c for c in chars if "error" not in c]
        rng = f"{min(steps)}–{max(steps)}" if steps else "—"
        out.append(
            f"| {label} | {n}/3 | {rng} | {fmt_mean([c['all_on_pct'] for c in ok])} | "
            f"{fmt_mean([c['unique'] for c in ok], '{:.0f}')} | "
            f"{fmt_mean([c['cells_on_mean'] for c in ok], '{:.2f}')} | "
            f"{fmt_mean([c['cells_on_violating'] for c in ok], '{:.2f}')} | "
            f"{fmt_mean([c['cells_on_ok'] for c in ok], '{:.2f}')} |")
    return out


def section_grid(sample: np.ndarray, violating_by_tau: dict) -> list[str]:
    out = ["", "## 2. Grade CMDP / Safe-IQL / Barrier treinada no Tier M", "",
           "Caracterização offline (média de 3 seeds de treino). `viola` / `cumpre` usa os",
           "estados abaixo / acima do piso da própria linha. Não é medida de desempenho.", "",
           "| piso τ (bytes/indicação) | variante / λ | treinos | tudo ligado (%) | ações distintas | células ligadas (média) | ligadas se o estado viola o piso | ligadas se cumpre |",
           "|---|---|---|---|---|---|---|---|"]
    any_row = False
    for tau in TAUS:
        variants: list[tuple[str, list[Path]]] = [
            (
                f"{lam:g}",
                [pasta_modelo(tau, lam, seed) for seed in SEEDS],
            )
            for lam in lambdas_do_piso(tau)
        ]
        if tau == TAU_MAIN:
            for tag, label in (("safe_iql", "safe_iql"), ("barrier", "barrier")):
                variants.append(
                    (
                        label,
                        [GRID / f"tau{tau:g}" / f"PPO-2_{tag}_s{seed}" for seed in SEEDS],
                    )
                )
        for vlabel, paths in variants:
            chars, n = [], 0
            for base in paths:
                if not (base / "training_summary.json").is_file() or not (base / "best_model.pt").is_file():
                    continue
                n += 1
                chars.append(characterize(base / "best_model.pt", sample, violating_by_tau[tau]))
            if n == 0:
                continue
            any_row = True
            ok = [c for c in chars if "error" not in c]
            out.append(
                f"| {tau:g} | {vlabel} | {n}/3 | {fmt_mean([c['all_on_pct'] for c in ok])} | "
                f"{fmt_mean([c['unique'] for c in ok], '{:.0f}')} | "
                f"{fmt_mean([c['cells_on_mean'] for c in ok], '{:.2f}')} | "
                f"{fmt_mean([c['cells_on_violating'] for c in ok], '{:.2f}')} | "
                f"{fmt_mean([c['cells_on_ok'] for c in ok], '{:.2f}')} |")
    if not any_row:
        out.append("| — | — | 0 | — | — | — | — | — |")
    return out


def collect_eval(label: str, root: Path, config: dict, ref: dict, tau: float | None = None) -> dict:
    """Agrega todas as avaliacoes `<label>_r<seed>` (deltas pareados seed-a-seed)."""
    acc = {"n": 0, "thr": [], "d_thr": [], "d_e": [], "viol": [], "o_mean": [], "o_max": [],
           "p95": [], "bs_on": []}
    by_seed_ref = ref.get("by_seed", {})
    for seed in EVAL_SEEDS:
        dirs = complete_run_dirs(root / f"{label}_r{seed}")
        if not dirs:
            continue
        metrics = run_metrics(dirs, config)
        acc["n"] += 1
        acc["thr"].append(metrics["throughput_mean"])
        acc["bs_on"].append(metrics["bs_on_mean"])
        seed_ref = by_seed_ref.get(seed, ref)
        d_thr, d_e = deltas(metrics, seed_ref)
        acc["d_thr"].append(d_thr)
        acc["d_e"].append(d_e)
        acc["o_mean"].append(metrics["rlf_mean"])
        acc["o_max"].append(metrics["rlf_max"])
        acc["p95"].append(metrics["pdcp_latency_p95"])
        if tau is not None:
            thr = np.asarray(raw_reward_components_from_ns3_runs(dirs, scenario_configuration=config)["throughput"], dtype=float)
            acc["viol"].append(100.0 * float((thr < tau).mean()) if thr.size else None)
    return acc


def section_eval_tab_i(config: dict, ref: dict | None) -> list[str]:
    out = ["", "## 3. Artigo base: agentes da Tabela I avaliados ao vivo (ns-3)", "",
           "Δ pareado seed-a-seed em % relativo ao Always-On (média ± IC95); economia positiva = poupa. Uma linha",
           "por seed de treino; `aval.` é o número de seeds de avaliação da linha.", "",
           "| agente | seed de treino | aval. | vazão (bytes/indicação) | Δ vazão (%) | economia de energia (%) "
           "| outage médio | outage máx. (UEs) | latência p95 (ms) | células ligadas |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    if ref is None:
        return out + ["Referência Always-On não encontrada."]
    out.append(f"| Always-On (referência, {ref['n_runs']} seeds) | — | — | {ref['throughput_mean']:,.0f} | 0 | 0 | "
               f"{ref['rlf_mean']:.2f} | {ref['rlf_max']:.0f} | {ref['pdcp_latency_p95']:.1f} | {ref['bs_on_mean']:.2f} |")
    for folder, label in AGENTS:
        for tseed in SEEDS:
            rotulo = f"{folder}_s{tseed}"
            acc = collect_eval(rotulo, EVAL_TAB_I, config, ref)
            if acc["n"] == 0:
                continue
            out.append(f"| {label} | {tseed} | {acc['n']} | {fmt_mean(acc['thr'], '{:,.0f}')} | "
                       f"{fmt_ic95(acc['d_thr'])} | {fmt_ic95(acc['d_e'])} | "
                       f"{fmt_mean(acc['o_mean'], '{:.2f}')} | {fmt_mean(acc['o_max'], '{:.0f}')} | "
                       f"{fmt_mean(acc['p95'])} | {fmt_mean(acc['bs_on'], '{:.2f}')} |")
    return out


def section_eval_cmdp(config: dict, ref: dict | None) -> list[str]:
    out = ["", "## 4. Nossa proposta: agentes do CMDP / Safe-IQL / Barrier avaliados ao vivo (ns-3)", "",
           "Δ pareado seed-a-seed em % relativo ao Always-On (média das seeds de avaliação ± IC95).",
           "`abaixo do piso` = indicações com vazão abaixo do τ da linha.",
           "`cumpre` = economia ≥ 10%, Δ vazão ≥ −10%, outage médio ≤ "
           + (f"{KAPPA_MEAN:g} UEs e outage máx. ≤ {KAPPA_MAX:g} UEs" if KAPPA_MEAN is not None
              else "limites ainda não derivados (`sla_values.json`)")
           + f", exigindo as {MIN_EVALS_FOR_VERDICT} seeds de avaliação.", "",
           "| piso τ | variante / λ | seed de treino | aval. | Δ vazão (%) | economia de energia (%) | abaixo do piso (%) | outage médio | outage máx. (UEs) | latência p95 (ms) | cumpre |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    if ref is None:
        return out + ["Referência Always-On não encontrada."]
    any_row = False
    for tau in TAUS:
        variants: list[tuple[str, str]] = [
            (f"{lam:g}", f"tau{tau:g}_lam{lam:g}") for lam in lambdas_do_piso(tau)
        ]
        if tau == TAU_MAIN:
            variants.extend([
                ("safe_iql", f"tau{tau:g}_safe_iql"),
                ("barrier", f"tau{tau:g}_barrier"),
            ])
        for vlabel, prefix in variants:
            for tseed in SEEDS:
                acc = collect_eval(f"{prefix}_s{tseed}", EVAL_CMDP, config, ref, tau)
                if acc["n"] == 0:
                    continue
                any_row = True
                e_m, t_m, o_m = mean_of(acc["d_e"]), mean_of(acc["d_thr"]), mean_of(acc["o_mean"])
                if acc["n"] < MIN_EVALS_FOR_VERDICT:
                    verdict = "ainda não decide"
                else:
                    dentro = (KAPPA_MEAN is not None and o_m <= KAPPA_MEAN
                              and max(acc["o_max"]) <= KAPPA_MAX)
                    verdict = "sim" if (e_m >= 10 and t_m >= -10 and dentro) else "não"
                out.append(
                    f"| {tau:g} | {vlabel} | {tseed} | {acc['n']} | {fmt_ic95(acc['d_thr'])} | "
                    f"{fmt_ic95(acc['d_e'])} | {fmt_mean(acc['viol'])} | {fmt_mean(acc['o_mean'], '{:.2f}')} | "
                    f"{fmt_mean(acc['o_max'], '{:.0f}')} | {fmt_mean(acc['p95'], '{:.0f}')} | {verdict} |")
    if not any_row:
        out.append("| — | — | — | 0 | — | — | — | — | — | — | — |")
    return out


def main() -> int:
    if not DATASET.is_file():
        print(f"dataset ausente: {DATASET}")
        return 1
    data = np.load(DATASET, allow_pickle=True)
    obs = data["observations"]
    raw_thr = data["raw_components"][:, 0]
    idx = np.linspace(0, len(obs) - 1, 2000).astype(int)
    sample = obs[idx]
    thr_sample = raw_thr[idx]

    violating_by_tau = {tau: thr_sample < tau for tau in TAUS}
    viol_main = violating_by_tau[TAU_MAIN]
    n_eps = len(set(data["episode_ids"].tolist()))

    config = load_scenario_config(
        REPO / "src/environments/scenario_configurations/paper_es_use_case.json")
    ref = reference(config)

    pisos_txt = ", ".join(f"{tau:g}" for tau in TAUS) if TAUS else "ainda não derivados"
    lines = ["# Resultados do Tier M — resumo automático", "",
             f"Dataset: {len(obs):,} transições, {n_eps} episódios reais do ns-3, "
             f"{len(np.unique(data['actions']))} ações distintas observadas.",
             f"Pisos de vazão (δ·μ_AO, bytes/indicação): {pisos_txt}; primário {TAU_MAIN:g}.",
             f"Amostra de caracterização: 2.000 estados; {100 * viol_main.mean():.1f}% deles ficam "
             f"abaixo do piso primário.", "",
             "Cenário corrigido (`trafficModel=5`, downlink). Valores do SLA em "
             "`sla_values.json` (procedência em `experiment-configs/sla_grounding.md`).", ""]
    lines += section_tabela_i(sample, viol_main)
    lines += section_grid(sample, violating_by_tau)
    lines += section_eval_tab_i(config, ref)
    lines += section_eval_cmdp(config, ref)
    lines += ["", "Gerado por `summarize_tierM.py`."]

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
