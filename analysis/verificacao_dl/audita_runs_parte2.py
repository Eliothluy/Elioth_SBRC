#!/usr/bin/env python3
"""Segunda parte da auditoria: estado de 85 dimensões pelo caminho de código do ambiente,
tráfego carregado por células desligadas, estimadores da fração de pacotes dentro do PDB e
séries temporais. Rodar a partir de ns-o-ran-gym com o .venv."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, "examples")

from nsoran.datalake import SQLiteDatabaseAPI  # noqa: E402
from nsoran.drl.real_data import load_scenario_config  # noqa: E402
from environments.es_env import (  # noqa: E402
    CELL_IDS, STATE_FEATURE_NAMES, EnergySavingEnv, default_state_ranges,
)

RAIZ = Path("examples/output/dl_v2/baselines")
SAIDA = Path("/mnt/legitbet/elioth_sbrc/analysis/verificacao_dl")
CONFIG = "src/environments/scenario_configurations/paper_es_use_case.json"
PDB = 300.0


def estado_pelo_ambiente(run_dir: Path, config: dict):
    env = EnergySavingEnv(ns3_path="", scenario_configuration=config, output_folder=str(run_dir),
                          optimized=False, setup_sim=False)
    dl = SQLiteDatabaseAPI(str(run_dir), 9, debug=False)
    env.datalake = dl
    env.reset_es_tracking()
    ts = sorted({r[0] for r in dl.read_table("du")})
    obs, rlf, thr = [], [], []
    for t in ts:
        env.last_timestamp = int(t)
        o = env._get_obs()
        env._compute_reward()
        raw = env.last_reward_components["raw"]
        obs.append(np.asarray(o, dtype=float))
        rlf.append(raw["rlf"])
        thr.append(raw["throughput"])
    dl.release_connection()
    return ts, np.asarray(obs), np.asarray(rlf), np.asarray(thr), env


def estimadores_pdb(run_dir: Path):
    a = np.loadtxt(run_dir / "DlE2PdcpStats.txt",
                   usecols=(0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13), comments="%", ndmin=2)
    # 12 colunas lidas: 0 start, 1 end, 2 CellId, 3 IMSI, 4 nTxPDUs, 5 TxBytes, 6 nRxPDUs, 7 RxBytes,
    #                   8 delay (média, s), 9 stdDev, 10 min, 11 max
    imsi, ntx, tx, nrx, rx = a[:, 3], a[:, 4], a[:, 5], a[:, 6], a[:, 7]
    m = a[:, 8] * 1e3
    s = a[:, 9] * 1e3
    lo = a[:, 10] * 1e3
    hi = a[:, 11] * 1e3
    com = nrx > 0
    w = nrx[com]
    tot = w.sum()
    p_media = w[m[com] <= PDB].sum() / tot
    p_baixo = w[hi[com] <= PDB].sum() / tot
    p_alto = w[lo[com] <= PDB].sum() / tot
    # exponencial dentro do intervalo
    p_exp = (w * (1.0 - np.exp(-PDB / np.maximum(m[com], 1e-9)))).sum() / tot
    # log-normal com a média e o desvio do intervalo (cv < 1)
    cv = s[com] / np.maximum(m[com], 1e-9)
    ok = cv < 1
    sigma2 = np.log1p(cv[ok] ** 2)
    mu = np.log(np.maximum(m[com][ok], 1e-9)) - sigma2 / 2
    z = (math.log(PDB) - mu) / np.sqrt(sigma2)
    p_logn = np.empty(int(com.sum()))
    p_logn[ok] = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
    p_logn[~ok] = 1.0 - np.exp(-PDB / np.maximum(m[com][~ok], 1e-9))
    p_ln = (w * p_logn).sum() / tot
    # fração de intervalos que atravessam o PDB
    atravessa = float(w[(lo[com] < PDB) & (hi[com] > PDB)].sum() / tot)
    grupos = {}
    for g in range(4):
        sel = (imsi - 1) % 4 == g
        grupos[g] = {"tx_Mbps": float(tx[sel].sum() * 8 / 9.9 / 1e6),
                     "rx_Mbps": float(rx[sel].sum() * 8 / 9.9 / 1e6),
                     "tx_pdu": int(ntx[sel].sum()), "rx_pdu": int(nrx[sel].sum())}
    # atraso por segundo (média ponderada pelos PDUs recebidos)
    t_centro = ((a[:, 0] + a[:, 1]) / 2)[com]
    por_s = []
    for k in range(10):
        sel = (t_centro > k) & (t_centro <= k + 1)
        por_s.append(float((w[sel] * m[com][sel]).sum() / w[sel].sum()) if sel.any() else None)
    return {"pdb_media": 100 * p_media, "pdb_min": 100 * p_baixo, "pdb_max": 100 * p_alto,
            "pdb_exp": 100 * p_exp, "pdb_lognormal": 100 * p_ln, "pct_pdu_em_intervalos_atravessando": 100 * atravessa,
            "grupos": grupos, "atraso_por_segundo_ms": por_s,
            "rx_Mbps_total": float(rx.sum() * 8 / 9.9 / 1e6), "tx_Mbps_total": float(tx.sum() * 8 / 9.9 / 1e6)}


def trafego_em_celula_desligada(run_dir: Path):
    est: dict[int, dict[int, int]] = defaultdict(dict)
    with (run_dir / "bsState.txt").open() as h:
        for l in h:
            if l.startswith("Timestamp"):
                continue
            _, unix, c, s = l.split()
            est[int(unix)][int(c)] = int(s)
    epoch = min(est)
    vol_off = defaultdict(float)
    prb_off = defaultdict(float)
    tb_off = defaultdict(int)
    vol_total = defaultdict(float)
    ues_off = defaultdict(int)
    vistos = set()
    for c in CELL_IDS:
        with (run_dir / f"du-cell-{c}.txt").open(newline="") as h:
            for row in csv.DictReader(h):
                ts = int(row["timestamp"])
                key = (ts, c)
                vol_total[ts] += float(row["QosFlow.PdcpPduVolumeDL_Filter"])
                if est.get(ts, {}).get(c, 1) == 0:
                    ues_off[ts] += 1
                    if key not in vistos:
                        vistos.add(key)
                        vol_off[ts] += float(row["QosFlow.PdcpPduVolumeDL_Filter"])
                        prb_off[ts] += float(row["RRU.PrbUsedDl"])
                        tb_off[ts] += int(float(row["TB.TotNbrDl.1"]))
    ts_all = sorted(vol_total)
    return {
        "indicacoes_com_celula_off_ativa": int(sum(1 for t in ts_all if tb_off.get(t, 0) > 0)),
        "tb_em_celulas_off": int(sum(tb_off.values())),
        "volume_em_celulas_off": float(sum(vol_off.values())),
        "volume_total": float(sum(vol_total.values())),
        "pct_volume_em_celula_off": float(100 * sum(vol_off.values()) / max(1.0, sum(vol_total.values()))),
        "max_ues_em_celulas_off": int(max(ues_off.values(), default=0)),
        "serie": [(t - epoch, int(vol_off.get(t, 0)), int(tb_off.get(t, 0)), int(ues_off.get(t, 0)),
                   int(sum(est.get(t, {}).values()))) for t in ts_all],
    }


def main() -> int:
    config = load_scenario_config(CONFIG)
    manifest = json.loads((RAIZ / "manifest.json").read_text())
    jobs = {j["name"]: j for j in manifest["jobs"]}
    resultado: dict = {"estado": {}, "pdb": {}, "celula_off_ativa": {}, "rlf_env_vs_independente": {}}

    # ---- 1) estado de 85 dimensões (caminho do ambiente) ----
    nomes = list(STATE_FEATURE_NAMES)
    faixas = default_state_ranges(energy_max=224.0)
    for nome in ("always_on_seed555", "random_seed555", "static_2_2_0_3_seed558", "dynamic_4_2_0_1_seed557"):
        rd = Path(jobs[nome]["run_dirs"][-1])
        ts, obs, rlf, thr, env = estado_pelo_ambiente(rd, config)
        nan = int(np.isnan(obs).sum())
        dentro = bool((obs >= 0).all() and (obs <= 1).all())
        maxpor = obs.max(axis=0)
        medpor = obs.mean(axis=0)
        resultado["estado"][nome] = {
            "n_indicacoes": int(obs.shape[0]), "dim": int(obs.shape[1]), "nan": nan,
            "dentro_de_0_1": dentro, "min": float(obs.min()), "max": float(obs.max()),
            "bs_on_serie": [float(v) for v in obs[:, -1]],
            "bs_on_igual_soma_cell_state": bool(np.allclose(obs[:, -1], obs[:, 10::12].sum(axis=1))),
            "mac_pdu_64qam_igual_tb_64qam": bool(np.array_equal(obs[:, 7::12], obs[:, 9::12])),
            "n_features_max_lt_0p01": int((maxpor < 0.01).sum()),
            "n_features_max_lt_0p1": int((maxpor < 0.1).sum()),
            "features_sempre_zero": [nomes[i] for i in range(85) if maxpor[i] == 0],
            "por_feature": {f: {"min": float(obs[:, i].min()), "med": float(medpor[i]), "max": float(maxpor[i]),
                                "faixa": list(faixas[f])} for i, f in enumerate(nomes[:12])},
            "faixa_global": {f: [float(obs[:, i::12].min()), float(obs[:, i::12].max())] for i, f in enumerate(nomes[:12])},
            "rlf_env_soma": float(rlf.sum()), "thr_env_media": float(thr.mean()),
            "faixas_state_normalizer": {
                n: [float(env.state_normalizer.min_[i]), float(env.state_normalizer.max_[i])]
                for i, n in enumerate(nomes[:13])},
        }

    # ---- 2) RLF: ambiente x contagem independente, Always-On seed 555 ----
    rd = Path(jobs["always_on_seed555"]["run_dirs"][-1])
    ts, obs, rlf_env, thr_env, _ = estado_pelo_ambiente(rd, config)
    sinr = defaultdict(list)
    for c in CELL_IDS:
        with (rd / f"cu-cp-cell-{c}.txt").open(newline="") as h:
            for row in csv.DictReader(h):
                sinr[int(row["timestamp"])].append(float(row["L3 serving SINR"]))
    indep = np.asarray([sum(1 for v in sinr[t] if v < -5.0) for t in ts])
    uniq = np.asarray([len({(c) for c in []}) for t in ts])
    diff = np.nonzero(indep != rlf_env)[0]
    resultado["rlf_env_vs_independente"] = {
        "soma_independente": float(indep.sum()), "soma_ambiente": float(rlf_env.sum()),
        "indicacoes_diferentes": [int(i) for i in diff[:20]],
        "valores_independente": [float(indep[i]) for i in diff[:20]],
        "valores_ambiente": [float(rlf_env[i]) for i in diff[:20]],
    }

    # ---- 3) PDB e células desligadas ativas ----
    for nome, job in jobs.items():
        if not job.get("run_dirs"):
            continue
        rd = Path(job["run_dirs"][-1])
        resultado["pdb"][nome] = estimadores_pdb(rd)
        resultado["celula_off_ativa"][nome] = trafego_em_celula_desligada(rd)
        print(f"{nome:<28} pdb: media={resultado['pdb'][nome]['pdb_media']:.1f} "
              f"exp={resultado['pdb'][nome]['pdb_exp']:.1f} logn={resultado['pdb'][nome]['pdb_lognormal']:.1f} "
              f"[{resultado['pdb'][nome]['pdb_min']:.1f},{resultado['pdb'][nome]['pdb_max']:.1f}] | "
              f"vol em celula OFF: {resultado['celula_off_ativa'][nome]['pct_volume_em_celula_off']:.2f}% "
              f"(TB off={resultado['celula_off_ativa'][nome]['tb_em_celulas_off']}, "
              f"max UEs em OFF={resultado['celula_off_ativa'][nome]['max_ues_em_celulas_off']})", flush=True)

    (SAIDA / "audita_runs_parte2.json").write_text(json.dumps(resultado, indent=1))
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
