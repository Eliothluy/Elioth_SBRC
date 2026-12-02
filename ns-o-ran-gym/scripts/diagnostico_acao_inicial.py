#!/usr/bin/env python3
"""Diagnóstico offline: quantas células cada agente treinado mantém ligadas na 1ª ação.

Para cada modelo ``<raiz>/PPO-2_*_s<seed>/best_model.pt``, calcula a ação gulosa
(a) nos estados iniciais dos episódios do dataset — o estado em que o agente decide ao
vivo, sempre com as 7 células ligadas — e (b) nos estados logo depois da 1ª ação
registrada. É caracterização offline: não é medida de desempenho.

Uso:  diagnostico_acao_inicial.py [--dataset PATH] <raiz> [<raiz> ...]
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nsoran.drl.config import select_state_features  # noqa: E402
from nsoran.drl.iql import IQLAgent  # noqa: E402

DEFAULT_DATASET = REPO / "examples/output/dl_v2/dataset_tierM_final.npz"


def celulas(acao) -> int:
    return bin(int(acao)).count("1")


def _slice_for_agent(obs: np.ndarray, agente: IQLAgent) -> np.ndarray:
    if obs.shape[1] == agente.config.obs_dim:
        return obs
    if obs.shape[1] == 85:
        return np.asarray(
            select_state_features(obs, agente.config.state_variant), dtype=np.float32
        )
    raise ValueError(
        f"Incompatibilidade de dimensao: dataset={obs.shape[1]} modelo={agente.config.obs_dim}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("raizes", nargs="+")
    args = parser.parse_args(argv)

    dataset_path = Path(args.dataset)
    dados = np.load(dataset_path, allow_pickle=True)
    obs, eps = dados["observations"], dados["episode_ids"]
    _, primeiro = np.unique(eps, return_index=True)
    ordem = np.sort(primeiro)
    iniciais = obs[ordem]
    seguintes = obs[np.minimum(ordem + 1, len(obs) - 1)]
    print(f"estados iniciais: {len(iniciais)} episódios do dataset {dataset_path.name}")
    print("colunas: média de células ligadas na 1ª ação | 1ª ação = tudo ligado | "
          "1ª ação desliga 3 ou mais | tudo ligado no estado seguinte")
    for raiz in args.raizes:
        modelos: dict[tuple[float, str], list[tuple[int, Path]]] = {}
        for pasta in sorted(glob.glob(str(Path(raiz) / "PPO-2_*_s*"))):
            if not (Path(pasta) / "best_model.pt").is_file():
                continue
            nome = Path(pasta).name
            m = re.match(r"PPO-2_lambda(.+)_s(\d+)$", nome)
            if m:
                chave = (float(m.group(1)), f"λ={float(m.group(1)):<5g}")
                modelos.setdefault(chave, []).append((int(m.group(2)), Path(pasta) / "best_model.pt"))
                continue
            m2 = re.match(r"PPO-2_(safe_iql|barrier)_s(\d+)$", nome)
            if m2:
                chave = (float("inf") if m2.group(1) == "safe_iql" else float("inf") - 1, m2.group(1))
                modelos.setdefault(chave, []).append((int(m2.group(2)), Path(pasta) / "best_model.pt"))
        for (_ord, rotulo), caminhos in sorted(modelos.items(), key=lambda item: (item[0][0], item[0][1])):
            primeira, seguinte = [], []
            for _seed, caminho in sorted(caminhos):
                agente = IQLAgent.load(caminho, map_location="cpu")
                ini_a = _slice_for_agent(iniciais, agente)
                seg_a = _slice_for_agent(seguintes, agente)
                primeira.extend(celulas(a) for a in agente.act(ini_a))
                seguinte.extend(celulas(a) for a in agente.act(seg_a))
            primeira, seguinte = np.array(primeira), np.array(seguinte)
            print(f"{Path(raiz).as_posix()}  {rotulo:<10} seeds={len(caminhos)} | "
                  f"{primeira.mean():.2f} | {100 * (primeira == 7).mean():5.1f}% | "
                  f"{100 * (primeira <= 4).mean():5.1f}% | {100 * (seguinte == 7).mean():5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
