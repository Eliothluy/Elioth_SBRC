#!/usr/bin/env python3
"""Deriva, a partir das linhas de base do cenário corrigido, os valores que o resto da
cadeia precisa.

Saem dois arquivos em <raiz> (por padrão examples/output/dl_v2):

  ``sla_values.json``     Always-On por seed e em média: vazão da recompensa, atraso por
                          pacote, fração de pacotes dentro do orçamento normativo e
                          outagem; e os pisos de vazão δ·μ_AO para δ ∈ {0,7; 0,8; 0,9}.
  ``beam_quantiles.json`` (mínimo, máximo) das componentes brutas agregadas Φ, Ψ e Ξ em
                          todas as linhas de base concluídas — a escala que o BEAM usa.

Nenhuma escolha nova é feita aqui. A latência vem da 3GPP TS 23.501 V19.9.0 (orçamento de
300 ms para o 5QI 9, com 98 % dos pacotes); o piso de vazão tem a forma do PPO-EPO, com δ
varrido; o limite de RLF é a banda do artigo base. Ver `experiment-configs/sla_grounding.md`.

Uso (a partir de ns-o-ran-gym): deriva_valores.py [--raiz pasta] [--sem-beam]
Exit 0 só se houver Always-On completo para as 5 seeds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for sub in ("src", "examples"):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

import metricas_por_usuario as mp  # noqa: E402
from nsoran.drl.real_data import (  # noqa: E402
    load_scenario_config,
    raw_reward_components_from_ns3_runs,
)

SEEDS = [555, 556, 557, 558, 559]
DELTAS = (0.7, 0.8, 0.9)
DELTA_PRIMARIO = 0.9
PDB_MS = mp.PDB_MS
PDB_FRACAO = 0.98
RLF_MAX_ARTIGO = 2
POLITICAS = ("always_on", "random", "static_4_2_0_1", "static_3_2_0_2", "static_2_2_0_3",
             "dynamic_4_2_0_1", "dynamic_3_2_0_2", "dynamic_2_2_0_3")
CAMPOS = ("vazao_recompensa_BporInd", "vazao_recompensa_Mbps", "energia_W", "outagem_media",
          "outagem_max", "dl_atraso_pacote_p50_ms", "dl_atraso_pacote_p98_ms",
          "dl_pacotes_ate_pdb_pct", "dl_tx_Mbps", "dl_rx_Mbps")


def completos(pasta: Path) -> list[Path]:
    return mp.complete_run_dirs(pasta) if pasta.is_dir() else []


def always_on(raiz: Path, config: dict) -> dict:
    """Uma linha por seed do Always-On e as médias."""
    por_seed = {}
    for seed in SEEDS:
        dirs = completos(raiz / "baselines" / f"always_on_seed{seed}")
        if dirs:
            m, _ = mp.medidas(dirs, config)
            por_seed[seed] = {c: m.get(c) for c in CAMPOS}
    medias = {}
    for c in CAMPOS:
        valores = [v[c] for v in por_seed.values() if v.get(c) is not None]
        if valores:
            medias[c] = {"media": float(np.mean(valores)), "dp": float(np.std(valores, ddof=1)) if len(valores) > 1 else None}
    return {"seeds": por_seed, "n": len(por_seed), "media": medias}


def limites_outagem(raiz: Path, config: dict, ao: dict) -> dict:
    """UEs fora de serviço aceitas: média μ+1σ do Always-On e o maior máximo do Static
    (4,2,0,1), a prática de sleep aceita menos agressiva (forma relativa pré-registrada)."""
    medias = [v["outagem_media"] for v in ao["seeds"].values() if v.get("outagem_media") is not None]
    mu = float(np.mean(medias))
    sigma = float(np.std(medias, ddof=1)) if len(medias) > 1 else 0.0
    tetos = []
    for seed in SEEDS:
        dirs = completos(raiz / "baselines" / f"static_4_2_0_1_seed{seed}")
        if dirs:
            m, _ = mp.medidas(dirs, config)
            tetos.append(m["outagem_max"])
    return {
        "media": mu + sigma, "media_componentes": {"mu_always_on": mu, "sigma_1": sigma},
        "maximo": max(tetos) if tetos else None,
        "maximo_origem": "maior outagem máxima do Static (4,2,0,1) nas linhas de base",
        "always_on_maximo": max(v["outagem_max"] for v in ao["seeds"].values()),
    }


def quantis_beam(raiz: Path, config: dict) -> dict:
    """(mínimo, máximo) das componentes agregadas em todas as linhas de base completas."""
    dirs = sorted({d for pol in POLITICAS for seed in SEEDS
                   for d in completos(raiz / "baselines" / f"{pol}_seed{seed}")})
    if not dirs:
        return {}
    amostras = raw_reward_components_from_ns3_runs(dirs, scenario_configuration=config)
    origem = {"phi": "throughput", "psi": "rlf", "xi": "es_on_cost"}
    return {
        "runs": len(dirs),
        "quantiles": {nome: [float(np.min(amostras[chave])), float(np.max(amostras[chave]))]
                      for nome, chave in origem.items()},
        "unidades": {"phi": "bytes por indicação de 100 ms (soma das 7 células NR)",
                     "psi": "UEs abaixo de -5 dB por indicação", "xi": "soma do custo de ativação"},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raiz", default="examples/output/dl_v2")
    ap.add_argument("--sem-beam", action="store_true", help="Não gera beam_quantiles.json.")
    args = ap.parse_args(argv)
    raiz = Path(args.raiz)
    config = load_scenario_config(mp.CONFIG)

    ao = always_on(raiz, config)
    if ao["n"] == 0:
        print("nenhum Always-On completo em", raiz / "baselines", file=sys.stderr)
        return 1
    mu = ao["media"]["vazao_recompensa_BporInd"]["media"]
    sla = {
        "cenario": "trafficModel=5 (downlink), paper_es_use_case.json",
        "referencias": {
            "latencia": "3GPP TS 23.501 V19.9.0, clausula 5.7.3.4 e Tabela 5.7.4-1 (5QI 9): "
                        f"{PDB_FRACAO:.0%} dos pacotes com atraso <= {PDB_MS:g} ms; requisito valido "
                        "fora de congestionamento",
            "vazao": "forma do PPO-EPO (DOI 10.1109/ICCWorkshops67674.2025.11162233); delta nao "
                     "publicado: varredura declarada nossa",
            "rlf": f"banda do artigo base (Bordin, CCNC 2025, Secao V): no maximo {RLF_MAX_ARTIGO} UEs",
        },
        "limiares": {"pdb_ms": PDB_MS, "pdb_fracao": PDB_FRACAO, "rlf_max_artigo": RLF_MAX_ARTIGO},
        "always_on": ao,
        "limites_outagem": limites_outagem(raiz, config, ao),
        "pisos_vazao_BporInd": {f"{d:g}": int(round(d * mu)) for d in DELTAS},
        "delta_primario": DELTA_PRIMARIO,
    }
    (raiz / "sla_values.json").write_text(json.dumps(sla, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Always-On: {ao['n']} seeds | mu_AO = {mu:,.0f} bytes/indicacao | "
          f"pisos: {sla['pisos_vazao_BporInd']}")
    lo = sla["limites_outagem"]
    print(f"  outagem aceita: media <= {lo['media']:.2f} UEs (mu {lo['media_componentes']['mu_always_on']:.2f} "
          f"+ 1 sigma {lo['media_componentes']['sigma_1']:.2f}) | maximo <= {lo['maximo']} UEs")
    for c in ("vazao_recompensa_Mbps", "dl_atraso_pacote_p98_ms", "dl_pacotes_ate_pdb_pct",
              "outagem_media", "outagem_max"):
        m = ao["media"].get(c)
        if m:
            print(f"  {c}: {m['media']:.2f}" + (f" ± {m['dp']:.2f}" if m["dp"] is not None else ""))

    if not args.sem_beam:
        beam = quantis_beam(raiz, config)
        if not beam:
            print("nenhuma linha de base completa para os quantis do BEAM", file=sys.stderr)
            return 1
        beam["procedencia"] = ("minimo e maximo das componentes agregadas nas linhas de base "
                               "do cenario corrigido (baselines/), gerado por deriva_valores.py")
        (raiz / "beam_quantiles.json").write_text(json.dumps(beam["quantiles"], indent=2) + "\n", encoding="utf-8")
        (raiz / "beam_quantiles_procedencia.json").write_text(json.dumps(beam, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"BEAM: quantis de {beam['runs']} runs -> {beam['quantiles']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
