> [!WARNING]
> **OBSOLETO — CENÁRIO UPLINK (`trafficModel=4`, DELETADO EM 25/11/2026).**
> Os números abaixo foram medidos nos runs antigos em sentido uplink (deletados em 25/11/2026) e **não** representam o cenário downlink do artigo (`trafficModel=5`). Consulte os resultados válidos do cenário corrigido em [`ns-o-ran-gym/examples/output/dl_v2/analysis/`](../ns-o-ran-gym/examples/output/dl_v2/analysis/).

# Baselines recompostos a partir das execuções reais em ns-3

Gerado por `analysis/recompute_baselines.py`. Cada linha vem de uma pasta de execução (`database.db` + `bsState.txt`) reprocessada por `examples/compare_runs.py::run_metrics` (janela integral; as estatísticas usam as 99 indicações do cenário de 10 s). Nenhum número desta tabela foi copiado de tabela agregada.

Manifesto: `/mnt/legitbet/elioth_sbrc/ns-o-ran-gym/examples/output/real_runs/manifest.json` — 40 jobs, 37 completos e comparáveis, 3 abortados/excluídos.

Modelo D1 (principal): potência EARTH macro por setor (P_0=130.0 W, P_tx,max=1.0 W, Δp=4.7, N=1.0, P_sleep=75.0 W; P_on=130+94x W), custo de ativação `dense` (D2) e normalização por célula (D3; afeta o reward, não a energia/throughput acima).

## Por política

| política | runs | throughput (média ± IC95) | energia (média ± IC95) | RLF médio | RLF máx | BS ligadas | Δthr % | Δenergia % | intensidade E/thr vs Always-On | latência PDCP p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| always_on | 5 | 74,732 ± 19,173 | 910.5 ± 0.1 | 7.59 | 18 | 7.00 | 0.00 | 0.00 | 1.000 | 20.29 |
| static | 13 | 57,544 ± 7,662 | 791.9 ± 26.6 | 13.01 | 26 | 4.85 | -23.00 | -13.02 | 1.130 | 32.89 |
| dynamic | 14 | 56,535 ± 6,188 | 796.4 ± 26.3 | 12.49 | 27 | 4.93 | -24.35 | -12.52 | 1.156 | 38.31 |
| random | 5 | 28,654 ± 8,876 | 717.9 ± 38.7 | 18.79 | 48 | 3.50 | -61.66 | -21.15 | 2.056 | 81.73 |

`intensidade E/thr` = energia média por unidade de throughput médio, normalizada pelo valor do Always-On. Valores > 1 significam que a política gasta **mais** energia por bit entregue: a poupança absoluta vem de transportar menos tráfego, não de operar a rede de forma mais eficiente.

Com o modelo D1 a célula ligada consome `130 + 94·x` W (x = PRB/139) e a desligada 75 W; desligar uma célula poupa no máximo 66,5% (carga máxima) e no mínimo 42,3% (carga zero). Por isso a poupança de energia é menor que a perda de throughput no Random, embora a intensidade E/thr ainda piore em todas as políticas. O artigo relata +0,7%/+4,3% de poupança para Static/Dynamic com −23,5%/−27,6% de throughput; esses valores não são reproduzíveis com a Eq. (1) literal nem com o modelo EARTH, e ficam registados como ambiguidade (ver `mathematical-formulation.md`).

## Por tupla (Static/Dynamic)

As tuplas do artigo têm efeitos muito diferentes; a média por política esconde essa dispersão.

| política | tupla (N_On,P1,N_On,P2,N_Off) | runs | throughput | energia | RLF | BS ligadas | Δthr % | Δenergia % | E/thr vs Always-On | p95 lat (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| static | 2-2-0-3 | 5 | 49,514 | 745.3 | 16.14 | 4.00 | -33.74 | -18.14 | 1.236 | 28.43 |
| static | 3-2-0-2 | 5 | 59,786 | 800.4 | 11.79 | 5.00 | -20.00 | -12.09 | 1.099 | 39.94 |
| static | 4-2-0-1 | 3 | 67,192 | 855.4 | 9.83 | 6.00 | -10.09 | -6.05 | 1.045 | 28.58 |
| dynamic | 2-2-0-3 | 5 | 48,734 | 745.3 | 15.48 | 4.00 | -34.79 | -18.14 | 1.255 | 32.62 |
| dynamic | 3-2-0-2 | 5 | 56,894 | 800.4 | 12.30 | 5.00 | -23.87 | -12.09 | 1.155 | 40.04 |
| dynamic | 4-2-0-1 | 4 | 65,839 | 855.4 | 8.99 | 6.00 | -11.90 | -6.04 | 1.066 | 43.26 |

## Execuções abortadas

| run | política | tupla | seed | sim time | indicações | nota |
|---|---|---|---|---|---|---|
| dynamic_4_2_0_1_seed558 | dynamic | 4-2-0-1 | 558 | 9.900 | 99 | crashed at 9.9 s, 99 of 99 indications |
| static_4_2_0_1_seed558 | static | 4-2-0-1 | 558 | 9.900 | 99 | crashed at 9.9 s, 99 of 99 indications |
| static_4_2_0_1_seed559 | static | 4-2-0-1 | 559 | 9.900 | 99 | crashed at 9.9 s, 99 of 99 indications |

As execuções abortadas ficam fora da agregação principal. As execuções `dynamic_2_2_0_3_seed556` e `static_2_2_0_3_seed556` têm impressão digital idêntica (mesmo throughput, energia, RLF e bs_on): não são amostras independentes.

## Leitura

- O Always-On tem enorme variância entre seeds (ver `baseline_per_run.csv`), o que fixa um piso de incerteza para qualquer comparação de políticas.
- Nenhuma política preserva throughput; a ordenação por energia é quase a ordenação por throughput perdido. A coluna de intensidade mostra que a eficiência por bit não melhora de forma sistemática.
- As tuplas 4-2-0-1 são as menos agressivas e as 2-2-0-3 as mais agressivas, como esperado pela definição (N_On, N_Off).
- O custo de activação médio das políticas que desligam células é próximo do das Always-On porque a métrica `0.9**(0.01*T_on_ms)` recompensa tempo ligado, não transições OFF→ON (ver `mathematical-formulation.md`, R2).
