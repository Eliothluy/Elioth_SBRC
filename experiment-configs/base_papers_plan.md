# Plano de implementação dos 2 artigos base para comparação

**Data:** 03/11/2026 · **Objetivo:** implementar e executar, com runs 100% reais
do ns-3 (sem `--synthetic`), os dois artigos base contra os quais nossa proposta
(CMDP/Offline RL) será comparada, com **pastas de resultados isoladas**:

| Artigo base | Referência | Resultados |
|---|---|---|
| **#1 Bordin et al.** (CCNC 2025, DOI 10.1109/CCNC54725.2025.10976108) | DRL offline (PPO-IQL/REM-CQL), Eq. (2) | `ns-o-ran-gym/examples/output/paper_bordin/` |
| **#2 BEAM** (NOMS 2026, DOI 10.1109/NOMS69089.2026.11668143) | bandits multi-agente binários | `ns-o-ran-gym/examples/output/paper_beam/` |
| Nossa proposta | IQL/CQL + CMDP (grade λ) | `examples/output/training/cmdp_grid/` + `eval/` |

## 1. Artigo base #1 — Bordin (já majoritariamente implementado)

**Pronto (verificado):** cenário ns-3 completo; campanha de baselines 34/40
(`paper_bordin/real_runs/`); treinos Tabela I seed 0 com custo medido
(`paper_bordin/training_s0/`, 0,63–0,71 CPU-h/agente); avaliação live seed 555
(`paper_bordin/eval_s0/` — resultado: degeneração em behavior cloning com o
dataset de 2.079 transições, registrada em
`docs/plano_tecnico/eval_tabela_i_s0_resultado.md`).

| Passo | Comando/estado | Custo | Saída |
|---|---|---|---|
| 1. Rerun dos 6 crashes → 40/40 | **Lançado 04/11/2026 como etapa 3 do chain** `examples/output/chain_base_papers.sh` (`run_paper_baselines.py --only dynamic_2_2_0_3_seed555 dynamic_2_2_0_3_seed556 static_2_2_0_3_seed556 static_4_2_0_1_seed558 static_4_2_0_1_seed559 dynamic_4_2_0_1_seed558 --force`, 3 workers; log `examples/output/real_runs/rerun_crashes.log`) — roda após o BEAM terminar (encadeado, nunca em paralelo) | ~3–4 h | `real_runs/manifest.json` 40/40 |
| 2. Re-conversão do dataset 40/40 | `collect_real_dataset.py --runs-dir ... ` + `fit_reward_calibration.py` antes | minutos | `paper_bordin/dataset_40runs.npz` |
| 3. Tier M (pré-requisito dos agentes) | **AGUARDA APROVAÇÃO DO USUÁRIO** (7 dias de máquina exclusiva). Comando pronto: `collect_dataset_campaign.py --workers 3` (detached) | ~7 dias | `examples/output/dataset_runs/` |
| 4. Retreino Tabela I × 3 seeds | runner `tabela_i` estendido (seed 0 pronto) — depende do Tier M | ~40 CPU-h | `paper_bordin/training/` |
| 5. Avaliação live 6 agentes × 5 eval seeds | `ppo_N.py --eval-only --model ...` (3 workers, detached) — depende do Tier M | ~39 h | `paper_bordin/eval/` |

## 2. Artigo base #2 — BEAM (implementado nesta data)

**Implementação fiel** (`src/nsoran/drl/beam.py`, testes em
`tests/test_beam_bandit.py`): C=7 bandits binários (células 2–8), média
incremental com passo 1/n (Eq. 6–7), ε-greedy decaindo `ε_t = max(0,05, e^{−κt})`
com κ = ln(20)/1000 (Tabela I: 1→0,05 em 1.000 epochs, tie-break uniforme),
reward compartilhado Eq. 4 com pesos **0,51/0,19/0,20/0,10** (idênticos ao
PPO-1 da Tabela I do Bordin — comparação apples-to-apples: mesmos pesos, mesma
família de normalização; só muda o aprendiz).

**BEAM-A — adaptações documentadas** (diferenças vs. o setup do paper):

1. **Cenário:** nosso cenário paper (63 UEs, ISD 1,7 km, 10 s/episódio = 99
   epochs). O paper BEAM usa 10 UEs, ISD 1 km, runs de 500 s (50 episódios
   contínuos). Motivo: comparar com Bordin/nossa proposta no mesmo cenário; um
   run de 500 s custaria ~7,5 h de parede por seed. Reprodução literal
   (cenário 10 UEs/500 s, 1 run) fica como validação opcional.
2. **Θ (Eq. 1–2):** adimensional por construção em [0,2]; escalado por 1/2 para
   conviver com os demais termos em [0,1].
3. **Φ/Ψ/Ξ:** normalizados pela escala quantílica uniforme medida nos runs
   reais (`reward_calibration_d1d3`); fallback embutido com os quantis medidos.
4. **Protocolo de aprendizado:** o paper treina online ao longo dos episódios
   de um run contínuo; aqui, treino = bloco de episódios sequenciais de 10 s
   (runs separados, bandit persistido via `bandit_state.json`), avaliação =
   greedy (ε=0) sem atualizações, 5 seeds — o mesmo protocolo de avaliação de
   todos os outros braços (5 seeds, IC95).

| Passo | Comando | Custo | Saída |
|---|---|---|---|
| 1. Treino online (5 episódios, seeds 700–704) | **FEITO 03/11/2026** (`run_beam_campaign.py`, detached): 5/5 episódios × 99 steps, exit 0, wall 19.448 s (~65 min/episódio) | ~5,4 h | `paper_beam/train/` + `bandit_state.json` (495 epochs de aprendizagem) |
| 2. Avaliação greedy (5 seeds 555–559) | **4/5 feitas 03/11** (seeds 557 morreu numa corrida de `./ns3 configure` entre os 3 workers simultâneos — correção: flag `--skip-build` em `beam_run.py`/`run_beam_campaign.py`). Checkpoint preservado em `paper_beam/eval_eps495/`; resultado agregado em `paper_beam/RESULTS_intermediate.md` (política greedy = tudo ON, ΔE = ΔThr = 0%). **Evals finais (5 seeds) lançadas como etapa 2 do chain de 04/11**, com o bandit ≥1000 epochs | ~2,5 h | `paper_beam/eval/` |
| 3. Agregação | `compare_runs.py` (D1 watts + latência) | minutos | linha BEAM na Tabela III + ponto no Pareto |

### Decisão de fidelidade do ε-schedule (1000 epochs), registrada em 04/11/2026

O schedule do BEAM decai ε = 1 → 0,05 em **1000 epochs de aprendizagem** (decisões
por célula). Dois problemas de contabilidade foram identificados e tratados:

1. **Treino incompleto:** os 5 episódios de 03/11 somam apenas 495 epochs
   (ε residual ≈ 0,23) — o treino foi estendido com mais 6 episódios
   (seeds 705–710) para atingir 495 + 594 = **1089 ≥ 1000 epochs** (ε no piso
   0,05 antes do fim do bloco).
2. **Contaminação do contador:** `BeamBandit.act()` avança `epoch` também em
   modo eval e `beam_run.py` salva o estado após episódios de avaliação — as
   4 evals de 03/11 inflaram o `epoch` de 495 para 693 sem nenhuma atualização
   de μ (a avaliação é greedy, ε não a afeta). **Decisão:** o epoch do schedule
   conta somente epochs *de aprendizagem* = soma dos counts por célula; o
   `chain_base_papers.sh` corrige o `bandit_state.json` (backup em
   `bandit_state.json.epoch693.bak`) antes do treino e depois das evals. O
   comportamento do código não foi alterado (o teste
   `test_greedy_eval_follows_argmax_without_updates` documenta o avanço em eval;
   como ε não afeta ações greedy, a correção é apenas de contabilidade do
   schedule).

Chain único desanexado (`examples/output/chain_base_papers.sh`, lançado
04/11/2026 15:32, log `examples/output/chain_logs/chain.log`): etapa 1 = treino
705–710 (~6,5 h) → etapa 2 = 5 evals greedy 3 workers (~2,5 h) → etapa 3 = rerun
dos 6 crashes do Bordin (~3–4 h). Orçamento teto de treino do BEAM respeitado:
11 episódios no total (~12 h), dentro dos 10–15 h recomendados.

## 3. Regras transversais

- **Sem dados sintéticos** em qualquer resultado (política do `AGENTS.md`).
- **Máx. 3 workers** de ns-3 simultâneos (lição OOM de 29/10) e campanhas
  longas sempre com runner `setsid`/`nohup` detached.
- **Avaliação sempre live** (5 seeds, 555–559) e agregada pelo
  `compare_runs.py` com o modelo D1 (watts) + latência PDCP p95.
- **Isolamento:** cada braço tem pasta própria; nada do BEAM escreve em
  `paper_bordin/` e vice-versa; a nossa proposta escreve em
  `training/cmdp_grid/` + `eval/`.

## 4. Sequência de execução recomendada (a partir de hoje)

1. **BEAM treino** — FEITO 03/11 (5 episódios); **completado 04/11** com o bloco
   705–710 até ≥1000 epochs (decisão de fidelidade na §2).
2. **BEAM avaliação** — checkpoint 4/5 seeds agregado em
   `paper_beam/RESULTS_intermediate.md` (bandit 495 epochs: política greedy =
   tudo ON, ΔE = ΔThr = 0% vs. Always-On); evals finais no chain de 04/11.
3. Rerun dos 6 crashes (Bordin #1) — encadeado como etapa 3 do mesmo chain
   (nunca em paralelo com o BEAM).
4. Tier M (7 dias) — **aguarda aprovação do usuário**; enquanto roda, nada mais
   na máquina.
5. Retreino Bordin 3 seeds + avaliações live (~2 dias) — depende do Tier M.
6. Grade CMDP + avaliações (plano `comparison_plan.md`).

Estado vivo e PIDs: `docs/plano_tecnico/base_papers_status.md`.

## 5. Critérios de aceitação

- BEAM: 5/5 avaliações greedy completas (99 indicações), ε de treino ≤ 0,05 no
  fim do bloco, reward médio por época registrado no CSV de cada episódio.
- Bordin: 40/40 baselines, 18/18 treinos, 30/30 avaliações live.
- Ambos entram na Tabela III com ΔE, ΔThr, RLF, E/thr, p95 latência, custo
  computacional (CPU-h) e ponto no Pareto da Fig. 3.
