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
| 1. Rerun dos 6 crashes → 40/40 | `run_paper_baselines.py --only <jobs 5,6,18,26,38,39> --force` (3 workers, detached) | ~9 h | `paper_bordin/real_runs/` |
| 2. Re-conversão do dataset 40/40 | `collect_real_dataset.py --runs-dir ... ` + `fit_reward_calibration.py` antes | minutos | `paper_bordin/dataset_40runs.npz` |
| 3. Tier M (pré-requisito dos agentes) | `collect_dataset_campaign.py --workers 3` (detached) | ~7 dias | `examples/output/dataset_runs/` |
| 4. Retreino Tabela I × 3 seeds | runner `tabela_i` estendido (seed 0 pronto) | ~40 CPU-h | `paper_bordin/training/` |
| 5. Avaliação live 6 agentes × 5 eval seeds | `ppo_N.py --eval-only --model ...` (3 workers, detached) | ~39 h | `paper_bordin/eval/` |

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
| 1. Treino online (5 episódios, seeds 700–704) | `scripts/run_beam_campaign.py --train-episodes 5` (sequencial, detached) | ~7,5 h | `paper_beam/train/` + `bandit_state.json` |
| 2. Avaliação greedy (5 seeds 555–559) | idem (fase eval, 3 workers) | ~3 h | `paper_beam/eval/` |
| 3. Agregação | `compare_runs.py` (D1 watts + latência) | minutos | linha BEAM na Tabela III + ponto no Pareto |

Se 5 episódios de treino deixarem ε ainda alto (>0,05 no fim → epoch ≈ 495 <
1000), estender com `--skip-train`-invertido (mais um bloco `--mode train`);
o estado persiste. Orçamento teto recomendado: 10 episódios de treino (~15 h).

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

1. **BEAM treino** (disparado hoje, detached) → BEAM avaliação amanhã (~10,5 h
   de máquina no total) — fecha o braço #2 sem depender do Tier M.
2. Rerun dos 6 crashes (Bordin #1, ~9 h, detached).
3. Tier M (7 dias) — em paralelo nada mais roda na máquina.
4. Retreino Bordin 3 seeds + avaliações live (~2 dias).
5. Grade CMDP + avaliações (plano `comparison_plan.md`).

## 5. Critérios de aceitação

- BEAM: 5/5 avaliações greedy completas (99 indicações), ε de treino ≤ 0,05 no
  fim do bloco, reward médio por época registrado no CSV de cada episódio.
- Bordin: 40/40 baselines, 18/18 treinos, 30/30 avaliações live.
- Ambos entram na Tabela III com ΔE, ΔThr, RLF, E/thr, p95 latência, custo
  computacional (CPU-h) e ponto no Pareto da Fig. 3.
