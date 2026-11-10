# Status do fechamento dos dois artigos base — 05/11/2026

Registro do fechamento dos braços de comparação (#1 Bordin CCNC 2025, #2 BEAM
NOMS 2026). Plano: `experiment-configs/base_papers_plan.md`; dados 100% ns-3
real, máx. 3 simulações simultâneas, campanhas desanexadas.

## Bloco ξ adicionado ao Tier M (06/11, aprovado pelo usuário)

Verificação linha a linha da Seção V do paper contra a nossa implementação
confirmou 10 ✅ (topologia, ISD, banda, 63 UEs, mobilidade, tráfego, TTT,
baselines 13 dB/2000 m, random por segundo, dataset 10 s/100 ms) e **duas
exceções**: (1) inconsistência textual I2 — o texto original diz "disc centered
in the eNB position", que contradiz o próprio mecanismo ξ (não há região por
gNB para excluir num disco central único); o fork implementa a leitura coerente
(disco de raio ISD por gNB remanescente, `scenario-three.cc:828`); (2) **o
paper treina cada heurística com posicionamento uniforme E não uniforme
(ξ ∈ {1,2,3}) e testa só uniforme — nosso Tier M era 100% uniforme**.

Correção aplicada: `paper_es_use_case_xi{1,2,3}.json` (nBsNoUesAlloc = ξ),
chave `config` por entrada no `collect_dataset_campaign.py`, e
`dataset_plan.json` expandido: **508 runs** (400 uniformes + 108 ξ: keep/random/
random-seconds × 3 ξ × 4 seeds + static/dynamic × 3 tuplas × 3 ξ × 4 seeds),
~50.300 transições (~17% da escala do paper). Campanha reiniciada retomavelmente
(32 runs completos preservados, 3 parciais em voo descartados e re-programados);
3 sims ativas confirmadas. ETA revisado: ~15/11 (Tier M) + ~2 dias do bloco ξ.
Disk: ~118 GB (cabe nos 202 GB livres).

## Estado em 05/11 (manhã)

- **Chain concluído 04/11 03:53** (`chain_logs/chain.log`: "chain concluido").
- **BEAM: FECHADO.** Treino completo com schedule do paper (**1.089 epochs ≥
  1.000**, ε no piso 0,05; `bandit_state.json`) e **5/5 evals greedy ok**
  (`beam_eval_final.log`). Agregação final vs. Always-On (5 seeds, pareado):
  **todas as 7 células com μ_ON > μ_OFF → ação 127 em 100% das indicações →
  ΔE = −0,00% e Δthr = +0,00%** (réplica exata do Always-On, seed a seed).
  **H8 confirmada:** com o reward Eq. 4 do BEAM (sleep_ratio dentro da
  penalidade Θ), o ótimo guloso no cenário 63 UEs é tudo-ON — o BEAM fiel não
  poupa energia aqui, pela estrutura do objetivo, não por sub-treino. Junto
  com a degeneração em BC dos agentes do Bordin (dataset curto), fecha o
  argumento: os dois papers base não codificam poupança de energia no
  objetivo em nosso cenário — o vácuo que o CMDP e o clef+SLA atacam.
- **Bordin: 37/40.** Rerun recuperou os 3 crashes da família IHL/IPv6 (patch
  funcionou); os **3 SIGSEGVs da família TCP/SACK recorreram**
  (`dynamic_4_2_0_1_seed558`, `static_4_2_0_1_seed558`,
  `static_4_2_0_1_seed559` — risco residual documentado, §1.3/1.5 do
  RELATORIO_PLANO_TECNICO). Protocolo definido: capturar com
  `NS3_LAUNCH_PREFIX="gdb -batch -ex run -ex 'bt 60' --args"` ANTES de
  qualquer segundo patch — decisão pendente do usuário (rerun com gdb vs.
  reportar 37/40 com o achado de estabilidade).
- **Tier M: RODANDO** (lançado diretamente 05/11 ~09:20, sem waiter — ver
  abaixo). 3 sims ns-3 ativas confirmadas; manifest
  `dataset_runs/campaign_manifest.jsonl`; log `dataset_runs/campaign.log`.
  ETA ~7 dias (~12/11).

## O que prendeu o waiter do Tier M (lição nova)

O waiter (04/11 18:33) nunca disparou: seu `pgrep -f "chain_base_papers.sh"`
casava **para sempre** contra o wrapper `/bin/bash -c` do próprio comando de
lançamento (ainda vivo, dormindo, com a string no cmdline). Falso positivo
clássico de `pgrep -f` — mesma família da lição do `scenario-three`. Correção:
zumbi + waiter mortos, Tier M lançado diretamente (o chain já havia
concluído). **Regra endurecida:** padrões de `pgrep`/`grep` de processos devem
usar âncora de executável ou o truque `[c]olchetes`, e o checador nunca deve
conter o padrão no próprio cmdline.

## Tier M — orçamento corrigido antes do disparo (04/11)

Dry-run provou que o `run_paper_baselines.py` expande **seeds × tuplas**
(cross product: 2 seeds × 3 tuplas = 6 runs) — o coletor original teria gerado
**225 runs/política (3× o plano)** e misturado lotes de 6 sims com jobs
scripted (~12 simultâneas = OOM). `collect_dataset_campaign.py` reescrito:
(1) **duas fases sequenciais** — fase 1 scripted (250 jobs, pool de 3) só
entra na fase 2 depois de terminar; fase 2 = 6 lotes, **um por vez**, cada um
com 25 seeds × 1 tupla e `--jobs 3`; (2) retomável (scripted pula pastas com
`database.db`; lotes sem `--force`); (3) `--workers > 3` rejeitado pelo
argparse. Dry-run final: **400 runs exatos** (~39.600 transições).

## Concluído (04/11)

**Chain executado (histórico):** `ns-o-ran-gym/examples/output/chain_base_papers.sh` —
lançado 04/11 15:32, concluído 05/11 03:53 (`chain_logs/chain.log`).

| Etapa | Conteúdo | ETA | Log |
|---|---|---|---|
| 1 | Treino BEAM seeds 705–710 (6 episódios, bandit persistente, `--skip-build`) → 1089 epochs ≥ 1000, ε no piso 0,05 | ~6,5 h (termina ~22:00) | `chain_logs/beam_train_cont.log` |
| 2 | 5 evals greedy BEAM (555–559, 3 workers, bandit congelado ≥1000 epochs) | +~2,5 h (~00:30) | `chain_logs/beam_eval_final.log` |
| 3 | Rerun dos 6 crashes Bordin → 40/40 (`run_paper_baselines.py --only … --force`, 3 workers, `--min-free-mb 3000`) | +~3–4 h (~04:00) | `real_runs/rerun_crashes.log` |

Na hora do lançamento: etapa 1 confirmada viva (`beam_run.py --mode train
--episodes 6 --seed 705` + executável ns-3
`build/scratch/ns3.38.rc1-scenario-three-default` a ~99% CPU; MemAvailable
8,5 GiB; nenhuma outra simulação rodando).

## Concluído

- **BEAM treino bloco 1 (03/11):** 5/5 episódios (seeds 700–704, 99 steps cada),
  exit 0, wall 19.448 s. Bandit persistente com 495 epochs de aprendizagem.
- **BEAM evals checkpoint (03/11):** 4/5 seeds (555/556/558/559; seed 557 morreu
  em corrida de `./ns3 configure` entre os 3 workers simultâneos). Preservadas
  em `paper_beam/eval_eps495/`; agregadas vs. Always-On (5 seeds) em
  `paper_beam/RESULTS_intermediate.md` + `results_intermediate_eps495.json`:
  **política greedy = tudo ON (ação 127, `bs_on=7,0`), ΔE = ΔThr = 0,0000% em
  todos os seeds** — com μ_ON > μ_OFF nas 7 células, o ponto fixo guloso do
  reward compartilhado é "tudo ligado" (resultado do protocolo fiel, não bug;
  bandit ε-schedule parcial ≈ 495 epochs).
- **Causa raiz da falha da seed 557 e correção:** três `beam_run.py` iniciados
  juntos rodaram `./ns3 configure` simultaneamente na mesma árvore ns-3
  (traceback `CalledProcessError` no `campaign.log`). Adicionada a flag
  `--skip-build` a `examples/beam_run.py` e `scripts/run_beam_campaign.py`
  (mesmo padrão já usado por `energy_saving.py`/`run_paper_baselines.py`);
  o chain faz um warm build serial antes das etapas.
- **Decisão de fidelidade do schedule (registrada no plano, §2):** o epoch do
  ε-schedule conta epochs de aprendizagem (soma dos counts por célula). As
  evals de 03/11 inflaram o contador (495 → 693) porque `act()` avança `epoch`
  em modo eval e o estado era salvo; o chain corrige o `bandit_state.json`
  (backup `bandit_state.json.epoch693.bak`) antes do treino e depois das evals.
  Código intacto (comportamento documentado em `tests/test_beam_bandit.py`;
  ε não afeta ações greedy).
- **Suíte de testes:** 93 passed
  (`test_es_env_unit.py`, `test_real_data.py`, `test_drl_shapes.py`,
  `test_agent_scripts.py`, `test_beam_bandit.py`).

## Aguarda usuário (não lançar sem aprovação)

- ~~Tier M~~ → **APROVADO e ENFILEIRADO pelo usuário (04/11 18:33)**: ver seção
  "Tier M enfileirado" abaixo.
- Após o Tier M: retreino Tabela I (~40 CPU-h) → avaliações live (~39 h).

## Tier M enfileirado (04/11/2026 18:33)

**Waiter:** `ns-o-ran-gym/examples/output/queue_tier_m.sh` (PID 1288014,
`setsid nohup`, log `dataset_runs/tier_m_queue.log`) — espera o chain atual
terminar (poll de 5 min + janela de confirmação de 10 min + checagem de nenhuma
sim ns-3 ativa) e então **executa** `scripts/collect_dataset_campaign.py
--workers 3` na mesma sessão desanexada (log `dataset_runs/campaign.log`).
Nunca há sims do chain e do Tier M ao mesmo tempo.

**Correção de orçamento aplicada antes do disparo** (dry-run provou o bug): o
`run_paper_baselines.py` expande **seeds × tuplas** (cross product: 2 seeds ×
3 tuplas = 6 runs), então o coletor anterior multiplicaria o plano por 3
(225 runs/política em vez de 75) e ainda misturaria lotes com jobs scripted
(até ~12 sims simultâneas = OOM). `collect_dataset_campaign.py` reescrito:
(1) **duas fases sequenciais** — fase 1 scripted (pool de 3, 250 jobs) só
entra na fase 2 depois de terminar; fase 2 = 6 lotes, **um por vez**, cada um
com 25 seeds × 1 tupla e `--jobs 3`; (2) retomável em ambas as fases (scripted
pula pastas com `database.db`; lotes rodam sem `--force`, o runner pula os
completos); (3) `--workers > 3` é rejeitado pelo argparse (regra de memória).
Dry-run final: **400 runs exatos** (~39.600 transições), 250 scripted + 6 lotes.

**Disk:** ~93 GB brutos (400 × ~233 MB) — 202 GB livres no /mnt/legitbet, cabe.
**ETA:** início após o chain (~04:00 de 05/11) + ~7 dias → ~11–12/11.

## Observações operacionais (lições desta rodada)

- Padrões de `pgrep -f` soltos (ex. `"scenario-three"`) casam o cmdline de
  wrappers alheios e travam a checagem de "máquina livre" — o chain usa padrão
  ancorado no caminho absoluto do executável ns-3.
- Ao editar um script bash em execução, trocar o arquivo por rename atômico
  (`os.replace`): o bash rodando mantém o fd do inode antigo e não é afetado.
- Eval simultânea de 3 workers exige `--skip-build` (CMake configure não é
  concorrência-segura); o build serial acontece uma vez, antes.
