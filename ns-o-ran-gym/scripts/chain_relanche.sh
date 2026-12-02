#!/bin/bash
# chain_relanche.sh — cadeia completa do cenário corrigido (trafficModel=5, downlink).
#   0. espera a campanha de linhas de base (chain_baselines_dl.sh) terminar
#   1. deriva os valores do SLA e a escala de recompensa do BEAM das linhas de base
#   2. BEAM (artigo base 2): 5 episódios de treino e 5 de avaliação
#   3. coleta do dataset (Tier M: 508 runs, 3 por vez)
#   4. monta o dataset (divisão 90/10, calibração só com o treino, conversão, validação)
#   5. Tabela I: treino (18, GPU) e avaliações ao vivo
#   6. CMDP: grade (54 treinos, GPU) e avaliações ao vivo
#   7. resumo
# As etapas são sequenciais (treino e simulação nunca juntos: regra de memória) e cada uma
# só começa se a anterior deu certo; o arquivo logs/<etapa>.ok marca o que terminou, e a
# cadeia pode ser religada que ela segue de onde parou.
# Lançar com:  setsid nohup bash scripts/chain_relanche.sh >/dev/null 2>&1 &
set -u
GYM=/mnt/legitbet/elioth_sbrc/ns-o-ran-gym
cd "$GYM" || exit 1
PY=.venv/bin/python
NS3=/mnt/legitbet/elioth_sbrc/ns-3-mmwave-oran
R=examples/output/dl_v2
LOGS=$R/logs
CFG=src/environments/scenario_configurations/paper_es_use_case.json
mkdir -p "$LOGS"
exec 9>"$R/relanche.lock"
flock -n 9 || { echo "chain_relanche ja esta rodando"; exit 0; }
say() { echo "[relanche $(date '+%F %T')] $*" | tee -a "$LOGS/relanche.log"; }
ok() { [ -f "$LOGS/$1.ok" ]; }
marcar() { touch "$LOGS/$1.ok"; }
parar() { say "etapa $1 FALHOU — cadeia parada (ver $LOGS/$1.log)"; exit 0; }

say "aguardando a campanha de linhas de base"
until grep -q "campanha de baselines terminada" "$R/baselines.log" 2>/dev/null; do sleep 120; done

if ! ok 1_deriva; then
  say "etapa 1: valores do SLA e escala do BEAM a partir das linhas de base"
  $PY scripts/deriva_valores.py --raiz $R > "$LOGS/1_deriva.log" 2>&1 || parar 1_deriva
  marcar 1_deriva
  say "etapa 1 ok: $(grep 'mu_AO' "$LOGS/1_deriva.log" | cut -c1-160)"
fi

if ! ok 2_beam; then
  say "etapa 2: BEAM — 5 episódios de treino e 5 de avaliação"
  $PY scripts/run_beam_campaign.py --train-episodes 5 --train-seed-base 700 \
    --eval-seeds 555 556 557 558 559 --output-root $R/paper_beam --workers 3 \
    --quantiles-file $R/beam_quantiles.json --skip-build --config $CFG --ns3_path $NS3 \
    > "$R/paper_beam.log" 2>&1
  say "etapa 2: BEAM exit=$? ($(grep -c 'eval seed .*: exit=0' "$R/paper_beam.log" 2>/dev/null)/5 avaliações ok)"
  marcar 2_beam
fi

if ! ok 3_coleta; then
  say "etapa 3: coleta do dataset (Tier M, 3 por vez)"
  $PY scripts/collect_dataset_campaign.py --output-dir $R/dataset_runs --workers 3 \
    >> "$R/dataset_runs.log" 2>&1
  say "etapa 3: coleta exit=$?"
  marcar 3_coleta
fi

if ! ok 4_dataset; then
  say "etapa 4: montagem do dataset"
  bash scripts/relanche_constroi_dataset.sh $R > "$LOGS/4_dataset.log" 2>&1 || parar 4_dataset
  marcar 4_dataset
  say "etapa 4 ok: $(grep 'VALIDACAO' "$LOGS/4_dataset.log" | cut -c1-160)"
fi

if ! ok 5a_tabela_i; then
  say "etapa 5a: treino da Tabela I (18 treinos, GPU)"
  bash scripts/relanche_tabela_i.sh $R > "$LOGS/5a_tabela_i.log" 2>&1
  n=$(ls $R/training/tabela_i_tierM/*/s*/training_summary.json 2>/dev/null | wc -l)
  say "etapa 5a: $n/18 treinos com resumo"
  [ "$n" -ge 18 ] || parar 5a_tabela_i
  marcar 5a_tabela_i
fi

if ! ok 5b_tabela_i_eval; then
  say "etapa 5b: avaliações ao vivo da Tabela I"
  $PY scripts/relanche_filas.py tabela-i $R > /dev/null || parar 5b_tabela_i_eval
  bash scripts/relanche_avalia.sh $R/fila_tabela_i.txt 5b_tabela_i_eval > /dev/null 2>&1
  say "etapa 5b: $(grep -l 'Exit status: 0' $R/eval/tabela_i_tierM/*_r555.time 2>/dev/null | wc -l) avaliações na seed 555 ok"
  marcar 5b_tabela_i_eval
fi

if ! ok 6a_cmdp_treino; then
  say "etapa 6a: grade do CMDP (54 treinos, GPU)"
  bash scripts/relanche_treina_cmdp.sh $R > "$LOGS/6a_cmdp_treino.log" 2>&1
  n=$(ls $R/training/cmdp_final/*/*/training_summary.json 2>/dev/null | wc -l)
  say "etapa 6a: $n/54 treinos com resumo"
  [ "$n" -ge 54 ] || parar 6a_cmdp_treino
  marcar 6a_cmdp_treino
fi

if ! ok 6b_cmdp_eval; then
  say "etapa 6b: avaliações ao vivo do CMDP"
  $PY scripts/relanche_filas.py cmdp $R > /dev/null || parar 6b_cmdp_eval
  bash scripts/relanche_avalia.sh $R/fila_cmdp.txt 6b_cmdp_eval > /dev/null 2>&1
  marcar 6b_cmdp_eval
fi

$PY scripts/summarize_tierM.py > "$LOGS/7_resumo.log" 2>&1
say "etapa 7: resumo exit=$? -> $R/tierM_SUMMARY.md"
say "fim"
