#!/bin/bash
# chain_relanche2.sh — continuação da cadeia do cenário corrigido com 4 simulações em
# paralelo (decisão de 26/11/2026; pico medido de ~1,1 GB por simulação).
# Pré-condições ao disparar:
#   - o treino do BEAM roda sozinho (1 simulação, sequencial, bandit persistente);
#   - a coleta do Tier M roda com 3 workers; o PID do coletor está em dataset_runs.pid.
# Etapas:
#   A. espera o treino do BEAM terminar
#   B. na vaga do BEAM, em sequência: refaz a linha de base que crashou e roda as 5
#      avaliações do BEAM (bandit congelado)
#   C. religa a coleta do Tier M com 4 workers (perde só os runs parciais em curso —
#      o coletor retoma por conteúdo: bsState.txt completo)
#   D. espera a coleta; dataset; Tabela I (treino + 42 avaliações); CMDP (54 treinos +
#      54 avaliações); resumo — 4 avaliações por lote
# `logs/<etapa>.ok` marca o que terminou; religar a cadeia faz ela seguir de onde parou.
# Lançar com:  setsid nohup bash scripts/chain_relanche2.sh >/dev/null 2>&1 &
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

# ---- A: treino do BEAM -------------------------------------------------------
if ! ok 2_beam_treino; then
  say "A: esperando o treino do BEAM terminar (a coleta do Tier M segue nas outras 3 vagas)"
  while pgrep -f "examples/beam_run.py --mode train" > /dev/null; do sleep 120; done
  say "A: treino do BEAM terminado ($(grep -c 'episode done' "$R/paper_beam.log" 2>/dev/null)/5 episódios concluídos)"
  marcar 2_beam_treino
fi

# ---- B: vaga do BEAM ---------------------------------------------------------
if ! ok 2_beam; then
  falhas=$($PY -c "import json; print(' '.join(j['name'] for j in json.load(open('$R/baselines/manifest.json'))['jobs'] if j.get('status') != 'ok'))")
  if [ -n "$falhas" ]; then
    say "B1: refaz a(s) linha(s) de base sem sucesso: $falhas"
    # Sob o gdb: se o ns-3 abortar de novo, a pilha fica no stderr da pasta do run.
    # shellcheck disable=SC2086
    NS3_LAUNCH_PREFIX="gdb -batch -ex run -ex 'bt 60' --args" \
    $PY scripts/run_paper_baselines.py --config $CFG --ns3-path $NS3 --output-dir $R/baselines \
      --only $falhas --force --jobs 1 --min-free-mb 3000 --skip-build >> "$R/baselines_rerun.log" 2>&1
    say "B1: exit=$?"
    ainda=$($PY -c "import json; print(' '.join(j['name'] for j in json.load(open('$R/baselines/manifest.json'))['jobs'] if j.get('status') != 'ok'))")
    [ -n "$ainda" ] && say "B1: continua sem sucesso após a repetição: $ainda (não bloqueia a cadeia; a pilha do gdb, se houver, está no stderr do run)"
  fi
  say "B2: avaliações do BEAM (bandit congelado; 1 vaga, sequenciais)"
  $PY scripts/run_beam_campaign.py --skip-train --eval-seeds 555 556 557 558 559 \
    --output-root $R/paper_beam --workers 1 --quantiles-file $R/beam_quantiles.json \
    --skip-build --config $CFG --ns3_path $NS3 >> "$R/paper_beam.log" 2>&1
  say "B2: BEAM avaliações exit=$?"
  marcar 2_beam
fi

# ---- C: coleta do Tier M -----------------------------------------------------
# Um run só conta por conteúdo (bsState.txt completo), nunca pela saída do processo: em
# 27/11 a cadeia marcou a etapa como ok depois de o coletor recusar --workers 4 e a
# máquina ficou 14 h parada.
coletor_vivo() { ps -eo args -ww | grep -q '^\.venv/bin/python scripts/collect_dataset_campaign\.py'; }

if ! ok 3_coleta; then
  if coletor_vivo; then
    say "C: a coleta do Tier M já está rodando; esperando ela terminar"
    while coletor_vivo; do sleep 300; done
  fi
  passada=1
  while [ "$passada" -le 4 ]; do
    completos=$($PY scripts/tier_m_progresso.py --raiz $R --campo completos)
    planejados=$($PY scripts/tier_m_progresso.py --raiz $R --campo planejados)
    if [ "$planejados" -gt 0 ] && [ $((completos * 100)) -ge $((planejados * 97)) ]; then
      say "C: $completos/$planejados runs completos (≥ 97%)"
      break
    fi
    say "C: passada $passada da coleta com 4 workers ($($PY scripts/tier_m_progresso.py --raiz $R))"
    $PY scripts/collect_dataset_campaign.py --output-dir $R/dataset_runs --workers 4 \
      >> "$R/dataset_runs.log" 2>&1
    say "C: passada $passada exit=$? ($($PY scripts/tier_m_progresso.py --raiz $R))"
    passada=$((passada + 1))
  done
  completos=$($PY scripts/tier_m_progresso.py --raiz $R --campo completos)
  planejados=$($PY scripts/tier_m_progresso.py --raiz $R --campo planejados)
  if [ "$completos" -lt $((planejados * 90 / 100)) ]; then
    say "C: só $completos/$planejados runs completos após as passadas — cadeia parada"
    parar 3_coleta
  fi
  say "C: coleta considerada concluída com $completos/$planejados runs completos"
  marcar 3_coleta
fi

# ---- D: resto da cadeia ------------------------------------------------------
# Avaliações concluídas por conteúdo: pastas de run (<pasta>/<uuid>/) com o
# bsState.txt inteiro (≥ 700 linhas), o mesmo critério da coleta.
contar_avaliacoes() {
  local n=0 f
  for f in "$1"/*/*/bsState.txt; do
    [ -f "$f" ] || continue
    [ "$(wc -l < "$f")" -ge 700 ] && n=$((n + 1))
  done
  echo "$n"
}

if ! ok 4_dataset; then
  say "D: montagem do dataset"
  bash scripts/relanche_constroi_dataset.sh $R > "$LOGS/4_dataset.log" 2>&1 || parar 4_dataset
  marcar 4_dataset
  say "D: dataset ok: $(grep 'VALIDACAO' "$LOGS/4_dataset.log" | cut -c1-160)"
fi

if ! ok 5a_tabela_i; then
  say "D: treino da Tabela I (18 treinos, GPU)"
  bash scripts/relanche_tabela_i.sh $R > "$LOGS/5a_tabela_i.log" 2>&1
  n=$(ls $R/training/tabela_i_tierM/*/s*/training_summary.json 2>/dev/null | wc -l)
  say "D: $n/18 treinos da Tabela I com resumo"
  [ "$n" -ge 18 ] || parar 5a_tabela_i
  marcar 5a_tabela_i
fi

if ! ok 5b_tabela_i_eval; then
  say "D: avaliações ao vivo da Tabela I (42, 4 por vez)"
  $PY scripts/relanche_filas.py tabela-i $R > /dev/null || parar 5b_tabela_i_eval
  # 07/12/2026: a saída do script era descartada e a etapa era marcada sem conferir;
  # em 06/12 as 42 avaliações "terminaram" em 2 min sem rodar. Agora a saída fica no
  # log e a etapa só passa com pelo menos 80% das avaliações completas por conteúdo.
  bash scripts/relanche_avalia.sh $R/fila_tabela_i.txt 5b_tabela_i_eval > "$LOGS/5b_tabela_i_eval.saida" 2>&1
  rc=$?
  n=$(contar_avaliacoes $R/eval/tabela_i_tierM)
  say "D: avaliações da Tabela I: $n/42 completas por conteúdo (exit=$rc)"
  [ "$n" -ge 34 ] || parar 5b_tabela_i_eval
  marcar 5b_tabela_i_eval
fi

if ! ok 6a_cmdp_treino; then
  say "D: grade do CMDP (54 treinos, GPU)"
  bash scripts/relanche_treina_cmdp.sh $R > "$LOGS/6a_cmdp_treino.log" 2>&1
  n=$(ls $R/training/cmdp_final/*/*/training_summary.json 2>/dev/null | wc -l)
  say "D: $n/54 treinos do CMDP com resumo"
  [ "$n" -ge 54 ] || parar 6a_cmdp_treino
  marcar 6a_cmdp_treino
fi

if ! ok 6b_cmdp_eval; then
  say "D: avaliações ao vivo do CMDP (81, 4 por vez)"
  $PY scripts/relanche_filas.py cmdp $R > /dev/null || parar 6b_cmdp_eval
  # Mesma conferência da Tabela I (07/12/2026): saída no log e 80% completas por conteúdo.
  bash scripts/relanche_avalia.sh $R/fila_cmdp.txt 6b_cmdp_eval > "$LOGS/6b_cmdp_eval.saida" 2>&1
  rc=$?
  n=$(contar_avaliacoes $R/eval/cmdp_live)
  say "D: avaliações do CMDP: $n/81 completas por conteúdo (exit=$rc)"
  [ "$n" -ge 65 ] || parar 6b_cmdp_eval
  marcar 6b_cmdp_eval
fi

$PY scripts/summarize_tierM.py > "$LOGS/7_resumo.log" 2>&1
say "D: resumo exit=$? -> $R/tierM_SUMMARY.md"
say "fim"
