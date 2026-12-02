#!/bin/bash
# relanche_avalia.sh — avaliações ao vivo (ns-3) de modelos treinados no cenário corrigido,
# 4 por lote (decisão de 26/11/2026; pico medido de ~1,1 GB por simulação).
# Uso: relanche_avalia.sh <fila.txt> <nome do log>
#   Cada linha da fila: <script de examples/>|<best_model.pt>|<pasta de saída>|<seed>
# O caminho de avaliação usa --skip-build para reutilizar o binário já compilado
# sem corrida de CMake. Retomável: pula avaliação concluída (por conteúdo).
set -u
GYM=/mnt/legitbet/elioth_sbrc/ns-o-ran-gym
cd "$GYM" || exit 1
PY=.venv/bin/python
NS3=/mnt/legitbet/elioth_sbrc/ns-3-mmwave-oran
CFG=src/environments/scenario_configurations/paper_es_use_case.json
FILA=$1
NOME=$2
LOGS=examples/output/dl_v2/logs
mkdir -p "$LOGS"
say() { echo "[$NOME $(date '+%F %T')] $*" | tee -a "$LOGS/$NOME.log"; }

eval_done() {
  grep -q "Exit status: 0" "$1.time" 2>/dev/null && return 0
  local f
  for f in "$1"/*/bsState.txt; do
    [ -f "$f" ] && [ "$(wc -l < "$f")" -ge 700 ] && return 0
  done
  return 1
}

run_job() {
  local script model od seed
  IFS='|' read -r script model od seed <<< "$1"
  if eval_done "$od"; then say "$(basename "$od") já concluída"; return 0; fi
  if [ ! -f "$model" ]; then say "SEM MODELO $model — pulada"; return 0; fi
  /usr/bin/time -v $PY examples/$script --eval-only --model "$model" --episodes 1 --seed "$seed" \
    --scenario-config $CFG --ns3-path $NS3 --ns3-output-folder "$od" --eval-output-dir "$od" \
    --skip-build > "$od.stdout" 2> "$od.time"
  say "$(basename "$od") exit=$?"
}

POR_LOTE=4   # decisao de 26/11/2026: pico medido de ~1,1 GB por simulacao no cenario corrigido
mapfile -t JOBS < <(grep -v '^[[:space:]]*$' "$FILA" | grep -v '^#')
total=${#JOBS[@]}
lotes=$(((total + POR_LOTE - 1) / POR_LOTE))
say "fila: $total avaliações em $lotes lotes de até $POR_LOTE"
i=0
while [ $i -lt $total ]; do
  for k in 0 1 2 3; do
    j=$((i + k))
    [ $j -lt $total ] || break
    [ $k -gt 0 ] && sleep 5
    run_job "${JOBS[$j]}" &
  done
  wait
  say "lote $((i / POR_LOTE + 1))/$lotes concluído"
  i=$((i + POR_LOTE))
done
say "fim"
