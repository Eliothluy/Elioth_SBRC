#!/bin/bash
# relanche_avalia.sh — avaliações ao vivo (ns-3) de modelos treinados no cenário corrigido,
# 4 por vez (decisão de 26/11/2026; pico medido de ~1,1 GB por simulação).
# Uso: relanche_avalia.sh <fila.txt> <nome do log>
#   Cada linha da fila: <script de examples/>|<best_model.pt>|<pasta de saída>|<seed>
# O caminho de avaliação usa --skip-build para reutilizar o binário já compilado
# sem corrida de CMake. Retomável: pula avaliação concluída (por conteúdo).
#
# Correção de 07/12/2026. Em 06/12 a pasta eval/ ainda não existia: a redireção para
# <pasta>.stdout falhava e o comando não chegava a executar, mas `say "... exit=$?"`
# imprimia 0, porque o $? era o do `$(basename)` logo antes. As 123 avaliações foram
# dadas por feitas em 7 min, sem rodar uma única simulação. Agora a pasta é criada, o
# código de saída é guardado antes do say, e o script só sai com 0 se TODAS as
# avaliações da fila tiverem um bsState.txt completo (≥ 700 linhas, o critério da
# coleta). As 4 vagas são mantidas cheias: a vaga de um run que aborta é reutilizada
# logo, sem esperar o resto do lote.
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
  # Concluída = alguma pasta de run abaixo de $1 tem o bsState.txt inteiro. O
  # "Exit status: 0" do /usr/bin/time sozinho não basta: um episódio truncado
  # também pode sair com 0.
  local f
  for f in "$1"/*/bsState.txt; do
    [ -f "$f" ] || continue
    [ "$(wc -l < "$f")" -ge 700 ] && return 0
  done
  return 1
}

run_job() {
  local script model od seed rc
  IFS='|' read -r script model od seed <<< "$1"
  if eval_done "$od"; then say "$(basename "$od") já concluída"; return 0; fi
  if [ ! -f "$model" ]; then say "SEM MODELO $model — pulada"; return 1; fi
  mkdir -p "$(dirname "$od")"
  /usr/bin/time -v $PY examples/$script --eval-only --model "$model" --episodes 1 --seed "$seed" \
    --scenario-config $CFG --ns3-path $NS3 --ns3-output-folder "$od" --eval-output-dir "$od" \
    --skip-build > "$od.stdout" 2> "$od.time"
  rc=$?
  say "$(basename "$od") exit=$rc"
  return "$rc"
}

POR_LOTE=4   # decisao de 26/11/2026: pico medido de ~1,1 GB por simulacao no cenario corrigido
mapfile -t JOBS < <(grep -v '^[[:space:]]*$' "$FILA" | grep -v '^#')
total=${#JOBS[@]}
say "fila: $total avaliações, $POR_LOTE por vez"

i=0
while [ $i -lt $total ]; do
  while [ "$(jobs -rp | wc -l)" -ge "$POR_LOTE" ]; do sleep 10; done
  run_job "${JOBS[$i]}" &
  i=$((i + 1))
  sleep 5
done
wait

prontas=0
for linha in "${JOBS[@]}"; do
  IFS='|' read -r _ _ od _ <<< "$linha"
  eval_done "$od" && prontas=$((prontas + 1))
done
say "fim: $prontas/$total avaliações concluídas por conteúdo"
[ "$prontas" -eq "$total" ] || exit 1
