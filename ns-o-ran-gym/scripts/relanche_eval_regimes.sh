#!/bin/bash
# relanche_eval_regimes.sh — avaliação ao vivo em regimes fora da distribuição
# principal / carga moderada APÓS o término do Tier M e dos treinos CMDP/Safe-IQL:
#   Regime A (xi2): posicionamento não-uniforme paper_es_use_case_xi2.json (xi=2)
#   Regime B (lowload_ues3): carga reduzida paper_es_use_case_lowload_ues3.json (21 UEs)
# NÃO executar enquanto as 4 vagas ns-3 do Tier M estiverem ocupadas!
set -euo pipefail
cd /mnt/legitbet/elioth_sbrc/ns-o-ran-gym
PY=.venv/bin/python
NS3=/mnt/legitbet/elioth_sbrc/ns-3-mmwave-oran
R=${1:-examples/output/dl_v2}
LOGS=$R/logs
mkdir -p "$LOGS"

CFG_XI2=src/environments/scenario_configurations/paper_es_use_case_xi2.json
CFG_LOW=src/environments/scenario_configurations/paper_es_use_case_lowload_ues3.json

# Descobre o tau primario em sla_values.json
TAU_PRIM=$($PY -c "import json; s=json.load(open('$R/sla_values.json')); print(s['pisos_vazao_BporInd'][f\"{s['delta_primario']:g}\"])")

# Modelos candidatos (podem ser sobrescritos por variaveis de ambiente)
MODEL_TAB1=${MODEL_TAB1:-"$R/training/tabela_i_tierM/ppo_1/s0/best_model.pt"}
MODEL_CMDP=${MODEL_CMDP:-"$R/training/cmdp_final/tau$TAU_PRIM/PPO-2_lambda0.1_s0/best_model.pt"}
MODEL_SAFE=${MODEL_SAFE:-"$R/training/cmdp_final/tau$TAU_PRIM/PPO-2_safe_iql_s0/best_model.pt"}
MODEL_BARR=${MODEL_BARR:-"$R/training/cmdp_final/tau$TAU_PRIM/PPO-2_barrier_s0/best_model.pt"}

run_regime() {
  local tag=$1 cfg=$2
  local base="$R/eval/regimes/$tag"
  mkdir -p "$base"

  echo "[$tag $(date '+%F %T')] baselines always_on + static(4,2,0,1)"
  $PY scripts/run_paper_baselines.py --config "$cfg" --ns3-path "$NS3" \
    --output-dir "$base/baselines" --baselines always_on static \
    --tuples 4,2,0,1 --seeds 555 556 557 558 559 --jobs 4 --skip-build \
    >> "$LOGS/regimes_${tag}.log" 2>&1

  local fila="$base/fila_agents.txt"
  : > "$fila"
  for seed in 555 556 557 558 559; do
    [ -f "$MODEL_TAB1" ] && echo "ppo_1.py|$MODEL_TAB1|$base/ppo_1_s0_r${seed}|${seed}" >> "$fila"
    [ -f "$MODEL_CMDP" ] && echo "ppo_2.py|$MODEL_CMDP|$base/cmdp_best_r${seed}|${seed}" >> "$fila"
    [ -f "$MODEL_SAFE" ] && echo "ppo_2.py|$MODEL_SAFE|$base/safe_iql_s0_r${seed}|${seed}" >> "$fila"
    [ -f "$MODEL_BARR" ] && echo "ppo_2.py|$MODEL_BARR|$base/barrier_s0_r${seed}|${seed}" >> "$fila"
  done

  if [ -s "$fila" ]; then
    echo "[$tag $(date '+%F %T')] avaliando agentes em $(wc -l < "$fila") runs"
    mapfile -t JOBS < "$fila"
    total=${#JOBS[@]}
    i=0
    while [ $i -lt $total ]; do
      for k in 0 1 2 3; do
        j=$((i + k))
        [ $j -lt $total ] || break
        IFS='|' read -r script model od seed <<< "${JOBS[$j]}"
        if [ -f "$od/evaluation_summary.json" ]; then continue; fi
        [ $k -gt 0 ] && sleep 5
        /usr/bin/time -v $PY examples/$script --eval-only --model "$model" --episodes 1 --seed "$seed" \
          --scenario-config "$cfg" --ns3-path "$NS3" --ns3-output-folder "$od" --eval-output-dir "$od" \
          --skip-build > "$od.stdout" 2> "$od.time" &
      done
      wait
      i=$((i + 4))
    done
  fi
  echo "[$tag $(date '+%F %T')] concluido"
}

run_regime xi2 "$CFG_XI2"
run_regime lowload_ues3 "$CFG_LOW"
