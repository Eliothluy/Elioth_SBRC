#!/bin/bash
# relanche_tabela_i.sh — treino da Tabela I do artigo base no dataset do cenário corrigido
# (PPO-1..PPO-5 como IQL e REM-DQN+CQL, 3 seeds de treino, GPU). Retomável: pula todo
# treino que já tem training_summary.json. Uso: relanche_tabela_i.sh [raiz]
set -u
cd /mnt/legitbet/elioth_sbrc/ns-o-ran-gym
R=${1:-examples/output/dl_v2}
OUT=$R/training/tabela_i_tierM
DS=$R/dataset_tierM_final.npz
DEV=cuda
STEPS_PPO=${STEPS_PPO:-1200000}   # teste de fumaça: STEPS_PPO=300 STEPS_DQN=256
STEPS_DQN=${STEPS_DQN:-200000}
[ -f "$DS" ] || { echo "dataset ausente: $DS"; exit 1; }
mkdir -p "$OUT"

run_agent () {
  local script=$1 name=$2 seed=$3 steps=$4
  [ -f "$OUT/$name/s$seed/training_summary.json" ] && return 0
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 /usr/bin/time -v \
    .venv/bin/python examples/$script --dataset $DS --total-timesteps $steps --seed $seed --quiet \
    --device $DEV --output-dir $OUT/$name/s$seed > $OUT/${name}_s${seed}.stdout 2> $OUT/${name}_s${seed}.time
  echo "$name s$seed exit=$? $(date +%H:%M)" >> $OUT/status.log
}

for seed in 0 1 2; do
  run_agent ppo_1.py ppo_1 $seed $STEPS_PPO &
  run_agent ppo_2.py ppo_2 $seed $STEPS_PPO &
  run_agent ppo_3.py ppo_3 $seed $STEPS_PPO &
  run_agent ppo_4.py ppo_4 $seed $STEPS_PPO &
  wait
  run_agent ppo_5.py ppo_5 $seed $STEPS_PPO &
  run_agent dqn.py   dqn   $seed $STEPS_DQN &
  wait
done
echo "ALL_DONE $(date +%H:%M)" >> $OUT/status.log
