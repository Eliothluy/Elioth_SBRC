#!/bin/bash
# relanche_treina_cmdp.sh — CMDP (nossa proposta 1) no dataset compact70 calibrado:
# - piso primário: grade fina + grossa λ ∈ {0; 0,02; 0,05; 0,1; 0,2; 0,5; 1; 2; 5}
#   × 3 seeds com restrição multi-QoS (τ_SLA + κ_RLF);
# - Safe-IQL (críticos de custo Qc1/Qc2/Vc + filtro seguro, 3 seeds);
# - Soft Barrier (porta suave Eq. 5.1', T = 0,05·μ_AO, 3 seeds);
# - pisos secundários: grade λ ∈ {0; 0,5; 1; 2; 5; 10} × 3 seeds com multi-QoS.
# Retomável: pula treinos/etapas já concluídos.
# Uso: relanche_treina_cmdp.sh [raiz]
set -u
cd /mnt/legitbet/elioth_sbrc/ns-o-ran-gym
PY=.venv/bin/python
R=${1:-examples/output/dl_v2}
DS=$R/dataset_tierM_compact70.npz
[ -f "$DS" ] || DS=$R/dataset_tierM_final.npz
[ -f "$DS" ] || { echo "dataset ausente: $DS"; exit 1; }
[ -f "$R/sla_values.json" ] || { echo "sla_values.json ausente em $R"; exit 1; }
mkdir -p "$R/logs"

eval "$($PY - "$R/sla_values.json" <<'PYEOF'
import json, shlex, sys
s = json.load(open(sys.argv[1], encoding="utf-8"))
pisos = s["pisos_vazao_BporInd"]
prim = pisos[f"{s['delta_primario']:g}"]
outros = [v for v in pisos.values() if v != prim]
kappa_mean = s["limites_outagem"]["media"]
mu_ao = s["always_on"]["media"]["vazao_recompensa_BporInd"]["media"]
temp = round(0.05 * mu_ao, 2)
print(f"TAU_PRIM={prim}")
print(f"TAUS_ALL={shlex.quote(' '.join(str(t) for t in [prim, *outros]))}")
print(f"KAPPA_MEAN={kappa_mean:.6f}")
print(f"GATE_TEMP={temp:.2f}")
PYEOF
)"

# 1. Piso primário: grade multi-QoS (9 lambdas x 3 seeds = 27)
root_prim=$R/training/cmdp_final/tau$TAU_PRIM
n=$(ls "$root_prim"/PPO-2_lambda*_s*/training_summary.json 2>/dev/null | wc -l)
if [ "$n" -lt 27 ]; then
  echo "[cmdp $(date '+%F %T')] piso primario tau=$TAU_PRIM kappa=$KAPPA_MEAN ds=$DS ($n/27)"
  $PY scripts/run_cmdp_lambda_grid.py --dataset "$DS" \
    --lambdas 0 0.02 0.05 0.1 0.2 0.5 1 2 5 --seeds 0 1 2 \
    --qos-throughput-min "$TAU_PRIM" --qos-rlf-max "$KAPPA_MEAN" \
    --device cuda --workers 4 --output-root "$root_prim" \
    >> "$R/logs/6a_cmdp_treino_tau$TAU_PRIM.log" 2>&1
  echo "[cmdp $(date '+%F %T')] grade primaria exit=$? ($(ls "$root_prim"/PPO-2_lambda*_s*/training_summary.json 2>/dev/null | wc -l)/27)"
else
  echo "grade primaria tau=$TAU_PRIM ja concluida ($n/27)"
fi

# 2. Safe-IQL (Qc1/Qc2/Vc + dual condicionado + filtro seguro, 3 seeds)
for seed in 0 1 2; do
  out="$root_prim/PPO-2_safe_iql_s$seed"
  [ -f "$out/training_summary.json" ] && continue
  echo "[safe_iql $(date '+%F %T')] tau=$TAU_PRIM seed=$seed"
  $PY examples/ppo_2.py --dataset "$DS" --seed "$seed" --quiet --device cuda \
    --output-dir "$out" --cmdp-mode safe_iql \
    --qos-throughput-min "$TAU_PRIM" --qos-rlf-max "$KAPPA_MEAN" \
    --qos-lambda-init 0.1 --qos-lambda-lr 0.01 --qos-lambda-max 10 \
    --qos-tolerance 0.05 \
    >> "$R/logs/6a_cmdp_treino_tau$TAU_PRIM.log" 2>&1 &
done
wait

# 3. Soft Barrier (Eq. 5.1', janela 10, temperatura T = 0.05 * mu_AO, 3 seeds)
for seed in 0 1 2; do
  out="$root_prim/PPO-2_barrier_s$seed"
  [ -f "$out/training_summary.json" ] && continue
  echo "[barrier $(date '+%F %T')] tau=$TAU_PRIM T=$GATE_TEMP seed=$seed"
  $PY examples/ppo_2.py --dataset "$DS" --seed "$seed" --quiet --device cuda \
    --output-dir "$out" --cmdp-mode barrier \
    --qos-throughput-min "$TAU_PRIM" --gate-window 10 \
    --gate-temperature "$GATE_TEMP" \
    >> "$R/logs/6a_cmdp_treino_tau$TAU_PRIM.log" 2>&1 &
done
wait

# 4. Pisos secundários: grade 6 lambdas x 3 seeds = 18 cada
for tau in $TAUS_ALL; do
  [ "$tau" = "$TAU_PRIM" ] && continue
  root=$R/training/cmdp_final/tau$tau
  n=$(ls "$root"/*/training_summary.json 2>/dev/null | wc -l)
  if [ "$n" -ge 18 ]; then echo "piso tau=$tau ja concluido ($n/18)"; continue; fi
  echo "[cmdp $(date '+%F %T')] piso tau=$tau ($n/18 ja prontos)"
  $PY scripts/run_cmdp_lambda_grid.py --dataset "$DS" --lambdas 0 0.5 1 2 5 10 --seeds 0 1 2 \
    --qos-throughput-min "$tau" --qos-rlf-max "$KAPPA_MEAN" \
    --device cuda --workers 4 --output-root "$root" \
    >> "$R/logs/6a_cmdp_treino_tau$tau.log" 2>&1
  echo "[cmdp $(date '+%F %T')] piso tau=$tau exit=$? ($(ls "$root"/*/training_summary.json 2>/dev/null | wc -l)/18)"
done

echo "[cmdp $(date '+%F %T')] diagnostico de 1a acao:"
$PY scripts/diagnostico_acao_inicial.py --dataset "$DS" "$root_prim" \
  >> "$R/logs/6a_cmdp_diagnostico.log" 2>&1 || true
