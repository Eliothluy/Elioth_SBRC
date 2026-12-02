#!/bin/bash
# relanche_constroi_dataset.sh — dataset offline do Tier M no cenário corrigido:
# runs validados -> divisão 90/10 -> calibração (reward + estado) só com treino
# -> conversão 85-d e compact70 -> validação.
# Uso: relanche_constroi_dataset.sh [pasta raiz]   (padrão: examples/output/dl_v2)
set -euo pipefail
cd /mnt/legitbet/elioth_sbrc/ns-o-ran-gym
PY=.venv/bin/python
R=${1:-examples/output/dl_v2}
DS=$R/dataset_tierM_final.npz
DS70=$R/dataset_tierM_compact70.npz
MIN_RUNS=${MIN_RUNS:-100}   # teste de fumaça: MIN_RUNS=3
CAL=$R/reward_calibration_tierM_trainonly.npz
SCAL=$R/state_calibration_tierM_trainonly.npz

$PY - "$R" "$MIN_RUNS" <<'PYEOF'
import glob, json, os, sys
R, MIN_RUNS = sys.argv[1], int(sys.argv[2])
uuids = sorted(set(
    os.path.dirname(f)
    for padrao in (f"{R}/dataset_runs/*/*/bsState.txt", f"{R}/dataset_runs/*/*/*/bsState.txt")
    for f in glob.glob(padrao)
    if sum(1 for _ in open(f)) >= 700 and os.path.isfile(os.path.dirname(f) + "/database.db")
))
assert len(uuids) >= MIN_RUNS, f"poucos runs completos para o Tier M: {len(uuids)}"
val = set(uuids[9::10])
train = [u for u in uuids if u not in val]
json.dump({"train": train, "val": sorted(val), "total": len(uuids)},
          open(f"{R}/final_split.json", "w"), indent=2)
print(f"uuids validos: {len(uuids)} | treino: {len(train)} | validacao: {len(val)}")
PYEOF

ARGS_TRAIN=()
while IFS= read -r u; do ARGS_TRAIN+=("--run-dir" "$u"); done < <($PY -c "import json; print('\n'.join(json.load(open('$R/final_split.json'))['train']))")
$PY examples/fit_reward_calibration.py "${ARGS_TRAIN[@]}" --output "$CAL" 2>&1 | tail -n 1
$PY examples/fit_state_calibration.py "${ARGS_TRAIN[@]}" --output "$SCAL" 2>&1 | tail -n 10

ARGS_ALL=()
while IFS= read -r u; do ARGS_ALL+=("--run-dir" "$u"); done < <($PY -c "import json; print('\n'.join(json.load(open('$R/final_split.json'))['train'] + json.load(open('$R/final_split.json'))['val']))")
$PY examples/collect_real_dataset.py "${ARGS_ALL[@]}" \
  --calibration-file "$CAL" --state-calibration-file "$SCAL" \
  --state-variant full --agent PPO-2 --output "$DS" 2>&1 | tail -n 3
$PY examples/collect_real_dataset.py "${ARGS_ALL[@]}" \
  --calibration-file "$CAL" --state-calibration-file "$SCAL" \
  --state-variant compact --agent PPO-2 --output "$DS70" 2>&1 | tail -n 3

$PY - "$DS" "$DS70" <<'PYEOF'
import sys
import numpy as np
for path in sys.argv[1:]:
    d = np.load(path, allow_pickle=True)
    eps = d["episode_ids"]
    obs = d["observations"]
    p99 = np.quantile(obs, 0.99, axis=0)
    compressed = int((p99 < 0.1).sum())
    print(
        f"VALIDACAO ({path}): {len(eps)} transicoes | {len(set(eps.tolist()))} episodios | "
        f"obs {obs.shape} | features p99<0.1: {compressed}/{obs.shape[1]}"
    )
PYEOF
echo "DATASET_FINAL_PRONTO"
