#!/bin/bash
# relanche_beam_completo.sh — completa o treino do BEAM no cenário corrigido
# APÓS a coleta do Tier M terminar (NÃO executar enquanto as 4 vagas ns-3 estiverem
# ocupadas!). Corrige epoch de 990 (inflado pelo bug pré-fixo de eval) para 495,
# roda +6 episódios de treino (seeds 705..710 -> ~1089 épocas totais cobrindo todo
# o decaimento epsilon 1 -> 0,05 em 1000 épocas), arquiva a avaliação anterior e
# reavalia nas seeds 555..559 com bandit congelado e --skip-build.
set -euo pipefail
cd /mnt/legitbet/elioth_sbrc/ns-o-ran-gym
PY=.venv/bin/python
NS3=/mnt/legitbet/elioth_sbrc/ns-3-mmwave-oran
CFG=src/environments/scenario_configurations/paper_es_use_case.json
ROOT=${1:-examples/output/dl_v2/paper_beam}
QNT=${2:-examples/output/dl_v2/beam_quantiles.json}

# 1. Backup e restaura epoch = sum(counts[0]) (= 495) se ainda nao foi feito
$PY - "$ROOT/bandit_state.json" "$ROOT/bandit_state_pre_fix_495.json" <<'PYEOF'
import json, shutil, sys
from pathlib import Path
src, bak = Path(sys.argv[1]), Path(sys.argv[2])
if not src.is_file():
    raise SystemExit(f"bandit_state ausente: {src}")
if not bak.is_file():
    shutil.copy2(src, bak)
data = json.loads(src.read_text(encoding="utf-8"))
real_epoch = int(sum(data["counts"][0]))
if int(data["epoch"]) != real_epoch and real_epoch < 1000:
    print(f"Restaurando epoch: {data['epoch']} -> {real_epoch}")
    data["epoch"] = real_epoch
    src.write_text(json.dumps(data), encoding="utf-8")
else:
    print(f"bandit epoch={data['epoch']} real_counts={real_epoch} (mantido)")
PYEOF

# 2. Continua treino (+6 episodios -> ~1089 epocas totais, epsilon -> 0.05)
current_epoch=$($PY -c "import json; d=json.load(open('$ROOT/bandit_state.json')); print(int(sum(d['counts'][0])))")
if [ "$current_epoch" -lt 1000 ]; then
  echo "[beam] epoch=$current_epoch < 1000: executando +6 episodios de treino (seeds 705..710)"
  $PY examples/beam_run.py --mode train --episodes 6 --seed 705 \
    --bandit-state "$ROOT/bandit_state.json" \
    --config "$CFG" --ns3_path "$NS3" --output_folder "$ROOT/train" \
    --quantiles-file "$QNT" --skip-build \
    >> "$ROOT/beam_complete.log" 2>&1
else
  echo "[beam] treino ja atingiu $current_epoch >= 1000 epocas"
fi

# 3. Arquiva avaliacao antiga (de epoch=495) e reavalia seeds 555..559
if [ -d "$ROOT/eval" ] && [ ! -d "$ROOT/eval_ep495" ]; then
  mv "$ROOT/eval" "$ROOT/eval_ep495"
fi

$PY scripts/run_beam_campaign.py --skip-train --eval-seeds 555 556 557 558 559 \
  --output-root "$ROOT" --workers 4 --quantiles-file "$QNT" \
  --skip-build --config "$CFG" --ns3_path "$NS3" \
  >> "$ROOT/beam_complete.log" 2>&1
echo "[beam] reavaliacao concluida em $ROOT/eval"
