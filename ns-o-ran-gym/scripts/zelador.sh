#!/bin/bash
# zelador.sh — mantém a campanha do cenário corrigido rodando mesmo quando a máquina
# reinicia ou um processo morre. Roda FORA da sessão do ZCode, pelo cron do usuário:
# a cada 10 minutos e alguns minutos após o boot. Os processos desanexados e as
# sentinelas da sessão morrem com a máquina (28/11/2026: dois reboots, ~49 h parado).
#
# O que faz em cada chamada (idempotente):
#   1. se existe examples/output/dl_v2/PAUSAR, não faz nada (crie o arquivo para
#      parar a campanha de propósito; apague para o zelador voltar a religar);
#   2. lê a última linha do log da cadeia: se a cadeia terminou (": fim") ou parou por
#      erro ("cadeia parada"), não faz nada — erro precisa de decisão humana;
#   3. se a cadeia está viva, não faz nada: é ela quem gerencia o coletor;
#   4. senão religa o coletor do Tier M (se a coleta ainda não foi dada por concluída)
#      e a cadeia; ambos retomam de onde pararam (marcos *.ok, runs completos por
#      conteúdo).
# Uso manual:  bash scripts/zelador.sh [--simular]    (rodar a partir de qualquer pasta)
set -u
GYM=/mnt/legitbet/elioth_sbrc/ns-o-ran-gym
R=$GYM/examples/output/dl_v2
LOGS=$R/logs
SIMULAR=0
[ "${1:-}" = "--simular" ] && SIMULAR=1
# O cron não herda o PATH da sessão; o ./ns3 do coletor precisa do cmake do usuário.
export PATH="/home/eliothluy/.local/bin:/usr/local/bin:/usr/bin:/bin"
cd "$GYM" || exit 1
mkdir -p "$LOGS"

falar() { echo "[zelador $(date '+%F %T')] $*"; }
acao() { if [ "$SIMULAR" -eq 1 ]; then falar "SIMULARIA: $*"; else falar "$*"; fi; }

cadeia_viva() { ps -eo args -ww | grep -q '^bash scripts/chain_relanche2.sh$'; }
coletor_vivo() { ps -eo args -ww | grep -q '^\.venv/bin/python scripts/collect_dataset_campaign\.py'; }

liberar_trava() {
  # Uma cadeia morta deixa o filho `sleep` segurando a trava (flock) por até 5 min,
  # e a cadeia nova sai sem avisar. Derruba esse órfão antes de religar.
  flock -n "$R/relanche.lock" true 2>/dev/null && return 0
  local p
  for p in $(fuser "$R/relanche.lock" 2>/dev/null); do
    ps -o args= -p "$p" 2>/dev/null | grep -q 'chain_relanche2\.sh$' || kill "$p" 2>/dev/null
  done
  sleep 2
}

if [ -f "$R/PAUSAR" ]; then exit 0; fi
if [ ! -f "$LOGS/relanche.log" ]; then exit 0; fi

ultima=$(grep '^\[relanche ' "$LOGS/relanche.log" | tail -n 1)
# A cadeia termina com a linha "[relanche ...] fim". Até 07/12/2026 o padrão era só
# ": fim": nunca casava, e o zelador religava a cadeia a cada 10 min (122 vezes num dia).
case "$ultima" in
  *"] fim"*) exit 0 ;;
  *": fim"*) exit 0 ;;
  *"cadeia parada"*) exit 0 ;;
esac

if cadeia_viva; then exit 0; fi

motivo="cadeia não está viva"
if coletor_vivo; then
  acao "$motivo; coletor do Tier M já está vivo — religando só a cadeia"
else
  if [ -f "$LOGS/3_coleta.ok" ]; then
    acao "$motivo; coleta já concluída — religando só a cadeia"
  else
    acao "$motivo; religando o coletor do Tier M (4 workers) e a cadeia | $(.venv/bin/python scripts/tier_m_progresso.py 2>/dev/null)"
    if [ "$SIMULAR" -eq 0 ]; then
      setsid nohup .venv/bin/python scripts/collect_dataset_campaign.py \
        --output-dir examples/output/dl_v2/dataset_runs --workers 4 \
        >> "$R/dataset_runs.log" 2>&1 < /dev/null &
      sleep 5
      ps -eo pid,args -ww | awk '$2==".venv/bin/python" && $3=="scripts/collect_dataset_campaign.py" {print $1}' \
        | head -n 1 > "$R/dataset_runs.pid"
    fi
  fi
fi
if [ "$SIMULAR" -eq 0 ]; then
  liberar_trava
  echo "[$(date '+%F %T')] o zelador religou a campanha após reinicialização ou morte de processo" >> "$LOGS/relanche.log"
  setsid nohup bash scripts/chain_relanche2.sh >/dev/null 2>&1 < /dev/null &
fi
