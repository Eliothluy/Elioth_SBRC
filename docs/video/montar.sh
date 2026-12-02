#!/bin/bash
# Monta o vídeo de 2 minutos: narração -> dados -> cenas (em paralelo) -> junção com o áudio.
# Uso: bash docs/video/montar.sh          (PY=caminho/do/python para escolher outro interpretador)
set -euo pipefail
AQUI=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$AQUI/../../ns-o-ran-gym/.venv/bin/python}
SAIDA=$AQUI/../video_proposta_2min.mp4
CENAS="s1 s2 s3 s4 s5 s6 s7"

echo "== narração e linha do tempo"
"$PY" "$AQUI/narrar.py"
echo "== dados lidos dos resultados do projeto"
"$PY" "$AQUI/render.py" dados > "$AQUI/dados_usados.txt"
echo "== cenas (4 processos)"
printf "%s\n" $CENAS | xargs -P 4 -I{} "$PY" "$AQUI/render.py" cena {}
echo "== junção"
: > "$AQUI/cenas/lista.txt"
for s in $CENAS; do echo "file '$AQUI/cenas/$s.mp4'" >> "$AQUI/cenas/lista.txt"; done
ffmpeg -y -loglevel error -f concat -safe 0 -i "$AQUI/cenas/lista.txt" -i "$AQUI/narracao.wav" \
  -c:v copy -c:a aac -b:a 160k -ar 44100 -shortest -movflags +faststart "$SAIDA"
ffprobe -v error -show_entries format=duration,size:stream=codec_name,width,height,r_frame_rate,channels \
  -of default=nw=1 "$SAIDA"
echo "vídeo: $SAIDA"
