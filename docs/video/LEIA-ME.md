# Vídeo de 2 minutos sobre a proposta

`../video_proposta_2min.mp4` — 1920×1080, 30 fps, 120,000 s, narração em português (voz sintética)
e legendas queimadas. Legendas avulsas: `legendas.srt`.

## O que o vídeo mostra

1. **Abertura** — a analogia da loja: fechar derruba a conta de luz e as vendas.
2. **O problema** — 7 células, 63 usuários, uma decisão a cada 0,1 s; a nota do agente é uma soma
   ponderada em que a qualidade de serviço é só um desconto, nunca uma regra.
3. **Evidência 1** — heurísticas de referência gastam mais energia por dado entregue (até 2,05×).
4. **Evidência 2** — os 6 agentes do artigo base, treinados com 50.093 transições e avaliados ao vivo:
   5 desligam praticamente toda a rede; o que restou nunca desligou uma célula.
5. **A proposta** — a multa entra no objetivo (CMDP): o prêmio de energia só é pago com o piso de
   vazão cumprido; cada valor da multa dá um agente; juntos desenham a fronteira economia × serviço.
6. **Primeiros resultados (parciais)** — sem multa (λ = 0) o agente colapsa; com multa (λ ≥ 0,5) nunca
   desliga célula. A restrição elimina o colapso; o ponto intermediário ainda não foi encontrado.
7. **Encerramento** — a pergunta de pesquisa e os próximos passos.

## De onde vêm os números

Nenhum número é digitado à mão. `render.py dados` lê:

- `analysis/baseline_summary.csv` — energia por dado entregue das heurísticas;
- `ns-o-ran-gym/examples/output/training/tierM_SUMMARY.md` — agentes do artigo base (seção 3) e
  grade do CMDP (seção 4), além da data exibida no rodapé;
- `ns-o-ran-gym/examples/output/eval/tabela_i_tierM/*_r555/*/bsState.txt` — células ligadas ao longo
  do episódio;
- `ns-o-ran-gym/examples/output/real_runs/dataset_tierM_final.npz` — tamanho do dataset.

O resultado é gravado em `dados.json` (cópia legível em `dados_usados.txt`). O vídeo reflete o
resumo como estava em 24/11/2026.

## Regenerar

```bash
bash docs/video/montar.sh        # cerca de 1 minuto; refaz narração, cenas e junção
```

Etapas: `narrar.py` (uma voz por frase, linha do tempo, áudio, SRT) → `render.py dados` →
`render.py cena` para as sete cenas em paralelo → `ffmpeg` (junção + áudio).

- **Roteiro:** edite `roteiro.json`. O texto `tts` é o que a voz fala (números por extenso); `leg` é
  a legenda. A narração precisa caber em 120 s; o script avisa se não couber.
- **Conferir um quadro:** `render.py still s3 13.5` grava `quadros/s3_013.5.png`.
- **Sem legendas queimadas:** `LEGENDA=0 bash docs/video/montar.sh`.
- **Dependências:** Python do projeto (numpy, matplotlib) e `ffmpeg`. A voz é a `pt_BR-faber-medium`
  do Piper, instalada fora do projeto, em `/tmp/videnv` (piper-tts) e `/tmp/vid_voice` (modelo). São
  pastas temporárias: se sumirem, só é preciso reinstalar quando o texto da narração mudar — as
  frases já sintetizadas ficam em cache em `voz/`.
- **Conferir a narração:** `/tmp/videnv/bin/python conferir_narracao.py` transcreve o áudio do vídeo
  com Whisper e compara com o roteiro (exige `faster-whisper` no mesmo ambiente). Na versão de
  24/11/2026: 22 das 24 frases com semelhança ≥ 0,85, média 0,95; as outras duas diferem só em
  homófonos ou na terminação do último verbo.
