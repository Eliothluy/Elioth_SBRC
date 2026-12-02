#!/usr/bin/env python3
"""Conferência da narração: transcreve o áudio do vídeo final com um reconhecedor de fala
independente (Whisper) e compara, frase por frase, com o texto do roteiro.

É a checagem possível de quem não pode ouvir o áudio: uma frase mal pronunciada
aparece como transcrição diferente do que foi pedido à voz sintética.
Uso: /tmp/videnv/bin/python conferir_narracao.py   (exige faster-whisper instalado)
"""
from __future__ import annotations

import difflib
import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

AQUI = Path(__file__).resolve().parent
VIDEO = AQUI.parent / "video_proposta_2min.mp4"
LIMIAR = 0.85


_UNIDADES = ("zero um dois três quatro cinco seis sete oito nove dez onze doze treze quatorze quinze dezesseis "
             "dezessete dezoito dezenove").split()
_DEZENAS = ("", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa")
_CENTENAS = ("", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos",
             "oitocentos", "novecentos")


def por_extenso(n: int) -> str:
    """0–999 por extenso, na grafia brasileira ('cinquenta e dois', 'cem')."""
    if n < 20:
        return _UNIDADES[n]
    if n < 100:
        d, u = divmod(n, 10)
        return _DEZENAS[d] + (" e " + _UNIDADES[u] if u else "")
    if n == 100:
        return "cem"
    c, resto = divmod(n, 100)
    return _CENTENAS[c] + (" e " + por_extenso(resto) if resto else "")


def normalizar(s):
    """Minúsculas, sem pontuação, e com algarismos do reconhecedor escritos por extenso
    (ele escreve '7' e '63%' quando a voz diz 'sete' e 'sessenta e três')."""
    s = s.lower().replace("%", " ").replace("−", " ")
    s = re.sub(r"\d+", lambda m: " " + por_extenso(int(m.group())) + " ", s)
    return re.sub(r"[^a-zà-ü ]+", " ", s).split()


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(VIDEO), "-vn", "-ac", "1", "-ar", "16000",
                        "-f", "wav", str(wav)], check=True)
        with wave.open(str(wav)) as w:
            sr = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    modelo = WhisperModel("small", device="cpu", compute_type="int8")
    linha = json.loads((AQUI / "timeline.json").read_text(encoding="utf-8"))

    notas = []
    for c in linha["cenas"]:
        for i, f in enumerate(c["frases"]):
            a, b = int((f["start"] - 0.05) * sr), int((f["end"] + 0.08) * sr)
            segmentos, _ = modelo.transcribe(x[a:b], language="pt", beam_size=5, vad_filter=False)
            ouvido = " ".join(s.text for s in segmentos).strip()
            nota = difflib.SequenceMatcher(None, normalizar(f["tts"]), normalizar(ouvido)).ratio()
            notas.append(nota)
            marca = "" if nota >= LIMIAR else "   <-- conferir"
            print(f"{c['id']}.{i}  {nota:.2f}  {ouvido}{marca}")
    print(f"\nfrases com semelhança ≥ {LIMIAR}: {sum(n >= LIMIAR for n in notas)}/{len(notas)} | "
          f"mínima {min(notas):.2f} | média {np.mean(notas):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
