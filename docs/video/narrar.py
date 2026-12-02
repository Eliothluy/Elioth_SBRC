#!/usr/bin/env python3
"""Narração do vídeo: uma voz sintética pt-BR por frase, linha do tempo, áudio e legendas.

Lê roteiro.json e grava, nesta pasta:
  voz/*.wav          áudio de cada frase (em cache pelo texto)
  timeline.json      início e fim de cada cena e de cada frase
  narracao.wav       trilha completa (120 s, 22050 Hz, mono)
  legendas.srt       legendas no padrão SRT
A linha do tempo nasce das durações reais do áudio: cada cena dura o que a narração
dela precisa, e a sobra dos 120 s é distribuída no final das cenas.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import textwrap
import wave
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
PIPER = "/tmp/videnv/bin/piper"
MODELO = "/tmp/vid_voice/pt_BR-faber-medium.onnx"
VOZ = AQUI / "voz"
LEAD, GAP, TAIL = 0.7, 0.30, 0.6      # pausa antes da 1ª frase, entre frases, após a última
LENGTH_SCALE = 1.15                   # > 1 fala mais devagar
PESOS_SOBRA = [2, 1, 1, 2, 2, 2, 5]   # onde a sobra de tempo fica mais tempo na tela


def ler_wav(caminho: Path):
    with wave.open(str(caminho), "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        sr = w.getframerate()
        bruto = w.readframes(w.getnframes())
    return np.frombuffer(bruto, dtype="<i2").astype(np.float32) / 32768.0, sr


def cortar_silencio(x: np.ndarray, sr: int, limiar=0.008, margem=0.04) -> np.ndarray:
    ativo = np.flatnonzero(np.abs(x) > limiar)
    if ativo.size == 0:
        return x
    a = max(0, ativo[0] - int(margem * sr))
    b = min(len(x), ativo[-1] + int(margem * sr))
    return x[a:b]


def sintetizar(texto: str) -> tuple[np.ndarray, int]:
    VOZ.mkdir(exist_ok=True)
    chave = hashlib.sha1((texto + f"|{LENGTH_SCALE}").encode()).hexdigest()[:16]
    wav = VOZ / f"{chave}.wav"
    if not wav.is_file():
        txt = VOZ / f"{chave}.txt"
        txt.write_text(texto + "\n", encoding="utf-8")
        subprocess.run(
            [PIPER, "-m", MODELO, "-i", str(txt), "-f", str(wav), "--length-scale", str(LENGTH_SCALE)],
            check=True, capture_output=True)
    x, sr = ler_wav(wav)
    return cortar_silencio(x, sr), sr


def srt_tempo(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def main() -> int:
    roteiro = json.loads((AQUI / "roteiro.json").read_text(encoding="utf-8"))
    total = float(roteiro["duracao_total_s"])
    sr = 22050

    cenas, minimos = [], []
    for cena in roteiro["cenas"]:
        frases = []
        for f in cena["frases"]:
            audio, sr_f = sintetizar(f["tts"])
            assert sr_f == sr
            f["audio"] = audio
            f["dur"] = len(audio) / sr
            f["linhas"] = textwrap.wrap(f["leg"], width=86)
            assert len(f["linhas"]) <= 2, f"legenda longa demais: {f['leg']}"
            frases.append(f)
        cenas.append(cena)
        n = len(frases)
        minimos.append(LEAD + sum(f["dur"] for f in frases) + GAP * (n - 1) + TAIL)

    soma = sum(minimos)
    if soma > total:
        for c, m in zip(cenas, minimos):
            print(f"  {c['id']}: mínimo {m:.1f} s")
        print(f"A narração não cabe: precisa de {soma:.1f} s em {total:.0f} s. Encurte o roteiro.")
        return 2
    sobra = total - soma
    pesos = sum(PESOS_SOBRA)
    trilha = np.zeros(int(round(total * sr)), dtype=np.float32)

    t = 0.0
    entradas_srt, saida = [], []
    for c, m, p in zip(cenas, minimos, PESOS_SOBRA):
        dur = m + sobra * p / pesos
        saida.append({"id": c["id"], "kicker": c["kicker"], "start": t, "dur": dur,
                      "peso_sobra": p, "frases": []})
        tf = t + LEAD
        for i, f in enumerate(c["frases"]):
            a, b = int(round(tf * sr)), int(round((tf + f["dur"]) * sr))
            trilha[a:b] += f["audio"][: b - a]
            saida[-1]["frases"].append({"tts": f["tts"], "leg": f["leg"], "linhas": f["linhas"],
                                        "start": tf, "end": tf + f["dur"],
                                        "start_local": tf - t, "end_local": tf - t + f["dur"]})
            entradas_srt.append((tf, tf + f["dur"], f["leg"]))
            tf += f["dur"] + GAP
        t += dur
    assert abs(t - total) < 1e-6

    pico = float(np.abs(trilha).max())
    with wave.open(str(AQUI / "narracao.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(trilha / pico * 0.89, -1, 1) * 32767).astype("<i2").tobytes())
    (AQUI / "timeline.json").write_text(json.dumps(
        {"total": total, "fps_sample": sr, "cenas": saida}, ensure_ascii=False, indent=1), encoding="utf-8")
    (AQUI / "legendas.srt").write_text("".join(
        f"{i}\n{srt_tempo(a)} --> {srt_tempo(b)}\n{leg}\n\n" for i, (a, b, leg) in enumerate(entradas_srt, 1)),
        encoding="utf-8")

    print(f"{'cena':5s} {'início':>7s} {'duração':>8s} {'narração':>9s} {'sobra':>6s}")
    for c, s, m in zip(saida, cenas, minimos):
        fala = sum(f["end"] - f["start"] for f in c["frases"])
        print(f"{c['id']:5s} {c['start']:7.1f} {c['dur']:8.1f} {fala:9.1f} {c['dur'] - m:6.1f}")
    falado = sum(f["end"] - f["start"] for c in saida for f in c["frases"])
    print(f"total {t:.1f} s | falado {falado:.1f} s | pausas {t - falado:.1f} s | {len(entradas_srt)} frases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
