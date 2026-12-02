#!/usr/bin/env python3
"""Renderiza as cenas do vídeo (1920x1080, 30 fps) a partir dos resultados do projeto.

Uso (a partir de qualquer diretório):
  render.py dados                  grava dados.json com os números lidos dos arquivos do projeto
  render.py still <cena> <t> ...   grava quadros/<cena>_<t>.png para conferência
  render.py cena <cena>            grava cenas/<cena>.mp4

Nenhum número é digitado à mão: barras, pontos e faixas vêm de dados.json.
A variável de ambiente LEGENDA=0 desliga as legendas queimadas no vídeo.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as anim  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]                      # /mnt/legitbet/elioth_sbrc
GYM = RAIZ / "ns-o-ran-gym"
W, H, FPS = 1920, 1080, 30
BG, PAINEL = "#0b1521", "#101f2e"
INK, MUTE, FRACO = "#f3f7fb", "#94a9bf", "#2f4256"
CIANO, AZUL, LARANJA, VERM, VERDE, ROXA = "#4fc3f7", "#7aa2f7", "#ffb74d", "#ef5350", "#66bb6a", "#c792ea"
Y_LEGENDA = 118
COM_LEGENDA = os.environ.get("LEGENDA", "1") != "0"
AGENTES = [("ppo_1", "PPO-1", MUTE), ("ppo_2", "PPO-2", VERM), ("ppo_3", "PPO-3", "#ff8a65"),
           ("ppo_4", "PPO-4", LARANJA), ("ppo_5", "PPO-5", ROXA), ("dqn", "DQN", "#26c6da")]


# ----------------------------------------------------------------- utilidades
def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def aparece(t, t0, dur=0.45):
    return ease((t - t0) / dur)


def quando(cena, i, trecho):
    """Instante local em que um trecho da frase i começa a ser falado (por posição no texto)."""
    f = cena["frases"][i]
    return f["start_local"] + f["tts"].index(trecho) / len(f["tts"]) * (f["end_local"] - f["start_local"])


def mistura(c0, c1, a):
    a = min(max(a, 0.0), 1.0)
    return tuple(x * (1 - a) + y * a for x, y in zip(to_rgb(c0), to_rgb(c1)))


def fmt(v, casas=0, sinal=False):
    s = f"{v:+.{casas}f}" if sinal else f"{v:.{casas}f}"
    return s.replace(".", ",").replace("-", "−")


def milhar(n):
    return f"{int(n):,}".replace(",", ".")


for _nome in ("Regular", "Medium", "SemiBold", "Bold"):
    _p = Path("/usr/share/fonts/truetype/ibm-plex") / f"IBMPlexSans-{_nome}.ttf"
    if _p.is_file():
        fm.fontManager.addfont(str(_p))
plt.rcParams["font.family"] = ["IBM Plex Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_LARGURAS: dict = {}


def largura(fig, s, size, peso):
    k = (s, size, peso)
    if k not in _LARGURAS:
        t = fig.text(0, 0, s, fontsize=size, fontweight=peso)
        fig.canvas.draw()
        _LARGURAS[k] = t.get_window_extent(fig.canvas.get_renderer()).width
        t.remove()
    return _LARGURAS[k]


def T(ax, x, y, s, size=30, cor=INK, peso="regular", alpha=1.0, ha="left", va="center", z=6, **kw):
    if alpha <= 0.004 or not s:
        return None
    return ax.text(x, y, s, fontsize=size, color=cor, fontweight=peso, alpha=alpha, ha=ha, va=va,
                   zorder=z, **kw)


def linha_rich(fig, ax, x, y, pecas, size, alpha=1.0, ha="left"):
    """Uma linha com trechos de cores/pesos diferentes, posicionados pela largura medida."""
    larg = [largura(fig, p[0], size, p[2] if len(p) > 2 else "regular") for p in pecas]
    intervalo = size * 0.42
    total = sum(larg) + intervalo * (len(pecas) - 1)
    x0 = {"left": x, "center": x - total / 2, "right": x - total}[ha]
    for p, w in zip(pecas, larg):
        T(ax, x0, y, p[0], size, p[1], p[2] if len(p) > 2 else "regular", alpha=alpha)
        x0 += w + intervalo
    return total


def caixa(ax, x0, y0, x1, y1, alpha=1.0, fc=PAINEL, ec=FRACO, lw=2, raio=14, z=3):
    if alpha <= 0.004:
        return
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                                boxstyle=f"round,pad=0,rounding_size={raio}", fc=fc, ec=ec, lw=lw,
                                alpha=alpha, zorder=z))


def rede(ax, cx, cy, r, acesas, alpha=1.0, no=26):
    """Cenário do artigo: 1 gNB central (co-localizado com o eNB LTE) + 6 gNBs no anel."""
    if alpha <= 0.004:
        return
    ang = np.linspace(0, 2 * np.pi, 6, endpoint=False) + np.pi / 6
    pts = [(cx, cy)] + [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in ang]
    for x, y in pts[1:]:
        ax.plot([cx, x], [cy, y], color=FRACO, lw=3, alpha=alpha, zorder=2)
    apagada, borda_apagada = "#1f2c3a", "#3a4d60"
    for i, ((x, y), a) in enumerate(zip(pts, acesas)):
        a = min(max(float(a), 0.0), 1.0)
        cor = CIANO if i == 0 else AZUL
        ax.add_patch(Circle((x, y), no * (0.78 + 0.22 * a), fc=mistura(apagada, cor, 0.30 * a),
                            ec=mistura(borda_apagada, cor, a), lw=3.5, alpha=alpha, zorder=4))


def eixo_sinal(v, _pos=None):
    return "0" if abs(v) < 0.5 else f"{v:+.0f}".replace("-", "−")


def eixos_pareto(fig):
    # a base fica em 0.30 para que o rótulo do eixo x não seja coberto pelas legendas de 2 linhas
    axp = fig.add_axes([0.065, 0.30, 0.88, 0.52], facecolor=PAINEL)
    axp.set_xlim(-8, 50)
    axp.set_ylim(-108, 32)
    for lado in ("top", "right"):
        axp.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        axp.spines[lado].set_color(FRACO)
    axp.tick_params(colors=MUTE, labelsize=20, length=5, width=1.2)
    axp.xaxis.set_major_formatter(FuncFormatter(eixo_sinal))
    axp.yaxis.set_major_formatter(FuncFormatter(eixo_sinal))
    axp.set_xlabel("economia de energia (%)", fontsize=24, color=MUTE, labelpad=10)
    axp.set_ylabel("variação da vazão (%)", fontsize=24, color=MUTE, labelpad=10)
    axp.grid(color=FRACO, lw=0.8, alpha=0.45)
    axp.axhline(0, color=MUTE, lw=1.2, alpha=0.7)
    return axp


def zonas_pareto(axp, com_alvo=True):
    """Piso de SLA, zonas de colapso/viável e caixa do alvo (critério pré-registrado do projeto:
    economia ≥ 10% com perda de vazão ≤ 10%)."""
    axp.axhspan(-108, -10, color=VERM, alpha=0.085, lw=0)
    axp.axhspan(-10, 32, color=VERDE, alpha=0.07, lw=0)
    axp.axhline(-10, color=INK, lw=2.2, ls=(0, (7, 5)), alpha=0.9)
    if com_alvo:
        axp.add_patch(Rectangle((10, -10), 10, 10, fill=False, ec=VERDE, lw=2.6, ls=(0, (4, 3)), zorder=6))
    axp.text(48.6, -7.4, "piso de SLA: −10% de vazão", ha="right", va="bottom", fontsize=21, color=INK)
    axp.text(15, 1.2, "alvo", ha="center", va="bottom", fontsize=21, color=VERDE, fontweight="semibold")
    axp.text(-6.4, -104.8, "zona de colapso de tráfego", ha="left", va="bottom", fontsize=22, color=VERM)
    axp.text(48.6, 29.5, "serviço preservado", ha="right", va="top", fontsize=22, color=VERDE)


def por_alpha(artistas, a):
    for art in artistas:
        try:
            art.set_alpha(a)
        except (AttributeError, ValueError):
            pass


def barra_erro(axp, x, y, ex, ey, cor, tamanho=17):
    cont = axp.errorbar([x], [y], xerr=[ex], yerr=[ey], fmt="o", color=cor, ms=tamanho, mec=BG,
                        mew=2.2, capsize=8, elinewidth=3, capthick=3, zorder=8)
    partes = [cont.lines[0], *cont.lines[1], *cont.lines[2]]
    por_alpha(partes, 0.0)
    return partes


def pontos(axp, xs, ys, cor, marcador="o", tamanho=11, z=7):
    art, = axp.plot(xs, ys, marcador, color=cor, ms=tamanho, ls="none", mec=BG, mew=1.4, zorder=z)
    art.set_alpha(0.0)
    return art


def fade_eixos(axp):
    """Guarda as alphas originais de tudo que um eixo desenha, para esmaecê-lo sem perder
    as transparências relativas (zonas claras, grade fina)."""
    itens = [axp, *axp.texts, *axp.lines, *axp.patches, *axp.collections, *axp.get_xgridlines(),
             *axp.get_ygridlines(), axp.xaxis.label, axp.yaxis.label, *axp.get_xticklabels(),
             *axp.get_yticklabels(), *axp.spines.values()]
    pares = []
    for art in itens:
        try:
            pares.append((art, art.get_alpha()))
        except (AttributeError, ValueError):
            continue
    return pares


def aplicar_fade(pares, f):
    for art, base in pares:
        por_alpha([art], f * (1.0 if base is None else base))


# ----------------------------------------------------------------- dados
def ler_tabela(md, inicio, fim):
    corpo = md.split(inicio, 1)[1].split(fim, 1)[0]
    linhas = [[c.strip() for c in l.strip().strip("|").split("|")]
              for l in corpo.splitlines() if l.startswith("|") and not l.startswith("|---")]
    return linhas[1:]


def ci(s):
    """'-94.8 ± 13.0' -> (-94.8, 13.0); linha com uma única avaliação não tem '±'."""
    if "±" not in s:
        return float(s), 0.0
    media, incerteza = s.split("±")
    return float(media), float(incerteza)


def coletar_dados():
    with open(RAIZ / "analysis/baseline_summary.csv", encoding="utf-8") as fh:
        resumo = {r["policy"]: r for r in csv.DictReader(fh)}
    with open(RAIZ / "analysis/baseline_by_tuple.csv", encoding="utf-8") as fh:
        heur = [{"pol": r["policy"], "economia": -float(r["energy_delta_pct"]),
                 "vazao": float(r["throughput_delta_pct"])} for r in csv.DictReader(fh)]

    md = (GYM / "examples/output/training/tierM_SUMMARY.md").read_text(encoding="utf-8")
    data_resultados = time.strftime("%d/%m/%Y", time.localtime(
        (GYM / "examples/output/training/tierM_SUMMARY.md").stat().st_mtime))
    base = {}
    for l in ler_tabela(md, "## 3.", "## 4."):
        if not l[0].startswith(("PPO-", "DQN")):
            continue                      # a linha do Always-On é a referência, não um agente
        base[l[0].split(" ")[0]] = {"vazao": float(l[1].replace(",", "")), "dvazao": float(l[2]),
                                    "economia": float(l[3]), "celulas": float(l[7])}
    grade = []
    for l in ler_tabela(md, "## 4.", "Gerado por"):
        dv, iv = ci(l[4])
        de, ie = ci(l[5])
        grade.append({"piso": int(l[0]), "lam": float(l[1]), "seed": int(l[2]), "n": int(l[3]),
                      "dvazao": dv, "ivazao": iv, "economia": de, "ieconomia": ie})

    trajetorias = {}
    for pasta, rotulo, _ in AGENTES:
        arqs = [p for p in glob.glob(str(GYM / f"examples/output/eval/tabela_i_tierM/{pasta}_r555/*/bsState.txt"))
                if sum(1 for _ in open(p)) >= 700]
        contagem: dict = {}
        for linha in open(arqs[0]):
            p = linha.split()
            if len(p) == 4 and p[0] != "Timestamp":
                contagem[float(p[0])] = contagem.get(float(p[0]), 0) + int(p[3])
        ts = sorted(contagem)
        trajetorias[rotulo] = [[t, contagem[t]] for t in ts]

    dados = np.load(GYM / "examples/output/real_runs/dataset_tierM_final.npz", allow_pickle=True)
    intensidade = [{"nome": n, "valor": float(resumo[p]["intensity_ratio_vs_always_on"])}
                   for n, p in (("Tudo ligado", "always_on"), ("Estática", "static"),
                                ("Dinâmica", "dynamic"), ("Aleatória", "random"))]
    out = {
        "intensidade": intensidade, "heuristicas": heur, "base": base, "grade": grade,
        "trajetorias": trajetorias, "transicoes": int(dados["observations"].shape[0]),
        "episodios_dataset": int(len(set(dados["episode_ids"].tolist()))),
        "data_resultados": data_resultados,
    }
    (AQUI / "dados.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


# ----------------------------------------------------------------- moldura
def moldura(ax, cena, t, tglob, total):
    a = aparece(t, 0.5, 0.6)
    T(ax, 70, 1028, cena["kicker"], 21, MUTE, "semibold", alpha=a)
    ax.add_patch(Rectangle((70, 1012), 46, 5, fc=CIANO, ec="none", alpha=a, zorder=5))
    ax.add_patch(Rectangle((0, 0), W * tglob / total, 6, fc=CIANO, ec="none", zorder=12))
    if COM_LEGENDA:
        ativa = None
        for f in cena["frases"]:
            if f["start_local"] <= t:
                ativa = f
        if ativa is not None:
            a = aparece(t, ativa["start_local"], 0.25)
            T(ax, W / 2, Y_LEGENDA, "\n".join(ativa["linhas"]), 27, INK, "medium", alpha=a, ha="center",
              linespacing=1.45, z=15, bbox=dict(boxstyle="round,pad=0.8", fc="#000000", ec="none",
                                                 alpha=0.55 * a))
    # transição: começa e termina esmaecendo para a cor de fundo
    entrando = 1 - ease(t / 0.4)
    saindo = ease((t - (cena["dur"] - 0.4)) / 0.4)
    for a in (entrando, saindo):
        if 0 < a < 1:
            ax.add_patch(Rectangle((0, 0), W, H, fc=BG, ec="none", alpha=a, zorder=30))


# ----------------------------------------------------------------- cena 1
def c1(fig, ax, c, t, d):
    f = c["frases"]
    s = [x["start_local"] for x in f]
    a = aparece(t, 0.5, 0.9)
    T(ax, W / 2, 815 - 26 * (1 - a), "Economia de energia em O-RAN", 64, INK, "bold", alpha=a, ha="center")
    a = aparece(t, 1.0, 0.9)
    T(ax, W / 2, 712 - 26 * (1 - a), "sem quebrar o serviço", 64, CIANO, "bold", alpha=a, ha="center")
    T(ax, W / 2, 606, "Um agente de reforço que poupa energia sem deixar de entregar tráfego", 30, MUTE,
      alpha=aparece(t, 1.9, 0.8), ha="center")

    # analogia: células apagam, e energia e vazão caem juntas
    apagas = [s[0] + 1.1, s[0] + 1.8, s[1] + 0.3, s[1] + 1.0]
    estados = [1 - ease((t - o) / 0.4) for o in apagas]
    rede(ax, 250, 400, 100, [1, *estados, 1, 1], alpha=aparece(t, 0.3, 0.8), no=20)
    fracao = (3 + sum(estados)) / 7
    x0, comp = 590, 230
    for nome, y, cor in (("energia", 455, CIANO), ("vazão", 365, LARANJA)):
        a = aparece(t, 0.6, 0.8)
        T(ax, x0 - 22, y, nome, 30, cor, "medium", alpha=a, ha="right")
        ax.add_patch(Rectangle((x0, y - 17), comp, 34, fc=FRACO, ec="none", alpha=0.55 * a, zorder=3))
        ax.add_patch(Rectangle((x0, y - 17), comp * fracao, 34, fc=cor, ec="none", alpha=0.9 * a, zorder=4))
    T(ax, x0 + comp + 34, 410, "caem\njuntas", 29, INK, "semibold", alpha=aparece(t, s[1] + 1.6, 0.5),
      linespacing=1.25)

    n_colapso = sum(v["celulas"] < 2 for v in d["base"].values())
    cartoes = [("Bordin et al. · CCNC 2025", f"{n_colapso} de {len(d['base'])} agentes desligam a rede", VERM,
                s[2] + 1.6),
               ("BEAM · NOMS 2026", "aprende a nunca desligar célula", LARANJA, s[2] + 3.1)]
    for i, (titulo, texto, cor, t0) in enumerate(cartoes):
        a = aparece(t, t0, 0.55)
        y1 = 500 - 150 * i
        caixa(ax, 1010, y1 - 118, 1850, y1, alpha=a)
        ax.add_patch(Rectangle((1010, y1 - 118), 8, 118, fc=cor, ec="none", alpha=a, zorder=4))
        T(ax, 1050, y1 - 38, titulo, 27, cor, "semibold", alpha=a)
        T(ax, 1050, y1 - 84, texto, 28, INK, alpha=a)
    T(ax, 1010, 205, "segundo a reprodução feita neste trabalho", 21, MUTE, alpha=aparece(t, s[2] + 3.6, 0.5))


# ----------------------------------------------------------------- cena 2
def c2(fig, ax, c, t, d):
    f = c["frases"]
    s = [x["start_local"] for x in f]
    cx, cy, r = 470, 665, 155
    a = aparece(t, 0.4, 0.8)
    rede(ax, cx, cy, r, [1] * 7, alpha=a, no=25)
    rng = np.random.default_rng(7)
    ang = np.linspace(0, 2 * np.pi, 6, endpoint=False) + np.pi / 6
    centros = [(cx, cy)] + [(cx + r * np.cos(x), cy + r * np.sin(x)) for x in ang]
    visiveis = int(63 * ease((t - s[0] - 0.9) / 2.2))
    k = 0
    for (ux, uy) in centros:
        for _ in range(9):
            rr, th = 68 * np.sqrt(rng.random()), 2 * np.pi * rng.random()
            k += 1
            if k <= visiveis:
                ax.add_patch(Circle((ux + rr * np.cos(th), uy + rr * np.sin(th)), 6.5, fc=INK, ec="none",
                                    alpha=0.85 * a, zorder=5))
    T(ax, 70, 440, "7 células", 30, AZUL, "semibold", alpha=a)
    T(ax, 70, 388, f"{visiveis} usuários", 30, INK, "semibold", alpha=a)

    # relógio: uma decisão a cada 0,1 s
    a = aparece(t, s[1] + 1.0, 0.6)
    if a > 0.004:
        xl, passo, yl = 70, 78, 318
        ax.plot([xl, xl + 10 * passo], [yl, yl], color=FRACO, lw=4, alpha=a, zorder=3)
        for i in range(11):
            ax.plot([xl + i * passo] * 2, [yl - 10, yl + 10], color=MUTE, lw=2, alpha=0.8 * a, zorder=4)
        ax.add_patch(Circle((xl + 10 * passo * (t * 2 % 1.0), yl), 12, fc=CIANO, ec="none", alpha=a, zorder=5))
        T(ax, xl, yl - 56, "uma decisão a cada 0,1 s", 29, CIANO, "semibold", alpha=a)

    # a nota que o agente maximiza (Eq. 2 do artigo base, em palavras)
    ab = aparece(t, s[2] + 2.3, 0.6)
    caixa(ax, 940, 250, 1850, 960, alpha=ab)
    T(ax, 985, 905, "A nota que o agente maximiza", 34, INK, "semibold", alpha=ab)
    size = 33
    recuo = largura(fig, "nota", size, "semibold") + 2 * size * 0.42 + largura(fig, "=", size, "regular")
    linhas = [
        (985, [("nota", INK, "semibold"), ("=", MUTE), ("w₁ · vazão", LARANJA, "semibold"), ("−", MUTE),
               ("w₂ · energia", MUTE)]),
        (985 + recuo, [("−", MUTE), ("w₃ · falhas", LARANJA, "semibold"), ("−", MUTE), ("w₄ · ativação", MUTE)]),
        (985 + recuo, [("−", MUTE), ("w₂ · células ligadas", CIANO, "semibold")]),
    ]
    for i, (x, linha) in enumerate(linhas):
        linha_rich(fig, ax, x, 812 - 76 * i, linha, size, alpha=aparece(t, s[2] + 2.9 + 0.45 * i, 0.5) if ab > 0.004 else 0)
    for dy, cor, texto, t0 in ((0, LARANJA, "qualidade de serviço: só um desconto", 4.6),
                               (-58, CIANO, "células ligadas: o termo que domina a nota", 5.2)):
        a = aparece(t, s[2] + t0, 0.5)
        ax.add_patch(Rectangle((985, 522 + dy), 22, 22, fc=cor, ec="none", alpha=a))
        T(ax, 1025, 533 + dy, texto, 27, cor, alpha=a)

    a = aparece(t, s[3], 0.45)
    if a > 0.004:
        linha_rich(fig, ax, 985, 345, [("qualidade de serviço", LARANJA, "semibold"), ("≠", VERM, "bold"),
                                       ("regra", INK, "semibold")], 38, alpha=a)
        p = largura(fig, "qualidade de serviço", 38, "semibold") + largura(fig, "≠", 38, "bold") + 2 * 38 * 0.42
        xr, wr = 985 + p, largura(fig, "regra", 38, "semibold")
        ax.add_patch(Rectangle((xr - 12, 321), wr + 24, 48, fill=False, ec=VERM, lw=3, alpha=a, zorder=7))
        ax.plot([xr - 14, xr + wr + 14], [367, 323], color=VERM, lw=5, alpha=a, zorder=8)
        ax.plot([xr - 14, xr + wr + 14], [323, 367], color=VERM, lw=5, alpha=a, zorder=8)


# ----------------------------------------------------------------- cena 3
def c3(fig, ax, c, t, d):
    f = c["frases"]
    s = [x["start_local"] for x in f]
    a = aparece(t, 0.4, 0.8)
    T(ax, 70, 948, "Energia gasta por dado entregue", 46, INK, "bold", alpha=a)
    T(ax, 70, 897, "heurísticas de referência do artigo · relativo a deixar tudo ligado (= 1,00×)", 26, MUTE, alpha=a)

    base, escala, x0, comp, passo = 350, 250, 250, 190, 430
    for v in (1.5, 2.0):
        ax.plot([210, 1860], [base + escala * v] * 2, color=FRACO, lw=1.2, alpha=0.8 * a, zorder=1)
    for v in (1.0, 1.5, 2.0):
        T(ax, 190, base + escala * v, f"{fmt(v, 1)}×", 26, MUTE if v != 1.0 else INK, alpha=a, ha="right")
    ax.plot([210, 1860], [base, base], color=MUTE, lw=2.2, alpha=0.9 * a, zorder=2)
    ax.plot([210, 1860], [base + escala] * 2, color=INK, lw=2.4, ls=(0, (7, 5)), alpha=0.85 * a, zorder=2)

    destaque = aparece(t, s[2], 0.5)
    for i, barra in enumerate(d["intensidade"]):
        x = x0 + i * passo
        cresc = ease((t - s[1] - 0.3 - 0.2 * i) / 1.0)
        cor = {"Tudo ligado": MUTE, "Estática": LARANJA, "Dinâmica": LARANJA, "Aleatória": VERM}[barra["nome"]]
        h = escala * barra["valor"] * cresc
        ax.add_patch(Rectangle((x, base), comp, h, fc=cor, ec="none", alpha=(0.62 if i == 0 else 0.92) * a, zorder=4))
        if i == 3 and destaque > 0.004:
            ax.add_patch(Rectangle((x - 10, base - 10), comp + 20, h + 20, fill=False, ec=VERM, lw=3,
                                   alpha=0.9 * destaque, zorder=5))
        T(ax, x + comp / 2, base + h + 42, f"{fmt(barra['valor'], 2)}×", 44, cor if i else INK, "bold",
          alpha=a * cresc, ha="center")
        T(ax, x + comp / 2, base - 46, barra["nome"], 30, INK, "semibold", alpha=a, ha="center")
    T(ax, x0 + 3 * passo + comp / 2, base - 104, "pior caso", 25, VERM, "semibold", alpha=destaque, ha="center")


# ----------------------------------------------------------------- cena 4
def c4(fig, ax, c, t, d):
    f = c["frases"]
    s = [x["start_local"] for x in f]
    if getattr(c4, "fig", None) is not fig:
        c4.fig = fig
        axe = fig.add_axes([0.065, 0.30, 0.50, 0.52], facecolor=PAINEL)
        axe.set_xlim(0, 10)
        axe.set_ylim(-0.3, 7.6)
        for lado in ("top", "right"):
            axe.spines[lado].set_visible(False)
        for lado in ("left", "bottom"):
            axe.spines[lado].set_color(FRACO)
        axe.tick_params(colors=MUTE, labelsize=20, length=5, width=1.2)
        axe.set_yticks(range(8))
        axe.set_xlabel("tempo de simulação (s)", fontsize=24, color=MUTE, labelpad=10)
        axe.set_ylabel("células ligadas", fontsize=24, color=MUTE, labelpad=10)
        axe.grid(color=FRACO, lw=0.8, alpha=0.4)
        c4.linhas = {}
        for _, rotulo, cor in AGENTES:
            tr = np.array(d["trajetorias"][rotulo])
            ln, = axe.plot(tr[:, 0], tr[:, 1], color=cor, lw=5 if rotulo == "PPO-1" else 3.6,
                           solid_capstyle="round", zorder=5 if rotulo == "PPO-1" else 6)
            ln.set_alpha(0.0)
            c4.linhas[rotulo] = (ln, tr)
    a = aparece(t, 0.4, 0.8)
    T(ax, 70, 952, "Artigo base: 6 agentes avaliados ao vivo", 44, INK, "bold", alpha=a)
    T(ax, 70, 904, f"treino com {milhar(d['transicoes'])} transições do simulador · "
                   "avaliação ao vivo: 1 execução por agente (seed 555)", 25, MUTE, alpha=a)

    t_revelar = s[1] - 1.6
    for rotulo, (ln, tr) in c4.linhas.items():
        frac = ease((t - t_revelar - (0.0 if rotulo == "PPO-1" else 0.35)) / 5.0)
        if frac <= 0:
            ln.set_alpha(0.0)
            continue
        ln.set_alpha(1.0)
        corte = max(2, int(frac * len(tr)))
        ln.set_data(tr[:corte, 0], tr[:corte, 1])
    for i, (_, rotulo, cor) in enumerate(AGENTES):
        a = aparece(t, t_revelar + 0.6 + 0.2 * i, 0.4)
        x, y = 620 + 145 * (i % 3), 745 - 50 * (i // 3)
        ax.plot([x, x + 40], [y, y], color=cor, lw=6, alpha=a, zorder=7, solid_capstyle="round")
        T(ax, x + 54, y, rotulo, 24, INK, alpha=a)

    cinco = [v for k, v in d["base"].items() if v["celulas"] < 2]
    cartoes = [(f"{len(cinco)} de {len(d['base'])}", "desligaram praticamente toda a rede", VERM, 56,
                quando(c, 1, "cinco dos seis")),
               (f"{fmt(max(v['dvazao'] for v in cinco), 0, True)} a {fmt(min(v['dvazao'] for v in cinco), 0, True)}",
                "vazão entregue", LARANJA, 50, quando(c, 1, "a vazão caiu")),
               (f"{fmt(min(v['economia'] for v in cinco), 0, True)} a {fmt(max(v['economia'] for v in cinco), 0, True)}",
                "“economia” de energia", CIANO, 50, quando(c, 1, "com economia"))]
    for i, (grande, texto, cor, tam, t0) in enumerate(cartoes):
        a = aparece(t, t0, 0.5)
        y = 775 - 180 * i
        caixa(ax, 1160, y - 75, 1850, y + 75, alpha=a)
        ax.add_patch(Rectangle((1160, y - 75), 8, 150, fc=cor, ec="none", alpha=a, zorder=4))
        T(ax, 1196, y + 24, grande + ("%" if i else ""), tam, cor, "bold", alpha=a)
        T(ax, 1196, y - 42, texto, 26, INK, alpha=a)
    a = aparece(t, s[2], 0.45)
    caixa(ax, 1160, 236, 1850, 322, alpha=a)
    T(ax, 1196, 279, "PPO-1: nunca desligou uma célula", 25, INK, "semibold", alpha=a)


# ----------------------------------------------------------------- cena 5
def c5(fig, ax, c, t, d):
    f = c["frases"]
    s = [x["start_local"] for x in f]
    if getattr(c5, "fig", None) is not fig:
        c5.fig = fig
        c5.axe = eixos_pareto(fig)
        c5.axe.set_position([0.575, 0.30, 0.37, 0.52])
        zonas_pareto(c5.axe)
        c5.pares = fade_eixos(c5.axe)
    a = aparece(t, 0.4, 0.8)
    T(ax, 70, 952, "Proposta: serviço como restrição", 44, INK, "bold", alpha=a)

    ab = aparece(t, s[1] - 0.3, 0.6)
    caixa(ax, 70, 580, 940, 885, alpha=ab)
    T(ax, 108, 838, "A multa entra no objetivo do treinamento", 27, MUTE, "semibold", alpha=ab)
    linha_rich(fig, ax, 108, 750, [("nota nova", INK, "semibold"), ("=", MUTE), ("nota", INK), ("−", MUTE),
                                   ("multa", VERM, "semibold")], 36, alpha=ab)
    linha_rich(fig, ax, 108, 660, [("multa", VERM, "semibold"), ("=", MUTE), ("λ", VERM, "bold"), ("·", MUTE),
                                   ("max(0, piso − vazão)", VERM, "semibold")], 36, alpha=ab)
    T(ax, 108, 608, "λ: tamanho da multa    ·    piso: vazão mínima exigida", 25, MUTE,
      alpha=aparece(t, s[1] + 4.2, 0.5))

    # porta: o prêmio só é pago se o piso for cumprido
    ag = aparece(t, s[1] + 2.0, 0.6)
    caixa(ax, 70, 330, 940, 560, alpha=ag)
    caixa(ax, 96, 432, 372, 508, alpha=ag, fc="#00000000", ec=CIANO, raio=10)
    T(ax, 234, 470, "prêmio de energia", 24, CIANO, "semibold", alpha=ag, ha="center")
    ax.add_patch(FancyArrowPatch((376, 470), (424, 470), arrowstyle="-|>", mutation_scale=24, lw=3,
                                 color=MUTE, alpha=ag, zorder=6))
    ax.add_patch(Polygon([[552, 392], [676, 470], [552, 548], [428, 470]], closed=True, fc=PAINEL, ec=INK,
                          lw=2.6, alpha=ag, zorder=4))
    T(ax, 552, 470, "vazão ≥ piso?", 22, INK, "semibold", alpha=ag, ha="center")
    for (y1, texto, cor, sim) in ((532, "pago", VERDE, "sim"), (408, "cancelado", VERM, "não")):
        ax.add_patch(FancyArrowPatch((678, 470), (766, y1), arrowstyle="-|>", mutation_scale=22, lw=3,
                                     color=cor, alpha=ag, zorder=6))
        T(ax, 722, (470 + y1) / 2 + (10 if y1 > 470 else -10), sim, 21, cor, alpha=ag, ha="center")
        T(ax, 780, y1, texto, 26, cor, "semibold", alpha=ag)
    T(ax, 96, 362, "o prêmio só é pago quando o piso de serviço é cumprido", 24, MUTE, alpha=ag)

    af = aparece(t, s[2], 0.7)
    aplicar_fade(c5.pares, af)
    T(ax, 1443, 952, "Fronteira economia × serviço", 30, INK, "semibold", alpha=af, ha="center")
    T(ax, 70, 262, "treinamento feito antes dos testes, com dados do simulador", 25, MUTE,
      alpha=aparece(t, s[3], 0.5))


# ----------------------------------------------------------------- cena 6
def c6(fig, ax, c, t, d):
    f = c["frases"]
    if getattr(c6, "fig", None) is not fig:
        c6.fig = fig
        axe = eixos_pareto(fig)
        c6.axe = axe
        zonas_pareto(axe, com_alvo=False)
        heur = d["heuristicas"]
        c6.h = pontos(axe, [h["economia"] for h in heur], [h["vazao"] for h in heur], MUTE, tamanho=12)
        c6.rh = [axe.text(h["economia"] + 1.5, h["vazao"], "aleatória", fontsize=21, color=MUTE, va="center", zorder=7)
                 for h in heur if h["pol"] == "random"]
        c6.rh.append(axe.text(0.6, -43.0, "heurísticas de referência:\nestática e dinâmica (3 tuplas cada)", fontsize=21,
                              color=MUTE, va="top", zorder=7))
        base = [v for k, v in d["base"].items() if k != "PPO-1"]
        c6.b = pontos(axe, [v["economia"] for v in base], [v["dvazao"] for v in base], LARANJA, "X", 17)
        c6.lb = axe.text(33.6, -90.0, f"artigo base ({len(base)} agentes)", fontsize=21, color=LARANJA,
                         ha="right", va="center", fontweight="semibold", zorder=9)
        nulo = next(g for g in d["grade"] if g["piso"] == 69017 and g["lam"] == 0 and g["seed"] == 0)
        c6.nulo = nulo
        c6.e0 = barra_erro(axe, nulo["economia"], nulo["dvazao"], nulo["ieconomia"], nulo["ivazao"], VERM, 18)
        c6.l0 = axe.text(nulo["economia"], -77.0, "CMDP, λ = 0: sem multa, colapsa", fontsize=23, color=VERM,
                         ha="center", va="bottom", fontweight="semibold", zorder=9)
        pos = [g for g in d["grade"] if g["piso"] == 69017 and g["lam"] >= 0.5]
        s0 = [g for g in pos if g["seed"] == 0]
        c6.pos = pos
        media = lambda k: float(np.mean([g[k] for g in s0]))
        c6.ref = pontos(axe, [0], [0], INK, "D", 13, z=8)
        c6.lref = axe.text(-1.0, -6.2, "tudo ligado", fontsize=20, color=INK, ha="right", va="center", zorder=9)
        c6.ep = barra_erro(axe, media("economia"), media("dvazao"), media("ieconomia"), media("ivazao"), CIANO, 19)
        c6.lp = axe.text(media("economia") + 1.6, 11.0,
                         f"CMDP, λ ≥ {fmt(min(g['lam'] for g in pos), 1)}: nunca desliga célula",
                         fontsize=23, color=CIANO, va="bottom", fontweight="semibold", zorder=9)
        c6.alvo = Rectangle((10, -10), 10, 10, fill=False, ec=VERDE, lw=2.6, ls=(0, (4, 3)), zorder=9)
        axe.add_patch(c6.alvo)
        xf = min(31.0, nulo["economia"] - nulo["ieconomia"] - 2.2)
        c6.seta = FancyArrowPatch((1.4, -74), (xf, -74), arrowstyle="<|-|>", mutation_scale=22, lw=2.6,
                                  color=INK, zorder=9)
        axe.add_patch(c6.seta)
        c6.lseta = axe.text((1.4 + xf) / 2, -77.6, "ainda não testado: multas entre 0 e "
                                                    f"{fmt(min(g['lam'] for g in pos), 1)}", fontsize=22,
                            color=INK, ha="center", va="top", zorder=9)
        for art in (c6.lb, c6.l0, c6.lp, c6.seta, c6.lseta, c6.alvo, c6.lref):
            art.set_alpha(0.0)
        for r in c6.rh:
            r.set_alpha(0.0)
    axe = c6.axe
    a = aparece(t, 0.4, 0.8)
    T(ax, 70, 958, "Primeiros resultados ao vivo: economia × serviço", 44, INK, "bold", alpha=a)
    T(ax, 70, 914, f"agentes da proposta no piso principal · {milhar(d['transicoes'])} transições de treino · "
                   "barras de erro: IC95 de 5 execuções", 24, MUTE, alpha=a)

    por_alpha([c6.h, *c6.rh], aparece(t, f[0]["start_local"] + 0.2, 0.6))
    t_b = quando(c, 0, "como os do artigo base")
    c6.b.set_alpha(aparece(t, t_b, 0.5))
    c6.lb.set_alpha(aparece(t, t_b + 0.5, 0.5))
    t_0 = quando(c, 0, "agente colapsa")
    por_alpha(c6.e0, aparece(t, t_0, 0.6))
    c6.l0.set_alpha(aparece(t, t_0 + 0.5, 0.5))
    t_p = quando(c, 1, "Quando há multa")
    c6.ref.set_alpha(aparece(t, t_p - 0.6, 0.5))
    c6.lref.set_alpha(aparece(t, t_p - 0.3, 0.5))
    por_alpha(c6.ep, aparece(t, t_p, 0.6))
    c6.lp.set_alpha(aparece(t, quando(c, 2, "nunca desliga"), 0.5))
    a = aparece(t, quando(c, 2, "também"), 0.6)
    realcado = t > f[4]["start_local"]
    c6.alvo.set_alpha(a * (1.0 if realcado else 0.5))
    c6.alvo.set_linewidth(3.4 + 2.2 * (0.5 + 0.5 * np.sin(2 * np.pi * (t - f[4]["start_local"]) * 0.9)) if realcado else 2.6)
    a = aparece(t, f[4]["start_local"] + 2.2, 0.6)
    c6.seta.set_alpha(a)
    c6.lseta.set_alpha(a)


# ----------------------------------------------------------------- cena 7
def c7(fig, ax, c, t, d):
    s = [x["start_local"] for x in c["frases"]]
    a = aparece(t, 0.6, 0.9)
    T(ax, W / 2, 735 - 24 * (1 - a), "Quanto dá para economizar", 80, INK, "bold", alpha=a, ha="center")
    T(ax, W / 2, 612 - 24 * (1 - a), "sem quebrar o serviço?", 80, CIANO, "bold", alpha=a, ha="center")
    cartoes = (("Próximo passo", "multas mais finas, entre 0 e 0,5,", "e mais seeds de treino", CIANO),
               ("Em paralelo", "teste sem treinamento: a regra de serviço", "é passada ao modelo em texto", ROXA))
    for i, (titulo, l1, l2, cor) in enumerate(cartoes):
        a = aparece(t, s[0] + 2.6 + 0.5 * i, 0.6)
        x0 = 210 + 790 * i
        caixa(ax, x0, 300, x0 + 710, 470, alpha=a)
        ax.add_patch(Rectangle((x0, 300), 8, 170, fc=cor, ec="none", alpha=a, zorder=4))
        T(ax, x0 + 44, 432, titulo.upper(), 22, cor, "semibold", alpha=a)
        T(ax, x0 + 44, 374, l1 + "\n" + l2, 26, INK, alpha=a, va="center", linespacing=1.4)
    T(ax, W / 2, 222, f"resultados parciais de {d['data_resultados']} · simulador ns-3 · "
                      f"{milhar(d['transicoes'])} transições",
      22, MUTE, alpha=aparece(t, s[0] + 3.8, 0.6), ha="center")


CENAS = {"s1": c1, "s2": c2, "s3": c3, "s4": c4, "s5": c5, "s6": c6, "s7": c7}


# ----------------------------------------------------------------- orquestração
def quadro(fig, ax, cena, t, dados, total):
    ax.cla()
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.set_zorder(20)   # fica acima dos eixos dos gráficos: legendas, transição e legendas queimadas
    CENAS[cena["id"]](fig, ax, cena, t, dados)
    moldura(ax, cena, t, cena["start"] + t, total)


def main(argv):
    linha_do_tempo = json.loads((AQUI / "timeline.json").read_text(encoding="utf-8"))
    cenas = {c["id"]: c for c in linha_do_tempo["cenas"]}
    total = float(linha_do_tempo["total"])

    if argv[:1] == ["dados"]:
        d = coletar_dados()
        for k in ("intensidade", "transicoes", "episodios_dataset", "base"):
            print(k, "=", json.dumps(d[k], ensure_ascii=False))
        return 0
    d = json.loads((AQUI / "dados.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])

    if argv[:1] == ["still"]:
        cena = cenas[argv[1]]
        (AQUI / "quadros").mkdir(exist_ok=True)
        for t in argv[2:]:
            quadro(fig, ax, cena, float(t), d, total)
            saida = AQUI / "quadros" / f"{argv[1]}_{float(t):05.1f}.png"
            fig.savefig(saida, facecolor=BG)
            print(saida)
        return 0
    if argv[:1] == ["cena"]:
        cena = cenas[argv[1]]
        # quadros contados pelos instantes acumulados, para a soma das cenas fechar em 120,000 s
        n = int(round((cena["start"] + cena["dur"]) * FPS)) - int(round(cena["start"] * FPS))
        saida = AQUI / "cenas" / f"{cena['id']}.mp4"
        saida.parent.mkdir(exist_ok=True)
        escritor = anim.FFMpegWriter(fps=FPS, codec="libx264", bitrate=9000,
                                     extra_args=["-pix_fmt", "yuv420p", "-preset", "medium"])
        with escritor.saving(fig, str(saida), dpi=100):
            for i in range(n):
                quadro(fig, ax, cena, i / FPS, d, total)
                escritor.grab_frame()
        print(saida, n, "quadros")
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
