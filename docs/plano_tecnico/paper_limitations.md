# Declarações e limitações do paper (fonte única para a seção de validade)

**Consolidação das auditorias de 10/11/2026** — lente 3GPP/O-RAN (A1–A9) e lente
de engenharia de dados (D1–D8). Cada declaração abaixo DEVE aparecer (como
limitação declarada ou nota metodológica) no manuscrito.

## Declarações de arquitetura e modelo (3GPP)

- **A1 (KPMs)**: nomes genuínos TS 28.552/E2SM-KPM; sufixos `(cellAverageLatency)`/`.UEID` são estilo E2SM-KPM; "throughput" = volume PDCP **PDU** (não goodput SDU); latência medida no PDCP do CU-UP (gNB-side L2, sem segmento ar/UE). Incluir tabela KPM→definição TS 28.552.
- **A2 (RLF → outage)**: nossa métrica é **proxy de outage** (snapshot de UEs com L3 SINR < −5 dB por indicação), sem T310/N310/histerese/re-estabelecimento (TS 38.331 §5.3.13); −5 dB ≠ Qout FR1 (≈ −8 dB, TS 38.133). **Renomear para "outage UEs (SINR < −5 dB)"**; "RLF" apenas como termo herdado do artigo base.
- **A3 (E/thr)**: E/thr é o **inverso** do KPI TS 28.554 (EE = bit/J); reportar também em bit/J.
- **A4 (cenário)**: geometria **macro urbana low-band** (ISD 1.700 m, 850 MHz/20 MHz) com modelo de propagação UMi Street Canyon (válido em 0,5–100 GHz); a etiqueta "UMi/pico" do paper base é inconsistente com ISD/TX. Declarar o dimensionamento de tráfego (25% full-buffer 20 Mbps) como causa da alta latência/outage.
- **A5 (energia)**: EARTH é calibrado para LTE **macro** (defesa: o ISD é macro; citar Auer et al. 2011 diretamente, não só a revisão MDPI); **inconsistência corrigida**: TxPower default do gNB no fork é 30 dBm = 1 W, então a inclinação de 94·x W (P_max=20 W) sobrestima a sensibilidade à carga — **sensibilidade executada sob 3 modelos** (D1 20 W / P_max 1 W / linha micro 56 W): ΔE e E/thr > 1 **robustos em todos** (`analysis/baseline_summary_pmax1.csv`, `_micro.csv`).
- **A6 (κ)**: κ=2 absoluto inviável (Always-On: outage médio 7,59, máx 18) → **κ relativo** (μ_AO + 1σ ≈ 9,8; não pior que tupla 4-2-1).
- **A7 (classes)**: qci/5QI degenerados (bearer único no cenário) — SLA por classe é trabalho futuro; categorias 3GPP usadas apenas como motivação do bound relativo de latência.
- **A8 (ciclo de controle)**: (1) arquivo+semáforos ≠ E2/RIC real; (2) atraso de atuação de 1 indicação (100–200 ms); (3) δ denso premia dwell longo — **proxy de churn/estabilidade, não de energia de wake-up**; sleep mode 1 (71 µs) é alegação do paper base não reproduzida pelo fork (sem modelo RF); modo compatível com 100 ms seria 3/4.
- **A9 (enquadramento F1–F3)**: F2 é o achado mais sólido; F1 blindado pela sensibilidade A5; F3 enquadrado como "sleep irrestrito revelando fragilidades latentes do simulador + necessidade de histerese", não prova operacional.

## Declarações de dados (engenharia)

- **D1**: delta arquivo/DB de 1 timestamp (bsState.txt 707×7 vs DB 700×7) — documentar; nada a re-executar.
- **D2 (pareamento)**: static e dynamic na mesma (tupla,seed) compartilham realização de canal (4/15 pares idênticos a 6+ dígitos; r=0,88 nos demais) — **comparações entre políticas reportadas como pares pareados**; nunca como amostras independentes.
- **D3 (potência estatística)**: ΔE entre tuplas sólido (t≈140; energia determinística); **Δthr entre tuplas com n=3–5 não sustenta separação** (Welch p=0,375) → reportar sobreposição de ICs; ≥10 seeds/célula se quisermos separar Δthr.
- **D4 (calibração)**: calibração train-only aplicada no dataset limpo (`reward_calibration_trainonly.npz`, 10/11); a v1 (`37runs`) tinha vazamento (calibração = pool inteiro) — dataset v1 supersedido.
- **D5 (dataset limpo)**: `baselines_dataset_clean.npz` = 35 episódios reais (37 ok − 2 duplicatas estático/dinâmico), 3.377 transições, **sem rollouts de debug** (a v1 "37runs" tinha 55 episódios/32% duplicatas/debug misturados — supersedida); treinos H3 re-validar no limpo.
- **D6 (BEAM)**: greedy = all-ON **por construção** (Θ penaliza sleep) — reportar como **diagnóstico da estrutura do reward**, nunca como política distinta do Always-On; cadeia de checkpoints documentada (`bandit_state.json.epoch1287.bak` = treino posterior revertido).
- **D7/D8 (retomada)**: completude validada **por conteúdo** (bsState ≥ 700 linhas + database.db — fix D8 no coletor); 5 runs parciais pós-queda apagados e re-programados; contagem de aceitação usa filesystem validado, não o manifest append-only.

## Números prontos vs. pendentes (auditoria de dados)

**Prontos**: IC95 por política (conferido por recomputação); ΔE por tupla com IC apertado; contrato de reward (err <5e-8); integridade estrutural dos 40 runs; sensibilidade de energia (3 modelos); contabilidade BEAM.
**Pendentes**: treinos H3 no dataset limpo (em voo); Δthr entre tuplas (sobreposição de ICs ou ≥10 seeds); evals live de DRL (Tier M).
