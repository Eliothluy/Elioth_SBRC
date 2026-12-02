# Fundamentação do SLA — de onde vem cada restrição (sem invenção)

## Revisão de 25/11/2026 — cenário corrigido e normas 3GPP atualizadas

**Por que revisar.** O cenário rodava com o tráfego em uplink
(`docs/plano_tecnico/validacao_sentido_trafego.md`); todas as simulações antigas foram
apagadas. **Nenhum valor numérico da seção "Histórico" abaixo serve**: τ_SLA, κ, μ_AO e a
banda do Static (4,2,1) serão derivados de novo a partir do Always-On do cenário corrigido.

**Resposta curta a "qual artigo dá o SLA?".** Nenhum artigo publica limiar numérico de SLA
para este cenário. O que existe é o seguinte, com cada fonte verificada:

| Fonte | O que ela dá | O que ela não dá | Verificação (25/11) |
|---|---|---|---|
| **3GPP TS 23.501 V19.9.0** (Release 19, out/2026; ETSI TS 123 501 V19.9.0), cláusula 5.7.3.4 e Tabela 5.7.4-1 | **Limiar normativo de latência e de perda** para a classe de serviço: 5QI 9 (não-GBR, vídeo em buffer e serviços TCP) tem **orçamento de atraso de pacote (PDB) de 300 ms** e **taxa de erro de 10⁻⁶**; "In uncongested scenarios, 98 percent of the packets should not experience a delay exceeding the 5QI's PDB" | Piso de vazão: cláusula 5.7.2.5 — GFBR/MFBR existem "For GBR QoS Flows only"; a portadora do simulador é não-GBR | Texto lido do PDF da ETSI (p. 204 e 206–211 do PDF) |
| **3GPP TS 28.552 V19.9.0** (out/2026; ETSI TS 128 552 V19.9.0) | **Definição das medições**: cláusula 5.1.1.1.6, atraso de downlink entre NG-RAN e UE (`DRB.DelayDlNgranUeDist.Bin`: soma do atraso no CU-UP, F1-U, DU e na interface Uu); 5.1.1.3.1 `DRB.UEThpDl` (kbit/s); 5.1.1.2.1 `RRU.PrbUsedDl` (0–100 %); 5.1.3.3.1 `DRB.PdcpSduDelayDl` (0,1 ms, atraso **dentro do CU-UP**) | Qualquer limiar | Texto lido do PDF da ETSI (p. 35, 37, 42, 54, 192, 198 do PDF) |
| **PPO-EPO** (IEEE ICC Workshops 2025) | A **forma** do piso de vazão: `R̄_after ≥ δ·R̄_before`, com δ ∈ [0,1] | O valor de δ (fica simbólico) | DOI [10.1109/ICCWorkshops67674.2025.11162233](https://doi.org/10.1109/ICCWorkshops67674.2025.11162233) — Crossref: *PPO-EPO: Energy and Performance Optimization for O-RAN Using Reinforcement Learning*, publicado em 08/06/2025 |
| **Kairos** (IEEE INFOCOM 2025) | A **forma** de restrição de atraso com garantia em quantil de cauda | Limiar para o nosso cenário (usa limiares autorais por classe) | DOI [10.1109/INFOCOM55648.2025.11044736](https://doi.org/10.1109/INFOCOM55648.2025.11044736) — Crossref: *Kairos: Energy-Efficient Radio Unit Control for O-RAN via Advanced Sleep Modes*, publicado em 19/05/2025 |
| **Bordin et al.** (IEEE CCNC 2025, artigo base) | A **banda de qualidade do próprio artigo**: no máximo 2 UEs em RLF (Seção V) | Viabilidade dessa banda no simulador | DOI [10.1109/CCNC54725.2025.10976108](https://doi.org/10.1109/CCNC54725.2025.10976108) — Crossref: publicado em 10/01/2025 |
| **BEAM** (IEEE NOMS 2026, artigo base) | Nada numérico: "minimum target" simbólico | Tudo | DOI [10.1109/NOMS69089.2026.11668143](https://doi.org/10.1109/NOMS69089.2026.11668143) — Crossref: publicado em 05/2026 |

A correspondência entre o simulador e a norma é direta: a portadora padrão do mmWave
module é `EpsBearer::NGBR_VIDEO_TCP_DEFAULT`, ou seja, **QCI 9**
(`src/lte/model/eps-bearer.h:96`), e a mistura de tráfego do artigo (TCP, vídeo em
buffer) é o serviço-exemplo do 5QI 9 na Tabela 5.7.4-1.

## O que é norma, o que é forma publicada e o que é escolha nossa

| Termo | Limiar | Origem | Classificação |
|---|---|---|---|
| **Latência** | 98 % dos pacotes de downlink com atraso NG-RAN → UE ≤ **300 ms** | TS 23.501 V19.9.0, 5.7.3.4 e Tabela 5.7.4-1 (5QI 9) | **Normativo** |
| **Perda** | taxa de erro de pacote ≤ **10⁻⁶** | idem | **Normativo** |
| **Vazão** | ρ̄ ≥ δ·μ_AO, com μ_AO medido no Always-On do cenário corrigido | forma: PPO-EPO (Eq. 13); **δ não é publicado** | **Escolha nossa, declarada** (varredura) |
| **RLF** | no máximo 2 UEs abaixo de −5 dB | banda do artigo base (Bordin, Seção V) | **Publicada**; viabilidade a medir |
| Latência relativa (p95 ≤ 1,25× Always-On) | usado até 23/11 | nossa | **Escolha nossa**; fica só como métrica secundária, se declarada |

Duas condições de honestidade sobre o limiar normativo:

1. O requisito dos 98 % vale "em cenários sem congestionamento" (texto da cláusula
   5.7.3.4). Se o próprio Always-On violar, o cenário do artigo está congestionado; isso é
   um resultado a reportar, não um SLA a calibrar por cima.
2. O simulador grava o atraso **médio por UE e por intervalo de 100 ms**, não pacote a
   pacote. A fração de pacotes dentro de 300 ms é aproximada ponderando cada intervalo
   pelo número de PDUs recebidos nele.

## Derivação no cenário corrigido (procedimento)

1. Campanha de linhas de base em `ns-o-ran-gym/examples/output/dl_v2/baselines/`
   (Always-On, Random, Static e Dynamic; 5 seeds cada).
2. No Always-On, medir com `metricas_por_usuario.py`: μ_AO (vazão da recompensa, em bytes
   por indicação e em Mbit/s), a fração ponderada de pacotes com atraso ≤ 300 ms e os
   percentis ponderados p50/p95/p98, e a outagem média e máxima.
3. Registrar os valores e a procedência em `experiment-configs/sla_values_dl.json` antes
   de treinar o CMDP (τ_SLA = δ·μ_AO).

**Estado em 25/11:** valores ainda não derivados (a campanha está em andamento).

## Correção de unidade

`DRB.PdcpSduDelayDl` vem em 0,1 ms (TS 28.552 V19.9.0, cláusula 5.1.3.3.1: "the mean
delay in 0.1 millisecond"). Os valores citados antes de 25/11 estavam 10× altos. O
simulador rotula como `DRB.PdcpSduDelayDl(cellAverageLatency)` um atraso medido do PDCP
do eNB ao PDCP do UE; pelo conteúdo ele corresponde à medição da cláusula 5.1.1.1.6
(atraso entre NG-RAN e UE), não à da 5.1.3.3.1 (dentro do CU-UP).

---

# Histórico (06/11 a 23/11/2026, cenário antigo — NÃO usar os valores)

**Data:** 06/11/2026 · **Questão:** "não podemos inventar um SLA da cabeça" —
então cada termo do SLA do CMDP é ancorado em uma das quatro fontes abaixo.
**Achado de varredura:** nenhum paper do SOTA publica limiares absolutos de SLA
para cell sleep no nosso cenário — PPO-EPO define a restrição **simbolicamente**
(δ ∈ [0,1] sem valor; limitação de reprodutibilidade declarada), o BEAM diz
"minimum target" sem número, e o Kairos usa limiares autorais por classe. O
nosso SLA é, portanto, **composto por forma literária + métricas normativas 3GPP
+ bandas de qualidade do próprio artigo base + varredura de sensibilidade**.

## Composição do SLA (termo a termo)

| Termo | Valor nosso | Âncora no estado da arte / normas | Como entra no CMDP |
|---|---|---|---|
| **Piso de vazão** | `thr ≥ δ·μ_AO`, δ ∈ {0,7; 0,8; 0,9} (primário: 0,9) | **Forma**: PPO-EPO (IEEE ICC WS 2025, DOI 10.1109/ICCWorkshops67674.2025.11162233), Eq. 13: `R̄_after ≥ δ·R̄_before`, δ∈[0,1] — simbólico, sem valor publicado. **Valor primário δ=0,9** justificado por dois argumentos declarados: (i) "não pior que a prática aceita menos agressiva" — o baseline Static (4,2,1) real entrega −10,09% de vazão (nosso 37/40), i.e., o piso do xApp é casar o que operadores já aceitam com sleep estático; (ii) coerência com o critério de aceitação pré-registrado H2 (Δthr ≥ −10%) | Hinge Lagrangiano `r − λ·max(0, τ_SLA − ρ̄^(W))`; δ varrido como sensibilidade (cada δ desloca a região viável) |
| **RLF/outage** | κ **relativo**: outage ≤ μ_AO + 1σ (≈ 9,8 UEs) e não pior que a tupla 4-2-1 (máx 18) | **A6 (auditoria 3GPP, 10/11): o κ=2 absoluto é INVIÁVEL** — o Always-On tem outage médio 7,59 e máx 18 nos 5 seeds (a referência opera acima de 2); a banda RLF ≤ 2 do Bordin §V refere-se à métrica-proxy de outage (A2). Formas relativas defensáveis: piso = performance da prática aceita menos agressiva (tupla 4-2-1) + folga de 1σ da referência | Restrição opcional `qos-rlf-max` do CMDP (ε) com o valor relativo; e critério de aceitação da avaliação |
| **Latência** | p95 ≤ 1,25× Always-On (relativa; reportada como métrica de 1ª classe) | **Kairos** (INFOCOM 2025, DOI 10.1109/INFOCOM55648.2025.11044736; arXiv:2501.15853): restrição dura de delay por slice Δ ∈ {1–64 ms} por classe, garantia no **quantil de cauda α = 0,995**, violação ≈ 0 — limiares autorais motivados por categorias 3GPP (URLLC <1 ms, eMBB 1–10 ms, mMTC ≥10 ms; §III). Nossa janela de 100 ms torna ms absolutos incomparáveis ⇒ bound relativo ao AO; **métrica normativa**: 3GPP TS 28.552 (`DRB.PdcpSduDelayDl` é a KPM 3GPP que ingerimos) | 2º ciclo: gate composto multi-QoS (vazão **e** cauda de latência), estrutura do hinge = Kairos eq. 9 (`max(0, δ−Δ)`) |
| **Métrica de eficiência** | E/thr (watts por bit) | **3GPP TS 28.554** define EE = volume de dados / energia (bit/J) — nosso E/thr é o **INVERSO** do KPI normativo (A3, auditoria 10/11: reportar também em bit/J); sensibilidade verificada sob 3 modelos de potência (D1 20 W / 1 W / linha micro — E/thr > 1 em todos, F1 blindado) | Métrica de avaliação (não restrição) |
| **KPMs/estado** | 85/70 dims | **3GPP TS 28.552** (definições das KPMs ingeridas: PdcpSduDelayDl, PrbUsedDl, TotNbrDl…) + O-RAN WG (relatórios E2) | Já implementado |

## Como citar no paper (parágrafo do SLA)

> Following PPO-EPO [X], we formulate the service floor relative to the
> unconstrained baseline, `ρ̄ ≥ δ·μ_AO`; as [X] publishes no value for δ, we
> set the primary floor at δ = 0.9 — matching the throughput of the least
> aggressive accepted sleep practice in our scenario (Static (4,2,1), −10.1%)
> — and sweep δ ∈ {0.7, 0.9} as sensitivity. The RLF cap (≤ 2 UEs) follows the
> quality band of the base paper's own evaluation [Bordin §V]. Latency is
> reported as the 3GPP TS 28.552 PDCP delay KPM with a tail bound relative to
> Always-On, mirroring the hard per-slice delay constraints with tail quantile
> guarantees of Kairos [Y] (α = 0.995), whose hinge form our Lagrangian
> penalty shares. We additionally note that no prior work publishes absolute
> SLA thresholds for this scenario — a reproducibility gap our benchmark
> addresses by releasing the full protocol.

## Implicações práticas

1. **Grade final CMDP ganha a varredura de δ**: λ ∈ {0; 0,5; 1; 2; 5; 10} ×
   δ ∈ {0,7; 0,8; 0,9} × 3 seeds = 54 treinos offline (CPU barata; τ_SLA =
   δ·μ_AO com μ_AO medido no dataset — 76.686 → τ ∈ {53.680; 61.349; 69.017}).
   **Nota (23/11):** os 76.686 são a média do Always-On com 3 seeds (tabela de 21
   runs). Com os 5 seeds usados como referência em todas as comparações, μ_AO =
   74.732, e os três pisos registrados correspondem a δ ≈ 0,72 / 0,82 / 0,93.
   Mantêm-se os valores absolutos pré-registrados (nenhum resultado os tinha
   usado antes desta data) e o paper reporta τ em bytes/indicação. No dataset do
   Tier M, a fração de transições abaixo de cada piso é 62,3% / 69,9% / 76,9%.
2. **A declaração de reprodutibilidade é um argumento a favor**: o SOTA não
   publica o número que permite comparar — nós publicamos (protocolo + valores
   + varredura), reforçando a contribuição de benchmark.
3. **Latência continua fora do treino no 1º ciclo** (decisão de 29/10 mantida);
   entra no gate composto do 2º ciclo com a forma do Kairos.

Fontes verificadas: [PPO-EPO, arXiv:2504.14749 / IEEE ICC WS 2025](https://doi.org/10.1109/ICCWorkshops67674.2025.11162233) ·
[Kairos, INFOCOM 2025 / arXiv:2501.15853](https://doi.org/10.1109/INFOCOM55648.2025.11044736) ·
[BEAM, NOMS 2026](https://doi.org/10.1109/NOMS69089.2026.11668143) (QoS simbólica) ·
Bordin CCNC 2025 §V (banda RLF) · 3GPP TS 28.552 / TS 28.554 (KPMs e KPI de EE).
