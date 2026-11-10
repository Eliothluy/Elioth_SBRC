# Fundamentação do SLA — de onde vem cada restrição (sem invenção)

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
| **RLF** | máx ≤ 2 UEs | **Bordin et al. (CCNC 2025) §V** (o próprio artigo base): a banda de qualidade narrada é PPO-1/DQN com máx. 2/1 UEs em RLF vs. Static/Dynamic máx. 3 — i.e., ≤ 2 é a fronteira "DRL de qualidade" do artigo base. (Kairos trata RLF análogo: cobertura/serviço como restrição dura) | Restrição opcional `qos-rlf-max` do CMDP (ε); e critério de aceitação da avaliação |
| **Latência** | p95 ≤ 1,25× Always-On (relativa; reportada como métrica de 1ª classe) | **Kairos** (INFOCOM 2025, DOI 10.1109/INFOCOM55648.2025.11044736; arXiv:2501.15853): restrição dura de delay por slice Δ ∈ {1–64 ms} por classe, garantia no **quantil de cauda α = 0,995**, violação ≈ 0 — limiares autorais motivados por categorias 3GPP (URLLC <1 ms, eMBB 1–10 ms, mMTC ≥10 ms; §III). Nossa janela de 100 ms torna ms absolutos incomparáveis ⇒ bound relativo ao AO; **métrica normativa**: 3GPP TS 28.552 (`DRB.PdcpSduDelayDl` é a KPM 3GPP que ingerimos) | 2º ciclo: gate composto multi-QoS (vazão **e** cauda de latência), estrutura do hinge = Kairos eq. 9 (`max(0, δ−Δ)`) |
| **Métrica de eficiência** | E/thr (watts por bit) | **3GPP TS 28.554**: KPI de eficiência energética definido como volume de dados / energia consumida — nossa intensidade energética é a razão normativa do 3GPP, não invenção | Métrica de avaliação (não restrição) |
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
2. **A declaração de reprodutibilidade é um argumento a favor**: o SOTA não
   publica o número que permite comparar — nós publicamos (protocolo + valores
   + varredura), reforçando a contribuição de benchmark.
3. **Latência continua fora do treino no 1º ciclo** (decisão de 29/10 mantida);
   entra no gate composto do 2º ciclo com a forma do Kairos.

Fontes verificadas: [PPO-EPO, arXiv:2504.14749 / IEEE ICC WS 2025](https://doi.org/10.1109/ICCWorkshops67674.2025.11162233) ·
[Kairos, INFOCOM 2025 / arXiv:2501.15853](https://doi.org/10.1109/INFOCOM55648.2025.11044736) ·
[BEAM, NOMS 2026](https://doi.org/10.1109/NOMS69089.2026.11668143) (QoS simbólica) ·
Bordin CCNC 2025 §V (banda RLF) · 3GPP TS 28.552 / TS 28.554 (KPMs e KPI de EE).
