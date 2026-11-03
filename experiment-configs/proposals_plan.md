# Plano de implementação das nossas duas propostas

**Data:** 03/11/2026 · **Objetivo:** implementar e executar as duas contribuições
do artigo, ambas com runs 100% reais do ns-3 (sem `--synthetic`), em pastas
isoladas, fechando o triângulo comparativo:

| Braço | O que é | Resultados |
|---|---|---|
| Base #1 Bordin (CCNC 2025) | DRL offline, Eq. (2) | `examples/output/paper_bordin/` |
| Base #2 BEAM (NOMS 2026) | bandits multi-agente | `examples/output/paper_beam/` |
| **Proposta 1 — CMDP** | DRL offline + **SLA no objetivo** (Lagrangiano/barreira) | `examples/output/training/cmdp_grid/` + `examples/output/eval/cmdp/` |
| **Proposta 2 — clef-flash** | **foundation policy zero-shot** com SLA no prompt | `examples/output/clef/{nosla,sla}/` |

Perguntas de pesquisa pré-registradas (`comparison_plan.md`):

- **H2 (CMDP):** existe λ da grade com **ΔE ≥ +10% e ΔThr ≥ −10% e RLF máx ≤ 2**
  (IC95, 5 seeds de avaliação, ≥ 2 seeds de treino)? Se não, o resultado é a
  fronteira de inviabilidade.
- **H7 (clef-flash):** um modelo de decisão fundacional **zero-shot**, com o SLA
  declarado no prompt/esquema, evita o colapso de tráfego que o DRL treinado
  com a Eq. (2) produz? (Se sim: a informação de QoS está no estado; o que faltava
  era o objetivo.)

---

## Proposta 1 — CMDP: DRL + SLA no objetivo

### Já pronto (verificado em código)

1. **Design Rev. 1** auditado por parecer adversarial
   (`docs/plano_tecnico/cmdp_design.md`, Ajustes A1–A5): grade fixa de λ como
   caminho principal (A3), λ_max = 10 (A4), regra de coerência δ×c̄_D (A1,
   c̄_D = 0,0757 > δ = 0,05 medida nos 21 runs), dual em duas escalas (A2).
2. **Implementação atrás de flag** (default `none` preserva o artigo base):
   `constraint_mode` none|lagrangian|barrier em `src/nsoran/drl/config.py` +
   `qos.py`; CLI `--cmdp-mode/--qos-*` exposto nos wrappers
   (`examples/_agent_cli.py`); suíte **93 testes verdes**.
3. **Grade pronta para rodar:** `scripts/run_cmdp_lambda_grid.py`
   (λ ∈ {0; 0,5; 1; 2; 5; 10} × 3 seeds, dual congelado `--qos-lambda-lr 0`,
   τ_SLA = 53.680 bytes/indicação, λ_max = 10; retomável, custo em
   `grid_runs.csv`).
4. **Estado compact70** (posto completo via SVD) + variantes `+gate`
   (86/79/71 dims) para o 2º ciclo.

### Fases e custos

| Fase | O quê | Comando | Custo |
|---|---|---|---|
| C0a | Rerun 6 crashes → 40/40 (pré-requisito compartilhado) | `run_paper_baselines.py --only <6> --force` | ~9 h |
| C0b | Dataset 40/40 reconvertido (calibração antes) | `fit_reward_calibration.py` → `collect_real_dataset.py --runs-dir` | minutos |
| C1 | **Grade λ no dataset 40/40** (~4k transições; fumaça, não final) | `run_cmdp_lambda_grid.py --dataset <40runs>` | ~35 CPU-h |
| C2 | Tier M (400 runs) — **pré-requisito do resultado final** | `collect_dataset_campaign.py --workers 3` (detached) | ~7 dias |
| C3 | Recomputar A1 no Tier M (c̄_D vs δ) + grade final (18 treinos) + **seleção λ offline** (validação: reward + custo do SLA; sem olhar o live) | idem `--dataset dataset_tierM.npz` | ~2 dias |
| C4 | Avaliação live top-2λ × 5 seeds + porta suave (se implementada) | `ppo_2.py --eval-only --model ...` | ~15 h |
| C5 (2º ciclo) | **Barreira/porta suave Eq. (5.1′) no treino** (gap declarado: `barrier` ainda não implementado no fluxo de treino), estado `compact70+gate` (71 dims), gate composto com latência (multi-QoS) | novo módulo + wrapper | ~1–2 dias código + ~20 h máquina |

**Regra anti-vazamento:** λ é escolhido por validação offline; só os top-2λ
vão para o live. **Critério de aceitação:** H2 acima; reportar também
E/thr, p95 de latência, violações de SLA/episódio, custo computacional.

---

## Proposta 2 — clef-flash: foundation policy zero-shot com SLA no prompt

Modelo: `Cloudflare/clef-flash` (HuggingFace, Apache-2.0) — decision model
fine-tuned do Qwen3.5-9B: estado (JSON) + esquema de perguntas tipadas →
**probabilidades de todas as opções numa passada** (sem geração de texto).
Nossa interface é literal: pergunta `choice` com as 128 ações (bitmap das
células 2–8) sobre o estado dos KPMs.

### Fases

| Fase | O quê | Detalhes | Custo |
|---|---|---|---|
| **A — go/no-go** (~2 h) | Baixar modelo quantizado e inferir sobre estados reais | **venv dedicado** `.venv-clef` (não tocar no principal); dois caminhos: (A1) transformers + quantização NF4 (~5,6 GB, cabe na GTX 1660 6 GB) com o `joint_schema_model.py` oficial; (A2) GGUF Q4 via llama.cpp/Ollama. Teste: 10 estados reais dos `database.db` → schema de 128 opções → distribuição; medir latência/VRAM. **Se o schema head não sobreviver à quantização → fallback Qwen3.5-9B base com o mesmo protocolo (few-shot)** | download ~6 GB + 2 h |
| **B — integração** (~1 dia) | Política e driver | `examples/clef_policy.py` (`ClefPolicy.predict(obs)`: estado 70-KPM compacto → JSON + `choice` de 128 ações; flag `sla` injeta a instrução de SLA no prompt: "keep window throughput ≥ τ_SLA; do not sleep cells with active UEs unless load is low"; argmax determinístico) + `examples/clef_run.py` (driver live no padrão do `beam_run.py`: política congelada, sem updates, CSV por época) + testes unitários do mapeamento/parse com mock (sem rede, sem ns-3) | 1 dia código |
| **C — campanha** (~15 h máquina) | 2 braços × 5 seeds | `clef_run.py` × {zero-shot puro, zero-shot+SLA} × seeds 555–559, 3 workers, pastas `examples/output/clef/{nosla,sla}/` | 10 runs × ~1,3 h |
| D — análise | Pareto + Tabela III | pontos dos 2 braços em `compare_runs.py`/Fig. 3; comparar com Bordin (DRL treinado) e BEAM | minutos |

**Vantagem estrutural:** o braço clef **não depende do Tier M** (zero-shot) —
pode fechar antes da coleta, em paralelo ao BEAM que já roda (usa GPU + ~6 GB
de RAM; manter ≤ 2 sims ns-3 simultâneas enquanto o modelo estiver carregado).

**Riscos e salvaguardas:** (1) head custom sob quantização — Fase A é o
go/no-go, fallback Qwen3.5-9B; (2) citabilidade (model card, não paper) — citar
o repositório + registrar o protocolo como contribuição (o protocolo zero-shot
é intercambiável de modelo); (3) nondeterminismo de GPU — `argmax` com
temperatura 0 e seed fixa por run; (4) não substitui o CMDP: entra como sonda
empírica da H7, não como solução operacional (latência de inferência e custo
de serving são limitações declaradas).

**Critério de aceitação (H7):** o braço `sla` fica na região viável
(ΔThr ≥ −10%) com economia de energia > 0 e sem colapso de RLF; o braço
`nosla` posiciona-se onde o estado (sem objetivo) o levar — a diferença entre
os dois braços é a evidência de que "o objetivo importa, não o decisor".

---

## Sequência global (a partir de hoje)

1. **BEAM** — já rodando (treino + evals, ~10,5 h).
2. **clef A+B** — em paralelo ao BEAM (GPU ociosa, ≤2 sims ns-3 simultâneas).
3. **clef C** — quando BEAM terminar (libera os 3 workers).
4. **C0a/C0b** (rerun 40/40) — após clef C.
5. **C1** (grade λ de fumaça no dataset 40/40) — paralelo, CPU only.
6. **Tier M** (7 dias, máquina exclusiva) → **C3/C4** (grade final + evals) →
   **C5** (porta suave + gate de latência).

**Orçamento total até o artigo fechado:** ~10–12 dias de máquina + ~4 dias de
código, dos quais o Tier M é ~60%.
