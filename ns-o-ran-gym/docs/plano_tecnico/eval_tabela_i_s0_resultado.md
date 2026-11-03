# Avaliação live Tabela I (seed 0, eval seed 555) — resultado e diagnóstico

**Data:** 30/10/2026 · **Modelos:** `examples/output/training/tabela_i_s0/*/best_model.pt`
(IQL PPO-1..5 + REM-DQN/CQL, treino seed 0, early stop em 50k passos)
**Runs:** `examples/output/eval/tabela_i_s0/*_r555/` — 6/6 exit 0 (2 lotes de 3,
runner detached após o OOM; ver `run_tabela_i_eval_v2.sh`).

## Resultado (modelo D1, referência Always-On 5 seeds)

| agente | thr | Δthr | ΔE | RLF máx | p95 lat | E/thr | bs_on |
|---|---|---|---|---|---|---|---|
| PPO-1..5, DQN (idênticos) | 93.329 | +24,9%* | −0,2% | 10 | 162 | 0,80 | 7,00 |

\* idêntico ao Always-On seed 555 individual (93.328,7) — a ação aplicada foi
**127 constante em todas as 693 indicações** (EsActions.txt confere).

## Diagnóstico: clonagem do comportamento, não política otimizada

1. Predições offline dos modelos sobre 400 estados do dataset: **todos os 6
   emitem exatamente a mesma distribuição** (127: 299, 27: 81, 15: 17, 103: 3) —
   os pesos da Tabela I não diferenciaram as políticas.
2. Essas predições seguem as **ações gravadas** por estado (a política ≈ behavior
   policy do dataset): com AWR β=1 e Q-values mal convergidos (best val loss
   ~1,2k; early stop em 50k), o IQL reduz-se a clonagem ponderada.
3. No live, o estado inicial (todas ON) faz prever 127 → estado não muda →
   127 para sempre (loop absorvente). O reward da política resultante
   (−0,465 = Always-On) é **pior** que a média do dataset (−0,300) e que o ótimo
   do próprio reward (Random, −0,238): os agentes não otimizam nem a Eq. (2).

## Leitura científica

- **O pipeline DRL completo funciona de ponta a ponta** (treino → modelo →
  avaliação live com ações efetivamente aplicadas e medidas).
- **H3 (dataset fraco) confirmada na forma extrema:** com 2.079 transições e
  50k passos, IQL/CQL degeneram em behavior cloning — a mesma patologia (F2)
  que criticamos no "PPO offline" do artigo base aparece no nosso treino quando
  faltam dados. O gargalo é **dado**, não algoritmo: o Tier M (400 runs /
  ~39.600 transições) é pré-requisito para qualquer alegação sobre agentes.
- Efeito colateral curioso: como a política é Always-On "perfeito", RLF máx 10
  (< 18 do AO médio) e E/thr 0,80 — pois replica a melhor seed do Always-On.

## Próximo passo encadeado

1. Rerun dos 6 crashes → 40/40 e re-conversão do dataset (~4k transições).
2. **Tier M** (`scripts/collect_dataset_campaign.py`, 3 workers ≈ 7 dias).
3. Retreino Tabela I + grade CMDP no Tier M; avaliação live 5 seeds.
