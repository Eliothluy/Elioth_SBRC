# Status do fechamento dos dois artigos base — atualizado em 02/12/2026

## 02/12/2026 — Correções de pipeline, IQL canônico, Safe-IQL, Barrier, BEAM e F1/F2 recomputados em `dl_v2`

**1. Recomputação de F1 (sensibilidade energética) e F2 (decomposição do reward) nos 40 baselines válidos de `dl_v2` (`trafficModel=5`, `n=3.960` transições, 0 abortados):**

- **F1 (economia ilusória — `E/thr > 1.0` em 100% das políticas de sleep sob todos os 4 modelos energéticos, `examples/output/dl_v2/analysis/`):**
  - EARTH Macro D1 (`P0=130 W, P_max=20 W, Δp=4,7, P_sleep=75 W`): Always-On `965.904 ± 87.954` B/ind, `1.226,4 ± 36,0` W; Static `ΔThr=-23,42%`, `ΔE=-15,20%`, `E/thr=1,107x`; Dynamic `-24,32%`, `-15,39%`, `1,118x`; Random `-44,21%`, `-28,74%`, `1,277x`.
  - `_pmax1` (`P_max=1,0 W`): Always-On `925,8 ± 1,8` W; Static `ΔE=-12,29%`, `E/thr=1,145x`; Dynamic `-12,31%`, `1,159x`; Random `-21,64%`, `1,404x`.
  - `_micro` (EARTH Micro `P0=56 W, P_max=6,3 W, Δp=2,6, P_sleep=39 W`): Always-On `447,1 ± 6,3` W; Static `ΔE=-10,58%`, `E/thr=1,168x`; Dynamic `-10,67%`, `1,180x`; Random `-19,54%`, `1,442x`.
  - `_proxy` (`TB.TotNbrDl.1 * 1.0`): Always-On `3.631,9 ± 385,7`; Static `ΔE=-9,76%`, `E/thr=1,178x`; Dynamic `-11,78%`, `1,166x`; Random `-39,71%`, `1,081x`.
- **F2 (ótimo degenerado — `reward_decomposition*.md` em `dl_v2/analysis/`):**
  - Tanto em D1 watts (`baselines_40_diag.npz`) quanto em proxy (`baselines_40_diag_proxy.npz`), **Random é a política ótima em 6 de 6 conjuntos de pesos da Tabela I**, inclusive PPO-1 (`Always-On=-0,128`, `Static=-0,081`, `Dynamic=-0,083`, **`Random=-0,061`** em D1 watts).
  - `bs_on` responde por **40,0%** da massa negativa do reward (`dp = 0,280`, `corr(r, bs_on) = -0,967` em D1 / `-0,976` em proxy); enquanto `throughput` apresenta correlação **negativa** com o reward (`corr(r, thr) = -0,556` em D1 / `-0,577` em proxy) e `rlf` apresenta correlação **positiva** (`corr(r, rlf) = +0,150` em D1 / `+0,159` em proxy).

**2. Correções de código e pipeline implementadas (preservando integralmente a coleta ativa do Tier M):**

- **Calibração de estado `train-only` + `compact70` ponta a ponta:** novo `examples/fit_state_calibration.py` + `raw_observations_from_ns3_runs` em `real_data.py` (zera features comprimidas em `[0, 1]`: `0/85` features com `p99 < 0,1` em `baselines_40_diag.npz`); `state_variant` / `state_calibration_file` propagados via `collect_real_dataset.py` -> `train.py` -> checkpoints `.pt` -> autodetecção em `evaluate.py` + `extract_step_metrics` suportando 70-d (`compact`) quando `info` traz os KPMs; adicionado `--skip-build` em `evaluate.py`, `_agent_cli.py` e `scripts/relanche_avalia.sh`. `relanche_constroi_dataset.sh` passa a gerar `dataset_tierM_final.npz` (85-d calibrado) e `dataset_tierM_compact70.npz` (70-d calibrado).
- **Orquestração e resumo (`dl_v2`):** `scripts/summarize_tierM.py` corrigido para `{folder}_s{tseed}_r{seed}` (bug `_r_r555`), deltas **pareados seed-a-seed** (`seed i` vs `Always-On seed i` com IC95), suporte a `compact70` em `characterize()` e inclusão de `safe_iql` e `barrier`; `scripts/chain_relanche2.sh` substituído atomicamente (`os.replace`) corrigindo `*_s0_r555.time`.
- **IQL canônico + Safe-IQL + Soft Barrier (`src/nsoran/drl/iql.py`, `offline.py`, `train.py`, `qos.py`):**
  - `q1_target`/`q2_target` canônicos no lugar de `value_target`, remoção de `q_next` morto, otimizadores separados (`q_optimizer`, `v_optimizer`, `policy_optimizer` com `policy_weight_decay=1e-4` e `policy_entropy_coef`), early stop desacoplado sobre `validation_critic_loss` (`--no-early-stop` opcional) e `lambda_history` registrado apenas nos pontos de avaliação.
  - **Safe-IQL (`--cmdp-mode safe_iql`):** críticos de custo `Qc1`/`Qc2`/`Vc` (`cost_tau=0,3`), ascensão dual condicionada na política `pi(a|s)` (`policy_expected_cost`) e filtro seguro por viabilidade em `act()`.
  - **Soft Barrier (`--cmdp-mode barrier`):** re-scoring por episódio via `OfflineDataset.with_barrier_rewards(...)` respeitando fronteiras de `episode_ids`.
  - `relanche_treina_cmdp.sh` e `relanche_filas.py` atualizados para `dataset_tierM_compact70.npz`, restrição multi-QoS (`τ_SLA` + `κ_RLF = 8,1224`), grade fina/grossa `[0; 0,02; 0,05; 0,1; 0,2; 0,5; 1; 2; 5]` no piso primário + `Safe-IQL` (3 seeds) + `Soft Barrier` (3 seeds, `T = 0,05·μ_AO = 48.295,21`).
- **BEAM e regimes externos:** `beam.py` só incrementa `epoch` em `mode="train"`, adiciona `theta_metric="prb"|"tb"` (`denom`) e `tb_total` em `es_env._build_raw_kpms` (sem alterar obs 85-d); `beam_run.py` só persiste JSON em `train`. Criados para execução pós-Tier-M: `scripts/relanche_beam_completo.sh`, `src/environments/scenario_configurations/paper_es_use_case_lowload_ues3.json` e `scripts/relanche_eval_regimes.sh`. Relatórios antigos da raiz (`analysis/*.md`) marcados como `[OBSOLETO — CENÁRIO UPLINK]`.

## 25/11 — O cenário rodava com tráfego em UPLINK; validado, apagado e relançado

**O quê.** O `trafficModel=4` instala as fontes de tráfego nos UEs (**uplink**); o
artigo (p. 4, Seção V-A) define o tráfego como ***downlink***. Como a recompensa mede a
vazão de downlink das células NR, a "vazão" de todos os resultados anteriores era só
respostas TCP.

**Validação (três caminhos independentes)** — registro completo em
`docs/plano_tecnico/validacao_sentido_trafego.md`:

1. texto original do artigo: *"The user's downlink traffic is a mixture of four
   heterogeneous traffic models"*;
2. código do simulador: `clientHelper*.Install (ueNodes.Get (u))` com destino no host
   remoto;
3. o próprio binário, com log de aplicação: no caso 4, 20 nós remetentes (UEs) e um só
   destinatário (`1.0.0.2`); no caso 5, um só remetente (nó 2, host remoto) e 26
   destinatários (endereços dos UEs).

Conferência externa: a Fig. 3(a) do artigo mostra 12–30 Mbit/s para o Always-On; o
cenário corrigido dá 61–86 Mbit/s (mesma ordem de grandeza), o antigo dava 6–7 Mbit/s.

**Feito em 25/11:**

- `trafficModel=5` (mesmas fontes, no host remoto enviando aos UEs); as quatro
  `paper_es_use_case*.json` usam o 5.
- **Simulações antigas apagadas (124,8 GB)**, por instrução: baselines, Tier M, treinos e
  avaliações da Tabela I e do CMDP, BEAM. Ficou só `examples/output/_registro_cenario_ul/`
  (scripts, manifestos, logs). **Perda a registrar:** os `training_summary.json`
  estruturados dos treinos antigos foram apagados sem cópia (o pacote de custo só pegou 4
  de teste); os tempos de parede sobrevivem nos logs, e o custo será medido de novo.
- Unidade da latência corrigida: o KPM vem em 0,1 ms (TS 28.552); os valores anteriores
  estavam 10× altos.
- **SLA fundamentado de novo** (`experiment-configs/sla_grounding.md`): normas 3GPP Release 19
  lidas do PDF (TS 23.501 V19.9.0: orçamento de 300 ms para o 5QI 9 com 98% dos pacotes;
  TS 28.552 V19.9.0: definições); quatro artigos com DOI verificados na Crossref
  (PPO-EPO, Kairos, Bordin, BEAM). Separa o que é norma, o que é forma publicada e o que é
  escolha nossa.
- **BEAM:** os quantis embutidos no código eram do cenário antigo; o driver agora aceita
  `--quantiles-file`, e a cadeia mede os novos nas linhas de base.

**Caracterização do cenário corrigido (3 execuções completas de 10 s):**

| | Always-On 555 | Always-On 556 | Random 1 s 555 |
|---|---|---|---|
| energia (W) | 1258,5 | 1190,7 | 972,4 |
| vazão da recompensa (Mbit/s) | 86,2 | 78,4 | 64,4 |
| downlink recebido no UE (Mbit/s) | 70,6 | 61,5 | 61,8 |
| atraso por pacote p50 / p98 (ms) | 283 / 5117 | 298 / 5157 | 391 / 3320 |
| pacotes dentro de 300 ms | 51% | 50% | 44% |
| outagem méd. / máx. (UEs) | 5,75 / 10 | 4,57 / 9 | 17,5 / 46 |

Por usuário (Always-On 555): downlink recebido mediana 311 kbit/s, p95 6,3 Mbit/s; atraso
mediana 33 ms, p95 2,6 s. Leitura: a mistura de tráfego do artigo congestiona a rede —
**mesmo o Always-On deixa fora do orçamento normativo cerca de metade dos pacotes**.

**Em curso:**

- Campanha de 40 linhas de base desde 25/11 19:14 (fim previsto 26/11 ~12:15). Ficou
  parada das 13:35 às 19:13 por erro de argumentos no script do portão (corrigido).
- Cadeia `scripts/chain_relanche.sh` disparada às 19:20: deriva o SLA e a escala do BEAM
  → BEAM → Tier M (508 runs) → dataset → Tabela I (treino + 42 avaliações) → CMDP (54
  treinos + 54 avaliações) → resumo. Etapas 4–7 testadas em fumaça com dados reais.

**Aberto:** o artigo diz "bit-rate averaging" para os grupos em rajadas; mantivemos a
convenção do repositório dos autores (taxa do aplicativo = valor citado), o que dá média
efetiva de metade. 

## 30/11, 10:20 — Correção validada por completo; máquina reiniciou duas vezes; zelador no cron

**Validação da correção do simulador concluída em 27/11 às 19:36.** As duas últimas
comparações com o binário antigo (always_on 555 e static_2_2_0_3 555, biblioteca final)
saíram idênticas nas 6 fontes. São 6 de 6 comparações idênticas, e o run que sempre
abortava completa os 10 s. O ramo novo do `Buffer::AddAtEnd` foi acionado 3 e 2 vezes
nesses dois runs (e 2 a 7 vezes nos quatro primeiros runs do Tier M com a biblioteca
final), ou seja, a comparação exercitou o código alterado. **Os runs anteriores à
correção continuam válidos; nada foi refeito.**

**Parada de ~49 h.** A máquina reiniciou em 28/11 às 09:07 e de novo às 19:58. Coleta,
cadeia e sentinelas da sessão morreram com ela e nada voltou sozinho. Religuei às 10:17
de 30/11 com 68/508 runs do Tier M prontos.

**Zelador.** `scripts/zelador.sh` agora roda pelo cron do usuário a cada 10 minutos e 4
minutos após o boot: religa o coletor do Tier M (4 workers) e a cadeia quando estão
mortos; não mexe se existe `examples/output/dl_v2/PAUSAR`, se a cadeia terminou ou se
parou por erro. Testado nos três caminhos (tudo vivo, cadeia morta com trava presa por
órfão, e tudo derrubado). O cron recebe o PATH com `cmake`/`ninja` de `~/.local/bin`,
necessário à compilação que o coletor faz antes de começar.

**Docstrings das correções** (pedido de 27/11): `lte-rlc-am.h/.cc`, `buffer.h/.cc` e
`scripts/collect_dataset_campaign.py`; em inglês no C++, dentro das 100 colunas.

**Em curso:** Tier M com 4 workers desde 10:20 de 30/11. Previsão: Tier M até ~05/12 à
noite; Tabela I e CMDP até ~07/12. Com 5 workers seria ~1 dia antes; com 6, ~2 dias
(decisão do pesquisador, pendente).

## 27/11, 18:30 — Aborto do simulador corrigido e validado; linhas de base 40/40

**Correção.** A pilha do gdb derrubou a hipótese inicial (rotina de repasse do RRC). O
aborto é no **receptor** do RLC AM do UE (`LteRlcAm::DoReceivePdu`, remontagem de um PDU
segmentado) e a causa está em `Buffer::AddAtEnd(const Buffer&)`: neste fork um fragmento
compartilha o armazenamento do pacote pai e o MAC do UE monta cada PDU RLC de um bloco de
transporte com `p->CreateFragment()`, então dois pacotes distintos podem apontar para o
mesmo armazenamento; anexar um ao outro escrevia o armazenamento sobre ele mesmo e o assert
`m_data != start.m_data` matava a simulação. Quando não havia espaço livre no
armazenamento o mesmo chamava a ramificação de realocação e funcionava — por isso o aborto
só aparecia em algumas seeds. Correção: `Buffer::AddAtEnd` copia a origem primeiro quando
origem e destino compartilham o armazenamento. Uma proteção contra anexar um pacote a ele
mesmo ficou no RLC, mas **nunca atuou** no run de diagnóstico (todos os eventos tinham
objetos diferentes) — não é ela que resolve.

**Validação (comparação exata, run a run, mesma seed):**

| biblioteca | runs comparados com a antiga | resultado |
|---|---|---|
| só com a proteção do RLC (inerte) | always_on 555, dynamic_3_2_0_2 557, static_2_2_0_3 555 | idênticos nas 6 fontes |
| com a correção do buffer | dynamic_3_2_0_2 557 | idêntica nas 6 fontes |
| com a correção do buffer | always_on 555, static_2_2_0_3 555 | em curso (fim ~19:35) |
| run que sempre abortava | static_3_2_0_2 555 | só com a proteção do RLC: aborta de novo em 9,61 s; com a correção do buffer: **completa os 10 s** |

Fontes comparadas (`scripts/compara_runs_ab.py`): estado das células, KPMs por passo,
KPMs por UE e célula, atraso de PDCP por UE, traçados de PDCP downlink e uplink. Controle de
mesma biblioteca: idêntico. **Conclusão até aqui: os runs feitos antes da correção
continuam válidos**; nada precisa ser refeito.

**Linhas de base: 40/40.** O run recuperado foi registrado no manifesto (mesmo comando,
cenário e seed). Static −23,4% de vazão (artigo: −23,5%), Dynamic −24,3% (artigo: −27,6%),
Random −44,2%; energia −15,2%, −15,4% e −28,7%.

**Docstrings** das correções: `lte-rlc-am.h/.cc`, `buffer.h/.cc`, e o módulo do coletor
(`collect_dataset_campaign.py`: limite de 4 workers e a semântica de retomada por conteúdo).

**Erros meus nesta etapa:** (1) hipótese errada do crash, corrigida pela pilha do gdb;
(2) ao liberar uma vaga matei três jobs do Tier M por compartilharem a sessão do coletor
(~2 h de vaga); (3) uma sentinela casou o próprio comando e não disparou as duas últimas
comparações — máquina ociosa das 18:07 às 18:19.

**Em curso:** Tier M com 4 workers na biblioteca final desde 18:20 (20/508 prontos, mais os
que estão entrando). Previsão: Tier M até ~03/12; Tabela I e CMDP até ~05/12.

## 27/11, 15:30 — Máquina parada 14 h 30 por erro da cadeia; coleta religada

**O que aconteceu.** O treino do BEAM terminou às 17:25 (5/5 episódios). A repetição da
linha de base que caiu voltou a cair no mesmo instante (9,6117 s) — é determinística. As
cinco avaliações do BEAM passaram (00:42). Aí a cadeia religou a coleta com
`--workers 4` e o coletor recusou: tinha uma trava no código (`--workers > 3`) que eu não
levantei ao adotar quatro vagas. A cadeia marcou a etapa como concluída mesmo assim, a
montagem do dataset falhou (20 runs) e ela parou às 00:42. Ninguém percebeu até 15:24.

**Correções.** Trava do coletor levantada (máximo 4). A etapa de coleta da cadeia agora
só é dada como concluída quando o número de runs **completos por conteúdo** chega a 97%
do planejado (`scripts/tier_m_progresso.py`), até 4 passadas, e aproveita um coletor já
em execução. Sentinela em segundo plano avisa se a máquina ficar 25 min sem simulação ou
se uma etapa falhar. Coleta religada às 15:25 com 4 workers.

**BEAM (artigo base 2) no cenário corrigido:** depois de 5 episódios de treino, a política
gulosa é **todas as células ligadas** nas 5 seeds de avaliação (99 passos, uma só ação) —
idêntica ao Always-On (1226 W; 965.904 bytes/indicação). Mesmo resultado do cenário
antigo.

**Verificações do cenário corrigido em 27/11:**

- Estado de 85 dimensões, 4 runs auditados pelo caminho do ambiente: 99 indicações, sem
  NaN, tudo em [0,1]. `bsState.txt` coerente com cada política (Always-On 0 transições;
  Random 22–35).
- Por célula NR no Always-On: 18–32 UEs vistos, 99 indicações, KPIs não nulas.
- Fração de pacotes ≤ 300 ms (Always-On, 5 seeds), cálculo independente: 38–51% pela
  média dos intervalos; 55–63% supondo dispersão exponencial dentro do intervalo. Em
  qualquer caso, longe dos 98% da norma.
- Mistura de tráfego no Always-On 555: o grupo UDP oferece 204 dos 222 Mbit/s do
  downlink; cada UE TCP full-buffer recebe ≈0,4 Mbit/s (nominal 20). PDUs recebidos /
  enviados = 0,32; 20,6% dos transport blocks são retransmissões.
- No Random, UEs permanecem associados a células desligadas em ≈56 das 99 indicações; o
  volume transmitido por células "desligadas" chega a 0,9% do run (≤0,08% nas outras).
- RLF: o ambiente conta 569 UEs-indicação contra 575 de um cálculo independente (1%).

**Agente de auditoria:** morreu de novo por limite de uso do plano (03:57), sem relatório;
deixou `audita_runs.json` e `audita_runs_parte2.json`, usados acima.

**Em curso:** reprodução sob gdb do run que cai (termina ~16:45); Tier M com 4 workers
(20/508 prontos às 15:25). Previsão: Tier M até ~03/12; Tabela I e CMDP até ~04–05/12.

## 26/11 — Linhas de base do cenário corrigido prontas; 4 simulações em paralelo

**Campanha de linhas de base (25/11 19:14 → 26/11 11:39, 985,8 min, 3 por vez):** 39/40
ok. As 40 trazem `traffic Model 5` no banner e downlink > 20× o uplink. Um crash:
`static_3_2_0_2_seed555`, aos 9,61 s, asserção `m_data != start.m_data` em
`src/network/model/buffer.cc:835`, na rotina de repasse de dados do RRC do UE
(`lte-ue-rrc.cc` ~1700–1870); os avisos "Fragment too small" aparecem nos 39 runs
válidos também. É instabilidade interna do fork, não da correção; a repetição está
agendada sob gdb (cadeia, etapa B1). No cenário antigo eram 6 crashes em 40.

| política | runs | vazão (bytes/indicação) | energia (W) | Δ vazão | Δ energia | E/thr | RLF méd. / máx. | latência p95 (ms) |
|---|---|---|---|---|---|---|---|---|
| Always-On | 5 | 965.904 ± 87.954 | 1226,4 ± 36,0 | 0 | 0 | 1,000 | 6,62 / 14 | 931 |
| Static | 14 | 725.230 | 1039,1 | −24,9% | −15,3% | 1,128 | 12,11 / 24 | 836 |
| Dynamic | 15 | 731.005 | 1037,6 | −24,3% | −15,4% | 1,118 | 12,46 / 25 | 892 |
| Random | 5 | 538.918 | 873,9 | −44,2% | −28,7% | 1,277 | 18,60 / 48 | 977 |

Conferência com o artigo: queda de vazão de Static −23,5% e Dynamic −27,6% (texto do
artigo) contra −24,9% e −24,3% aqui. Energia não é comparável (o artigo usa outro
modelo). Tabela completa: `ns-o-ran-gym/examples/output/dl_v2/analysis/`.

**SLA derivado do Always-On novo** (`sla_values.json`): μ_AO = 965.904 bytes/indicação
(77,3 Mbit/s); pisos 676.133 / 772.723 / 869.314 (δ = 0,7 / 0,8 / 0,9); outagem aceita
até 8,12 UEs na média e 19 no máximo; atraso p50 395 ms e p98 4,56 s; 45,7% dos pacotes
dentro dos 300 ms da norma. BEAM: quantis medidos em 39 runs (Φ até 2.085.544).

**4 simulações em paralelo** (pedido de 26/11): pico medido de 0,63–1,04 GB por
simulação; 9 GB continuam livres. Reorganizado: a coleta do Tier M (3 workers) começou
às 15:10 em paralelo com o treino do BEAM (1 vaga, sequencial por projeto) — antes ela
só começaria depois do BEAM. `scripts/chain_relanche2.sh` (ativa desde 16:33) espera o
treino do BEAM, refaz a linha de base que caiu e avalia o BEAM na mesma vaga, depois
religa a coleta com 4 workers e segue. Previsão: Tier M até ~03/12; Tabela I e CMDP
até ~04–05/12 (antes: 07–08/12).

**Resquícios do cenário antigo removidos do código em 26/11:** piso padrão de 53.680
bytes em `run_cmdp_lambda_grid.py` (agora sem padrão), textos de ajuda de `train.py`,
limites de RLF fixos (9,8/18) em `summarize_tierM.py` (agora vêm de `sla_values.json`).

**Auditoria independente da implementação corrigida** em andamento por agente
(relatório em `analysis/verificacao_dl/RELATORIO.md`).

**Aberto:** o artigo diz "bit-rate averaging" para os grupos em rajadas; mantivemos a
convenção do repositório dos autores (taxa do aplicativo = valor citado), o que dá média
efetiva de metade.

## Resultado completo da proposta (25/11): tudo ou nada; 2ª etapa da grade disparada

**Fila E concluída em 24/11 18:41: 54/54 avaliações ao vivo** (`cmdp_live.log`),
sem falhas. A máquina ficou ociosa daí até 25/11 ~10:30 (nenhum passo seguinte
estava encadeado).

| multa λ | seed de treino | execuções | Δ vazão (%) | economia (%) | leitura |
|---|---|---|---|---|---|
| 0 | 0 | 5 | −94,8 ± 13,0 | +40,5 ± 4,5 | colapso |
| 0 | 1 | 1 | −100,0 | +42,5 | colapso |
| 0 | 2 | 1 | +24,9 (réplica do Always-On 555) | −0,2 | nunca desliga |
| 0,5 a 10 (5 valores) | 0, 1, 2 | 7 por valor | idêntico ao Always-On | −0,2 | nunca desliga |

Pisos de sensibilidade (τ = 61.349 e 53.680, seed de treino 0, seed 555): λ = 0
colapsa (−99,8%); λ ≥ 0,5 nunca desliga. **Critério pré-registrado H2 (economia
≥ 10% com perda de vazão ≤ 10% e outage dentro do limite, 5 seeds, ≥ 2 seeds de
treino): não cumprido por nenhum λ da grade.** Das 54 execuções, 8 colapsam
(λ = 0: 5 seeds do treinamento 0, a do treinamento 1 e as 2 dos pisos de
sensibilidade), 1 treinamento de λ = 0 nunca desliga (seed 2) e as outras 45
(λ ≥ 0,5) nunca desligam.

**Diagnóstico (offline, `diagnostico_acao_inicial.py`):** a transição acontece
na 1ª decisão do episódio. Nos 506 estados iniciais do dataset, o agente mantém
ligadas, em média, 4,42 células com λ = 0 e 6,6–7,0 com λ ≥ 0,5 (1ª ação = tudo
ligado em 59% e 80–100% dos casos, respectivamente). Como o episódio ao vivo
começa sempre com tudo ligado, o agente com multa mantém tudo ligado e não sai
desse estado. Logo, multas entre 0 e 0,5 não foram testadas — região em que a
1ª ação é intermediária.

**2ª etapa da grade (lançada 25/11 10:30):** λ ∈ {0,01; 0,02; 0,05; 0,1; 0,15;
0,2; 0,3; 0,4} × 3 seeds de treino, piso primário. Treino offline na GPU
(`cmdp_fino_offline.sh` → `training/cmdp_fino/tau69017/`), diagnóstico automático
ao final, e avaliação ao vivo encadeada (`run_cmdp_fino_live.sh`): 8 execuções
com a seed de treino 0, depois 16 com as seeds 1 e 2 (seed de avaliação 555);
24 execuções ≈ 11 h. Logs: `training/chain_tierM_logs/cmdp_fino*.log`. O resumo
`tierM_SUMMARY.md` passa a listar as duas etapas na mesma tabela. Relançar:
`setsid nohup bash examples/output/training/run_cmdp_fino_live.sh >/dev/null 2>&1 &`.

**Ressalvas para o paper:** (1) todos os treinos pararam em 50.000 passos (early
stop no ponto mais cedo) — a sensibilidade sem early stop continua pendente;
(2) a 2ª etapa é um refinamento após ver o resultado da 1ª e deve ser reportado
como tal; (3) com 5 seeds de avaliação, o próprio Always-On varia ±23,8% de vazão
(IC95), o que torna o critério de −10% de vazão ruidoso.

## Tier M concluído; fila encadeada do dataset final (23/11)

**Campanha:** 506/508 runs validados por conteúdo (critério de aceitação ≥ 485).
A campanha encerrou em 18/11; os 2 faltantes não foram identificados (a
contagem por nome planejado falhou porque os runs heurísticos usam o nome com
a tupla, ex. `dynamic_4_2_0_1_seed5000`).

**Dataset final:** `examples/output/real_runs/dataset_tierM_final.npz` —
50.093 transições, 506 episódios (98–99 passos), **as 128 ações presentes**,
ação 127 (tudo ligado) em 15,2% das transições (no dataset de 2.079 eram 33
ações distintas). Calibração quantílica ajustada só nos 456 episódios de
treino (`reward_calibration_tierM_trainonly.npz`, n = 45.143); validação =
50 episódios (`examples/output/dataset_runs/final_split.json`). Split interno
do treino: 45.044 / 5.049 transições.

**Perda de tempo:** a conversão terminou em 20/11 16:41 e nada foi lançado
depois — a máquina ficou ociosa de 20/11 a 23/11. Causa: a conversão foi
lançada desanexada, sem encadeamento, e um processo desanexado não gera
aviso; a promessa de "aviso quando o dataset estiver pronto" não tinha mecanismo
por trás. Correção: as fases seguintes estão em **um único script encadeado**.

**Fila encadeada:** `ns-o-ran-gym/examples/output/training/chain_tierM.sh`
(lançada 23/11 12:05, `setsid nohup`; trava `flock`; retomável — cada fase pula
o que já terminou; log `training/chain_tierM_logs/chain.log`):

| Fase | Conteúdo | Saída |
|---|---|---|
| A | Tabela I do artigo base no dataset do Tier M: 6 agentes × 3 seeds (GPU) | `training/tabela_i_tierM/` |
| B | Avaliação live (ns-3, seed 555) dos 6 agentes, 3 por lote, lançamentos a cada 150 s | `eval/tabela_i_tierM/` |
| C | Grade CMDP: τ ∈ {53.680; 61.349; 69.017} × λ ∈ {0; 0,5; 1; 2; 5; 10} × 3 seeds | `training/cmdp_final/tau*/` |
| D | Resumo automático (caracterização offline + avaliação live) | `training/tierM_SUMMARY.md` |

Fases sequenciais: treino e simulação nunca juntos (regra de memória).
Relançar após uma queda: `setsid nohup bash examples/output/training/chain_tierM.sh >/dev/null 2>&1 &`
(a partir de `ns-o-ran-gym/`).

**Teste curto do CMDP no dataset final** (λ = 2, 2.000 passos, 9 s na GPU):
`violation_rate` do dataset = 0,623 em τ = 53.680, custo médio 0,335 — a
restrição está ativa. Fração de transições abaixo dos três pisos: 62,3% /
69,9% / 76,9%.

**Avaliação live do CMDP — fila E (lançada 23/11 14:03):**
`ns-o-ran-gym/examples/output/training/run_cmdp_live.sh` espera a fila A–D
terminar (mesma trava) e então avalia no ns-3, em ordem de prioridade:
E1 piso primário τ = 69.017, 6 λ, seed de treino 0, seed de avaliação 555 (6);
E2 mesmo, seeds de avaliação 556–559 (24); E3 seeds de treino 1 e 2, seed 555
(12); E4 pisos 61.349 e 53.680, seed de treino 0, seed 555 (12). **54
avaliações ≈ 22 h**, 3 por lote com lançamentos a cada 150 s. Decisão de
desenho: **a grade inteira é avaliada**, não há escolha de λ — cada λ é um
ponto da fronteira, e a regra de seleção offline deixou de ser necessária.
Retomável por conteúdo (bsState ≥ 700 linhas); log
`training/chain_tierM_logs/cmdp_live.log`. Relançar:
`setsid nohup bash examples/output/training/run_cmdp_live.sh >/dev/null 2>&1 &`.

**Correções desta data:** (1) o piso primário é τ = 69.017 (δ = 0,9, o que casa
com o critério de −10% de vazão), como já dizia `sla_grounding.md`; o resumo
rotulava 53.680 como principal e foi corrigido. (2) Limite de outage: nos 5
runs do Always-On, μ + 1σ = 7,59 + 2,50 = **10,09** (o texto registrado dizia
≈ 9,8); o resumo usa o 9,8 registrado por ser mais estrito.

**Primeiras avaliações live da Tabela I (23/11 14:00; seed 555; 3 de 6
agentes; preliminar):** PPO-1 manteve as 7 células ligadas o episódio todo
(réplica do Always-On da seed 555: vazão 93.329, economia −0,2%); PPO-2 e
PPO-3 desligaram a rede inteira e nela ficaram — vazão 180 e 6 bytes/indicação
(−99,8% e −100,0%), economia +42,0% e +42,5%, 0,14 e 0,07 células ligadas,
outage médio 25–26 UEs, latência p95 39,6–47,9 ms. Os três pararam em 50.000
passos (o early stop mais cedo do protocolo do artigo) — rodar sensibilidade
sem early stop antes de atribuir o colapso ao objetivo.

**Ainda não feito:** Fase B do clef (driver `clef_run.py` não existe);
commit do acumulado desde 10/11.

## Queda de energia #4 e race de build corrigida (11/11)

Queda às ~10:36: Tier M estava em 213/508 no disco (48 runs durante a noite —
nenhuma perda acumulada). Retomada com o drill padrão: 13 parciais em voo
limpos, campanha relançada. **Novo bug exposto pelo relançamento** (era latente
desde a queda #1): os 3 workers do pool constroem o `EnergySavingEnv`
simultaneamente e cada um dispara `./ns3 configure`+`build` → corrida de lock
do CMake/ninja → jobs morrem em ~2,4 s (random#62/#70, keep#34, random#43 ×2
no log acumulado). Correções: (1) `collect_run.py` ganha `--skip-build` (o
`NsOranEnv.skip_build` já existia com a semântica exata — "parallel runs must
build once"); (2) o coletor passa `--skip-build` em todos os jobs scripted e
faz um **warm build serial** antes do pool; (3) completude por conteúdo
(bsState ≥ 700) já ativa — revalidou inclusive um run de teste manual de 1
indicação (não contamina o dataset). A campanha em voo segue com os jobs
antigos (construção serial em steady state, sem race); os 5 jobs falhados
serão recuperados num passe de resume pós-campanha. **Re-treino Tabela I
limpo: 18/18 — H3 v2 confirmada (IQL 100% all-ON no dataset auditado)**.
clef Fase A: **GO** — GGUF oficial Q4_K_M + llama.cpp master com joint schema
head nativa; GPU validada em espaço de usuário (miniforge CUDA 13.5,
llama-server `-ngl 16`, 44,4 s/decisão — Fase B-0 no `clef_phase_a.md`).

Registro do fechamento dos braços de comparação (#1 Bordin CCNC 2025, #2 BEAM
NOMS 2026). Plano: `experiment-configs/base_papers_plan.md`; dados 100% ns-3
real, máx. 3 simulações simultâneas, campanhas desanexadas.

## Bloco ξ adicionado ao Tier M (06/11, aprovado pelo usuário)

Verificação linha a linha da Seção V do paper contra a nossa implementação
confirmou 10 ✅ (topologia, ISD, banda, 63 UEs, mobilidade, tráfego, TTT,
baselines 13 dB/2000 m, random por segundo, dataset 10 s/100 ms) e **duas
exceções**: (1) inconsistência textual I2 — o texto original diz "disc centered
in the eNB position", que contradiz o próprio mecanismo ξ (não há região por
gNB para excluir num disco central único); o fork implementa a leitura coerente
(disco de raio ISD por gNB remanescente, `scenario-three.cc:828`); (2) **o
paper treina cada heurística com posicionamento uniforme E não uniforme
(ξ ∈ {1,2,3}) e testa só uniforme — nosso Tier M era 100% uniforme**.

Correção aplicada: `paper_es_use_case_xi{1,2,3}.json` (nBsNoUesAlloc = ξ),
chave `config` por entrada no `collect_dataset_campaign.py`, e
`dataset_plan.json` expandido: **508 runs** (400 uniformes + 108 ξ: keep/random/
random-seconds × 3 ξ × 4 seeds + static/dynamic × 3 tuplas × 3 ξ × 4 seeds),
~50.300 transições (~17% da escala do paper). Campanha reiniciada retomavelmente
(32 runs completos preservados, 3 parciais em voo descartados e re-programados);
3 sims ativas confirmadas. ETA revisado: ~15/11 (Tier M) + ~2 dias do bloco ξ.
Disk: ~118 GB (cabe nos 202 GB livres).

## Estado em 05/11 (manhã)

- **Chain concluído 04/11 03:53** (`chain_logs/chain.log`: "chain concluido").
- **BEAM: FECHADO.** Treino completo com schedule do paper (**1.089 epochs ≥
  1.000**, ε no piso 0,05; `bandit_state.json`) e **5/5 evals greedy ok**
  (`beam_eval_final.log`). Agregação final vs. Always-On (5 seeds, pareado):
  **todas as 7 células com μ_ON > μ_OFF → ação 127 em 100% das indicações →
  ΔE = −0,00% e Δthr = +0,00%** (réplica exata do Always-On, seed a seed).
  **H8 confirmada:** com o reward Eq. 4 do BEAM (sleep_ratio dentro da
  penalidade Θ), o ótimo guloso no cenário 63 UEs é tudo-ON — o BEAM fiel não
  poupa energia aqui, pela estrutura do objetivo, não por sub-treino. Junto
  com a degeneração em BC dos agentes do Bordin (dataset curto), fecha o
  argumento: os dois papers base não codificam poupança de energia no
  objetivo em nosso cenário — o vácuo que o CMDP e o clef+SLA atacam.
- **Bordin: 37/40.** Rerun recuperou os 3 crashes da família IHL/IPv6 (patch
  funcionou); os **3 SIGSEGVs da família TCP/SACK recorreram**
  (`dynamic_4_2_0_1_seed558`, `static_4_2_0_1_seed558`,
  `static_4_2_0_1_seed559` — risco residual documentado, §1.3/1.5 do
  RELATORIO_PLANO_TECNICO). Protocolo definido: capturar com
  `NS3_LAUNCH_PREFIX="gdb -batch -ex run -ex 'bt 60' --args"` ANTES de
  qualquer segundo patch — decisão pendente do usuário (rerun com gdb vs.
  reportar 37/40 com o achado de estabilidade).
- **Tier M: RODANDO** (lançado diretamente 05/11 ~09:20, sem waiter — ver
  abaixo). 3 sims ns-3 ativas confirmadas; manifest
  `dataset_runs/campaign_manifest.jsonl`; log `dataset_runs/campaign.log`.
  ETA ~7 dias (~12/11).

## O que prendeu o waiter do Tier M (lição nova)

O waiter (04/11 18:33) nunca disparou: seu `pgrep -f "chain_base_papers.sh"`
casava **para sempre** contra o wrapper `/bin/bash -c` do próprio comando de
lançamento (ainda vivo, dormindo, com a string no cmdline). Falso positivo
clássico de `pgrep -f` — mesma família da lição do `scenario-three`. Correção:
zumbi + waiter mortos, Tier M lançado diretamente (o chain já havia
concluído). **Regra endurecida:** padrões de `pgrep`/`grep` de processos devem
usar âncora de executável ou o truque `[c]olchetes`, e o checador nunca deve
conter o padrão no próprio cmdline.

## Tier M — orçamento corrigido antes do disparo (04/11)

Dry-run provou que o `run_paper_baselines.py` expande **seeds × tuplas**
(cross product: 2 seeds × 3 tuplas = 6 runs) — o coletor original teria gerado
**225 runs/política (3× o plano)** e misturado lotes de 6 sims com jobs
scripted (~12 simultâneas = OOM). `collect_dataset_campaign.py` reescrito:
(1) **duas fases sequenciais** — fase 1 scripted (250 jobs, pool de 3) só
entra na fase 2 depois de terminar; fase 2 = 6 lotes, **um por vez**, cada um
com 25 seeds × 1 tupla e `--jobs 3`; (2) retomável (scripted pula pastas com
`database.db`; lotes sem `--force`); (3) `--workers > 3` rejeitado pelo
argparse. Dry-run final: **400 runs exatos** (~39.600 transições).

## Concluído (04/11)

**Chain executado (histórico):** `ns-o-ran-gym/examples/output/chain_base_papers.sh` —
lançado 04/11 15:32, concluído 05/11 03:53 (`chain_logs/chain.log`).

| Etapa | Conteúdo | ETA | Log |
|---|---|---|---|
| 1 | Treino BEAM seeds 705–710 (6 episódios, bandit persistente, `--skip-build`) → 1089 epochs ≥ 1000, ε no piso 0,05 | ~6,5 h (termina ~22:00) | `chain_logs/beam_train_cont.log` |
| 2 | 5 evals greedy BEAM (555–559, 3 workers, bandit congelado ≥1000 epochs) | +~2,5 h (~00:30) | `chain_logs/beam_eval_final.log` |
| 3 | Rerun dos 6 crashes Bordin → 40/40 (`run_paper_baselines.py --only … --force`, 3 workers, `--min-free-mb 3000`) | +~3–4 h (~04:00) | `real_runs/rerun_crashes.log` |

Na hora do lançamento: etapa 1 confirmada viva (`beam_run.py --mode train
--episodes 6 --seed 705` + executável ns-3
`build/scratch/ns3.38.rc1-scenario-three-default` a ~99% CPU; MemAvailable
8,5 GiB; nenhuma outra simulação rodando).

## Concluído

- **BEAM treino bloco 1 (03/11):** 5/5 episódios (seeds 700–704, 99 steps cada),
  exit 0, wall 19.448 s. Bandit persistente com 495 epochs de aprendizagem.
- **BEAM evals checkpoint (03/11):** 4/5 seeds (555/556/558/559; seed 557 morreu
  em corrida de `./ns3 configure` entre os 3 workers simultâneos). Preservadas
  em `paper_beam/eval_eps495/`; agregadas vs. Always-On (5 seeds) em
  `paper_beam/RESULTS_intermediate.md` + `results_intermediate_eps495.json`:
  **política greedy = tudo ON (ação 127, `bs_on=7,0`), ΔE = ΔThr = 0,0000% em
  todos os seeds** — com μ_ON > μ_OFF nas 7 células, o ponto fixo guloso do
  reward compartilhado é "tudo ligado" (resultado do protocolo fiel, não bug;
  bandit ε-schedule parcial ≈ 495 epochs).
- **Causa raiz da falha da seed 557 e correção:** três `beam_run.py` iniciados
  juntos rodaram `./ns3 configure` simultaneamente na mesma árvore ns-3
  (traceback `CalledProcessError` no `campaign.log`). Adicionada a flag
  `--skip-build` a `examples/beam_run.py` e `scripts/run_beam_campaign.py`
  (mesmo padrão já usado por `energy_saving.py`/`run_paper_baselines.py`);
  o chain faz um warm build serial antes das etapas.
- **Decisão de fidelidade do schedule (registrada no plano, §2):** o epoch do
  ε-schedule conta epochs de aprendizagem (soma dos counts por célula). As
  evals de 03/11 inflaram o contador (495 → 693) porque `act()` avança `epoch`
  em modo eval e o estado era salvo; o chain corrige o `bandit_state.json`
  (backup `bandit_state.json.epoch693.bak`) antes do treino e depois das evals.
  Código intacto (comportamento documentado em `tests/test_beam_bandit.py`;
  ε não afeta ações greedy).
- **Suíte de testes:** 93 passed
  (`test_es_env_unit.py`, `test_real_data.py`, `test_drl_shapes.py`,
  `test_agent_scripts.py`, `test_beam_bandit.py`).

## Aguarda usuário (não lançar sem aprovação)

- ~~Tier M~~ → **APROVADO e ENFILEIRADO pelo usuário (04/11 18:33)**: ver seção
  "Tier M enfileirado" abaixo.
- Após o Tier M: retreino Tabela I (~40 CPU-h) → avaliações live (~39 h).

## Tier M enfileirado (04/11/2026 18:33)

**Waiter:** `ns-o-ran-gym/examples/output/queue_tier_m.sh` (PID 1288014,
`setsid nohup`, log `dataset_runs/tier_m_queue.log`) — espera o chain atual
terminar (poll de 5 min + janela de confirmação de 10 min + checagem de nenhuma
sim ns-3 ativa) e então **executa** `scripts/collect_dataset_campaign.py
--workers 3` na mesma sessão desanexada (log `dataset_runs/campaign.log`).
Nunca há sims do chain e do Tier M ao mesmo tempo.

**Correção de orçamento aplicada antes do disparo** (dry-run provou o bug): o
`run_paper_baselines.py` expande **seeds × tuplas** (cross product: 2 seeds ×
3 tuplas = 6 runs), então o coletor anterior multiplicaria o plano por 3
(225 runs/política em vez de 75) e ainda misturaria lotes com jobs scripted
(até ~12 sims simultâneas = OOM). `collect_dataset_campaign.py` reescrito:
(1) **duas fases sequenciais** — fase 1 scripted (pool de 3, 250 jobs) só
entra na fase 2 depois de terminar; fase 2 = 6 lotes, **um por vez**, cada um
com 25 seeds × 1 tupla e `--jobs 3`; (2) retomável em ambas as fases (scripted
pula pastas com `database.db`; lotes rodam sem `--force`, o runner pula os
completos); (3) `--workers > 3` é rejeitado pelo argparse (regra de memória).
Dry-run final: **400 runs exatos** (~39.600 transições), 250 scripted + 6 lotes.

**Disk:** ~93 GB brutos (400 × ~233 MB) — 202 GB livres no /mnt/legitbet, cabe.
**ETA:** início após o chain (~04:00 de 05/11) + ~7 dias → ~11–12/11.

## Observações operacionais (lições desta rodada)

- Padrões de `pgrep -f` soltos (ex. `"scenario-three"`) casam o cmdline de
  wrappers alheios e travam a checagem de "máquina livre" — o chain usa padrão
  ancorado no caminho absoluto do executável ns-3.
- Ao editar um script bash em execução, trocar o arquivo por rename atômico
  (`os.replace`): o bash rodando mantém o fd do inode antigo e não é afetado.
- Eval simultânea de 3 workers exige `--skip-build` (CMake configure não é
  concorrência-segura); o build serial acontece uma vez, antes.
