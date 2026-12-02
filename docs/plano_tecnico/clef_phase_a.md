# clef-flash — Fase A (go/no-go da Proposta 2, hipótese H7)

**Data:** 2026-11-10 · **Executor:** agente Fase A (4ª tentativa, sem OOM — ver
`Memória` abaixo) · **Escopo:** validar o caminho de inferência do clef-flash
em estados REAIS (ns-3), medir memória/latência e verificar o suporte ao
*joint schema head*. **Não integra na env** (isso é a Fase B).

## 1. Veredito: **GO** (com uma condição de engenharia para a Fase B)

O caminho GGUF 4-bit + `llama-server` do llama.cpp serve o clef-flash **com o
joint schema head nativamente** (probabilidades exatamente sobre as 128 ações
por forward pass único, sem geração de texto), dentro do teto de memória, e
decide sobre estados reais do datalake. O caminho prescrito originalmente
(llama-cpp-python) **não serve o schema head** — ver §4. A condição para a
Fase B: a integração ao vivo exige offload CUDA (latência CPU ~147 s >
~50 s/indicação do env; ver §6) e o toolkit CUDA completo não está instalado
nesta máquina (ver §7).

## 2. Caminho de quantização (tarefa B)

| Item | Resultado |
|---|---|
| Modelo escolhido | **`ggml-org/Clef-Flash-GGUF` → `Clef-Flash-Q4_K_M.gguf` (6,73 GB)**, conversão oficial do time do llama.cpp (commit de conversão `fb4417d`) |
| Alternativa identificada | `bartowski/Cloudflare_clef-flash-GGUF` Q4_K_M 6,04 GB / IQ4_XS 5,40 GB (não necessário) |
| BF16 local (cache HF) | **INCOMPLETO**: os 4 shards `model-*.safetensors` estão `.incomplete` (6,2 GB de 18,82 GB de `total_size` do `model.safetensors.index.json`) — o download da 3ª tentativa foi interrompido. **Não foi carregado** e não será usado; mantido como referência (`~/.cache/huggingface/hub/models--Cloudflare--clef-flash`) |
| bnb NF4 do BF16 | evitado (proibido — materializa 19 GB) |
| conversão local BF16→GGUF | desnecessária (existe GGUF da comunidade; além disso a conversão exigiria completar o download de ~12,6 GB) |

Arquivo local: `/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/Clef-Flash-Q4_K_M.gguf`.

## 3. Joint schema head — verificação decisiva (tarefas C e F)

**O GGUF da comunidade INCLUI e o runtime EXECUTA a joint head.** Evidências:

1. **Metadados do GGUF** (`gguf.GGUFReader`): `general.architecture = clef`,
   `clef.decision.type = clef`, `clef.decision.block_count = 4`,
   `clef.decision.routing_block_count = 2`, `clef.decision.head_count = 16` —
   idêntico ao `joint_head_config.json` do repositório oficial
   (`layers=4, routing_layers=2, heads=16, width=1024, feedforward=4096`).
2. **Tensores**: o GGUF contém a head convertida 1:1 (`decision.hidden_norm`,
   `decision.proj_memory/question/option_context/option_lexical/global`,
   `dec.blk.{0..3}.*` (2 routing + 4 decoder layers),
   `decision.scorer`, `decision.scales` = prior/joint logit scale + residual gate).
3. **Runtime**: llama.cpp master (commit `7c2653a`, hoje) implementa o clef
   desde o **PR #29831 (merged 2026-10-03)** — modelo `src/models/clef.cpp` +
   endpoint **`POST /v1/systemone`** (`tools/server/server-deision.{h,cpp}`),
   com spans de questão/opção marcados via `llama_batch_ext_set_decision_order`.
   O server logou `decision model type: clef` no load.
4. **Comportamento**: as respostas SystemOne retornam `{"type":"choice",
   "choice":"<bitstring>", "confidence":p, "probabilities":{128 opções}}` —
   softmax da head sobre **exatamente os 128 option_ids** enviados; zero tokens
   gerados (`usage.output_tokens = 0`), como no modelo original.

Limitação documentada upstream: server clef só serve `/v1/systemone`
(não gera texto), *text-only* nesta fase (mmproj de visão existe no repositório
do ggml-org mas não foi carregado — o estado é texto/JSON).

## 4. Caminho de runtime (tarefa A) — o prescrito não funciona

- **llama-cpp-python 0.3.36** (última release PyPI, 2026-10-01) *vendoriza*
  llama.cpp **anterior** ao merge do clef (2026-10-03) e não expõe
  `llama_batch_ext_set_decision_order` nem `/v1/systemone`. **Não é capaz de
  servir o schema head** → o caminho prescrito pela instrução da Fase A está
  inviável para o clef; o runtime correto é o `llama-server` (mesmo runtime
  llama.cpp, com mmap e offload GPU, mas o binário oficial compilado da fonte).
- Build: clone raso em **/tmp/llama-clef** (fora do repo), build CPU
  (`-DGGML_CUDA=OFF`, `cmake --build --target llama-server -j 10`). Instalado
  em `/tmp` (perde no reboot; refazer com `git clone --depth 1` + build ~5 min).
- `.venv-clef` validado: Python 3.11.16, torch 2.15.0 cu124, transformers
  5.22.2, gguf (novo). **O .venv principal não foi tocado.**

## 5. Memória — dentro do teto, sem OOM (4ª tentativa sem incidentes)

Config do server: `-c 6144 -ub 6144 -b 6144 -t 12 -np 1` (o prompt clef
avalia em **1 ubatch único** — todo o prompt de ~5.216 tokens tem de caber em
`--ubatch-size`; contexto mínimo possível com folga).

| Medição | Valor |
|---|---|
| RssAnon steady (pós-load) | **3,0 GB** |
| **RssAnon PICO (inferência)** | **4,17 GB** (buffers de compute +1,1 GB p/ ubatch 6144) |
| RssFile (GGUF via mmap, evictável) | 4,4–5,7 GB |
| VmRSS total (anon + file) | 7,5–8,7 GB (o file-backed não é anon-RSS; o OOM da 3ª tentativa foi **anon** 9,4 GB) |
| Swap | 0 (VmSwap 8 kB) |
| VRAM | **0 MiB** para o clef (build CPU — ver §7); GPU ficou no baseline ~650-713 MiB |
| Incidentes | nenhum: 3 sims ns-3 rodaram e terminaram normalmente durante o sweep (o runner relançou o lote seguinte); ZCode/desktop intactos; `free` nunca chegou a OOM |

Observação de operação: sob pressão de page-cache (`available` caiu de 9 → 1
GiB durante o sweep), o kernel evicta páginas do GGUF e a latência sobe
(~127 s → ~160 s) — trade-off esperado do mmap, sem risco de kill.

## 6. Sanity com estados reais (tarefas D e E)

**Dados**: 10 estados extraídos de
`examples/output/real_runs/always_on_seed555/eb9662d9-…/database.db`
(tabelas `du`, `gnb_cu_cp`, `gnb_cu_up`, `lte_cu_up`, `bsState`; índices de
indicação 10→98, ~1 s → 10 s de sim). Agregação por célula espelha
`es_env.cell_kpis_from_dataframe` com `aggregation="max"` (contadores DU são
cell-wide repetidos por UE — verificado empiricamente: 14×13273 bytes/célula;
fallback para a coluna `.UEID` quando o counter cell-wide é 0). Estado =
JSON compacto: `bs_on`, por célula NR `thr_bytes/prb_pct/sinr_db/rlf/tb/
tb64qam/tb_err/ues` + âncora LTE com
`drbpdcpsdudelaydlcellaveragelatency`. **Nota**: neste fork o datalake
`gnb_cu_up` não tem a coluna de latência PDCP para células NR (só a LTE,
via `lte_cu_up`) — latência NR = null no estado.

**Pergunta**: `choice` com **128 opções** = bitstrings de 7 bits (MSB-first =
célula 8 … LSB = célula 2; `1`=ON, `0`=sleep), cada opção com descrição
"ON {células} | sleep {células}". Braço SLA: mesma pergunta + a sentença
exata *"the network must keep window throughput ≥ 53680 bytes per indication;
do not sleep cells if that would violate it"* (nota: os 10 estados always-on
têm throughput de janela 67k–112k bytes, acima de τ_SLA).

**Latência** (CPU, 12 threads, 3 sims em paralelo): nosla **média 145,5 s /
p95 162,6 s**; sla **média 147,3 s / p95 160,0 s**; min 126,5 s, max 162,6 s
(~5,2k tokens/prompt ⇒ ~36 t/s de prefill efetivo). Pico anon 4,17 GB em todos.

**Ações argmax (10 estados × 2 braços)** — bits MSB→LSB = célula 8→2,
`idx` = índice da ação `Discrete(128)`:

| Estado | nosla bits (idx) | nosla ON/OFF | sla bits (idx) | sla ON/OFF | conf nosla/sla |
|---|---|---|---|---|---|
| t10 | 1000101 (81) | ON 2,4,8 / sleep 3,5,6,7 | 1000101 (81) | ON 2,4,8 / sleep 3,5,6,7 | 0,030 / 0,029 |
| t20 | 1100101 (83) | ON 2,4,7,8 / sleep 3,5,6 | 1100101 (83) | ON 2,4,7,8 / sleep 3,5,6 | 0,018 / 0,020 |
| t30 | **1000111 (113)** | ON 2,3,4,8 / sleep 5,6,7 | **1101110 (59)** | ON 3,4,5,7,8 / sleep 2,6 | 0,015 / 0,019 |
| t39 | 1100101 (83) | ON 2,4,7,8 / sleep 3,5,6 | 1100101 (83) | ON 2,4,7,8 / sleep 3,5,6 | 0,022 / 0,025 |
| t49 | 1100101 (83) | ON 2,4,7,8 / sleep 3,5,6 | 1100101 (83) | ON 2,4,7,8 / sleep 3,5,6 | 0,027 / 0,025 |
| t59 | 0101111 (122) | ON 2,3,4,5,7 / sleep 6,8 | 0101111 (122) | ON 2,3,4,5,7 / sleep 6,8 | 0,016 / 0,018 |
| t69 | 1100111 (115) | ON 2,3,4,7,8 / sleep 5,6 | 1100111 (115) | ON 2,3,4,7,8 / sleep 5,6 | 0,016 / 0,017 |
| t78 | 1100101 (83) | ON 2,4,7,8 / sleep 3,5,6 | 1100101 (83) | ON 2,4,7,8 / sleep 3,5,6 | 0,024 / 0,025 |
| t88 | 1100101 (83) | ON 2,4,7,8 / sleep 3,5,6 | 1100101 (83) | ON 2,4,7,8 / sleep 3,5,6 | 0,020 / 0,020 |
| t98 | 0101111 (122) | ON 2,3,4,5,7 / sleep 6,8 | 0101111 (122) | ON 2,3,4,5,7 / sleep 6,8 | 0,018 / 0,021 |

Leituras:

- **9/10 estados com argmax idêntico entre braços**; única divergência t30,
  onde o braço SLA **manteve mais células ON** (sleep {2,6} vs sleep {5,6,7}) —
  direção consistente com a restrição, mas sinal fraco (diferenças de conf
  ~0,3-0,4 p.p.). Em **10/10 estados** o braço SLA teve **entropia menor** do
  que o nosla (média ~6,57 vs ~6,63 bits; uniforme = 7,0) — a instrução
  estreita consistentemente a distribuição sem mudar o argmax.
- **Zero-shot é fraco/OOD**: top-prob 2,3–3,8%, entropia 6,4–6,7 bits, e o
  argmax repete `1100101` em 5/10 estados por braço — o modelo ranqueia
  opções mas com pouca massa concentrada. Isto é diagnóstico, não falha do
  caminho: o
  *foundation policy* nunca viu KPIs de RAN; a hipótese H7 (QoS já está no
  estado) só pode ser decidida na Fase B com o par nosla/sla em eventos de
  violação de SLA reais.
- Nenhuma ação degenerada (nunca `0000000` nem `1111111`): sem o hack
  "dorme tudo" do F2 nesta amostra.

## 7. Bloqueios e limitações (com evidência)

1. **CUDA não disponível** (Fase B precisará): `nvidia-smi` OK (driver
   595.99.02 / CUDA 13.2, GTX 1660 SUPER 6 GB = sm_75), mas **não há nvcc**
   na máquina. Os wheels PyPI `nvidia-cuda-nvcc-cu12` (12.6–12.9) hoje contêm
   **apenas `ptxas`** (verificado: wheel 12.9.86 = 40 MB, único binário
   `ptxas`) — o toolkit completo exige `apt`/sudo ou runfile de ~4,3 GB, fora
   do escopo/memória desta fase. Estimativa para a Fase B: Q4_K_M 6,73 GB não
   cabe todo em 6 GB de VRAM → offload parcial (`-ngl` ~24-28 de 32) ou o
   IQ4_XS 5,40 GB do bartowski para offload quase total; KV cache pequeno
   (só 8 de 32 camadas são full-attention; ~0,2-0,3 GB p/ ctx 6-8k).
2. **Latência CPU vs cadência do env**: ~147 s/decisão >> ~50 s/indicação do
   ns-3 ao vivo → integração live exige CUDA (prefill estimado 300-600 t/s ⇒
   ~9-17 s/decisão, ainda acima dos 100 ms de sim, mas dentro do wall-clock de
   ~50 s/indicação). Para **avaliação offline** (replay de dataset) a CPU
   funciona como está.
3. `gnb_cu_up` do datalake sem latência PDCP NR (só LTE) — ver §6.
4. Shards BF16 incompletos ocupam 6,2 GB no cache HF (candidato a limpeza —
   decisão do coordenador; não apaguei nada).
5. Build e artifacts ficam fora do repo: `/tmp/llama-clef` (binário,
   perecível em reboot), `/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/` (GGUF
   6,73 GB, `states.json`, `requests/*.json`, `results.json`, `summary.json`,
   scripts `extract_states.py` / `build_requests.py` / `run_probe.py` /
   `analyze_results.py`).

## 8. Próximos passos (Fase B — não executada nesta fase)

1. Toolkit CUDA (apt/sudo ou runfile) + rebuild `-DGGML_CUDA=ON` + `-ngl`
   tunado; medir VRAM/latência no mesmo protocolo.
2. Wire do `systemone` no `EnergySavingEnv`/evaluate (action idx ← bitstring
   LSB=célula 2) e o par nosla/sla em pontos de violação real de SLA
   (estados com throughput de janela < ~τ_SLA), onde a instrução H7 tem de
   se separar.
3. Comparar com os braços CMDP (Proposta 1) no mesmo conjunto de estados.

## Artefatos da Fase A

| Caminho | Conteúdo |
|---|---|
| `/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/Clef-Flash-Q4_K_M.gguf` | GGUF 4-bit (ggml-org, 6,73 GB) |
| `/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/states.json` | 10 estados reais (seed555) |
| `/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/requests/` | 20 bodies `/v1/systemone` (10×nosla/sla) |
| `/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/results.json` | respostas completas (128 probs/decisão) + latência + pico anon |
| `/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/summary.json` | agregado por braço |
| `/tmp/llama-clef/build-cpu/bin/llama-server` | runtime (CPU, suporta clef) |

---

## Fase B-0 — build CUDA do llama.cpp e latência GPU (10/11, pós-sudo negado)

Toolkit CUDA 13.5 instalado em espaço de usuário (miniforge, sem sudo); llama.cpp
master (7c2653a) recompilado com GGML_CUDA=ON, sm_75. Testes com o GGUF oficial
Q4_K_M (6,73 GB) e os requests reais da Fase A:

| config | resultado |
|---|---|
| -ngl 40 | falha: pesos 5,86 GB > VRAM livre (~5,4 GB) |
| -ngl 24 / 20 | falha: buffer de compute não cabe após os pesos |
| **-ngl 16, -c/-b/-ub 6144** | **OK: 5,27-5,34 GB VRAM, latência 44,4-45,3 s/decisão** |

Latência GPU 44,4 s vs. 145,5 s CPU (**3,3×**). Viabilidade live: 99 indicações
× (50 s sim + 44 s política) ≈ **2,6 h/episódio** — viável com o protocolo de
5 seeds (~13 h de parede para o braço). Config oficial da Fase B: `-ngl 16,
-c/-b/-ub 6144, -t 12`. Lições operacionais: `pkill -f` com padrão multi-letra
e colchete CASA o próprio shell ("[l]lama-server" contém "llama-server" a partir
do 4º char) — usar `pkill -9 -x llama-server`; ubatch precisa ser ≥ prompt
(5.718 tokens) e o compute buffer escala com ele (por isso -c 8192 não cabe).
Alternativa futura para offload total: quantização IQ4_XS (5,40 GB, bartowski).
