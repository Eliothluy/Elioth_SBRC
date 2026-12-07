# AGENTS.md

Research workspace implementing the CCNC 2025 paper *Design and Evaluation of Deep
Reinforcement Learning for Energy Saving in Open RAN*.

## Data policy — no synthetic data

**Do not use synthetic data and do not bypass the ns-3 simulation.** Every dataset,
training run, and reported metric must come from real ns-3 simulations launched
through the Gym environment: `examples/collect_run.py` (or `examples/energy_saving.py`)
→ run folder under `examples/output/<uuid>/` → `examples/collect_real_dataset.py
--run-dir ... --output ...` → `examples/ppo_N.py` / `examples/dqn.py --dataset ...
--evaluate --ns3-path ../ns-3-mmwave-oran`. The `--synthetic` script flags,
`nsoran.drl.offline.synthetic_dataset()`, and
`examples/paper_runs/dataset_paper_scale_300k.npz` are pipeline smoke tests only —
never a source of project results. Offline evaluation without `--ns3-path` merely
replays recorded transitions; it does not replace running ns-3. **A 10 s paper
simulation costs roughly 75 min of wall time on this machine in the corrected scenario
(42–45 s per E2 indication of 100 ms; measured on 2026-11-25)** and peaks below 1.1 GB of
memory, so budget for that instead of reaching for synthetic shortcuts. Unit tests with
fake datalakes (`setup_sim=False`) are fine: they test code, not results.

## Scenario direction — the paper's traffic is DOWNLINK (corrected 2026-11-25)

- **`trafficModel=4` is UPLINK.** It was added on 2026-10-28 by copying the
  upstream pattern in which the OnOff *clients* sit on the UEs and send to the
  remote host (`scenario-three.cc`: sinks `sinkHelper*.Install (remoteHost)`,
  sources `clientHelper*.Install (ueNodes.Get (u))`). The paper (§V-A, p. 4) says
  the opposite: *"The user's downlink traffic is a mixture of four heterogeneous
  traffic models."*
- **Validated on 2026-11-25 by three independent routes**, recorded in
  `docs/plano_tecnico/validacao_sentido_trafego.md`: (1) the paper's own text;
  (2) the simulator source; (3) the binary itself run with application-level
  logging — with case 4 the senders are UE nodes and the only destination is the
  remote host `1.0.0.2`; with case 5 the only sender is node 2 (remote host) and
  the destinations are UE addresses. A fourth check: the paper's Fig. 3(a) puts
  Always-On throughput at 12–30 Mbit/s; the corrected scenario gives 61–86 Mbit/s
  (same order), the uplink one gave 6–7 Mbit/s of TCP feedback.
- **`trafficModel=5` is the paper scenario**: the same four sources and rates
  installed on the remote host, sending to sinks on the UEs. Every
  `paper_es_use_case*.json` uses 5. Case 4 is kept only so the validation above
  can be reproduced — never select it for a paper result.
- **Simulator abort of 2026-11-27, fixed (`Buffer::AddAtEnd`).** The paper-scenario
  run `static_3_2_0_2_seed555` aborted deterministically at t = 9.611724998 s with
  `NS_ASSERT failed, cond="m_data != start.m_data"` (`buffer.cc:835`). The gdb
  backtrace — the first hypothesis blamed `LteUeRrc::CopyRlcBuffers` and was wrong —
  ends in the receiving side of the UE's RLC AM: `LteRlcAm::DoReceivePdu`
  (`lte-rlc-am.cc`, the `front()->AddAtEnd(*itSeg)` of the segment reassembly),
  reached from `MmWaveUeMac::DoReceivePhyPdu`. In this fork a fragment keeps a
  handle on its parent's bytes (`Buffer::CreateFragment`, and `Packet::Copy` is
  shallow), and the UE MAC builds every RLC PDU of a transport block with
  `p->CreateFragment()`, so two distinct packets can share one storage; appending
  one to the other then wrote the storage onto itself. `Buffer::AddAtEnd(const
  Buffer&)` now copies the source first when both address the same storage and
  says so on stderr (`Buffer::AddAtEnd: source and destination share one storage`).
  A self-append guard left in `LteRlcAm::DoReceivePdu` never fired in the
  diagnostic run (every event had a different object) — it is not what cures the
  abort. Doc blocks above both definitions tell the whole story.
  **Validation:** the run that always aborted completes the 10 s scenario; runs
  that had completed with the previous library were rerun with the fix and every
  KPM source came out identical (`scripts/compara_runs_ab.py`: cell state,
  per-step KPMs, per-UE and per-cell KPMs, PDCP delay, DL/UL PDCP traces) —
  always_on 555, dynamic_3_2_0_2 557 and static_2_2_0_3 555 with the RLC guard
  alone, dynamic_3_2_0_2 557 with the full fix, the last two with the full fix
  recorded in `examples/output/dl_v2/ab_fix2b/`. The same-library control is exact
  too. So runs made before the fix stay valid. The successful rerun is registered
  in `baselines/manifest.json` as the 40th baseline (same command, scenario and
  seed); the three aborted attempts are in `baselines/_abortados/`.
- **The uplink-campaign simulations were deleted on 2026-11-25** (124.8 GB), as
  instructed: baseline campaign, Tier M dataset and runs, Table I and CMDP
  trainings and evaluations, BEAM runs. All numbers quoted in older documents
  (pitch, deck, video, plans, `analysis/*.csv|md`) come from those deleted runs
  and are **not evidence about the paper** — they must not be reported as the
  base paper's results, as measurements of F1–F3, or as tests of H2/H7. Only
  `ns-o-ran-gym/examples/output/_registro_cenario_ul/` remains (campaign
  scripts, manifests, logs; no performance data).
- **Everything of the corrected scenario lives in
  `ns-o-ran-gym/examples/output/dl_v2/`**: `baselines/` (40 runs),
  `paper_beam/`, `dataset_runs/` (Tier M), `dataset_tierM_final.npz`,
  `sla_values.json`, `beam_quantiles.json`, `training/`, `eval/`, `logs/`.
  Never write corrected-scenario results anywhere else, and never mix them with
  the `_registro_cenario_ul/` record.
- **Relaunch chain (4 simulation slots, user decision of 2026-11-26):
  `ns-o-ran-gym/scripts/chain_relanche2.sh`** (detached, resumable; `logs/<step>.ok`
  marks finished steps). Its predecessor `chain_relanche.sh` ran the baselines
  campaign, the SLA/BEAM derivation and started the BEAM training; the current script
  waits for that training (1 slot, sequential by design — one persistent bandit), and
  meanwhile the Tier M collection runs in the other 3 slots
  (`collect_dataset_campaign.py --workers 3`, PID in `dataset_runs.pid`). It then
  redoes the crashed baseline under gdb, runs the 5 BEAM evaluations (1 slot),
  restarts the collection with 4 workers plus a second pass for runs that crash,
  builds the dataset, trains and evaluates Table I (18 trainings, 42 live runs) and
  the CMDP grid (69 trainings, 81 live runs; 4 live runs at a time), and writes the
  summary (`scripts/summarize_tierM.py`). A run folder's direction can be checked from its
  traces: in a case-4 run `UlE2PdcpStats*.txt` carries far more bytes than
  `DlE2PdcpStats*.txt`; in a case-5 run it is the reverse, and the ns-3 banner in
  `stderr` reads `traffic Model 5`.
- **Tier M outcome (2026-12-06).** The collection ended with **496 of 508 runs**
  (97.6%; the chain's gate is 97%), 49,104 transitions in
  `dataset_tierM_final.npz` (85 features) and `dataset_tierM_compact70.npz`, split
  447 train / 49 validation episodes (`final_split.json`), reward and state
  calibration fitted on the training half only. The other 12 runs abort
  deterministically in ns-3 at the same simulated instant on every retry, all under
  sleep policies (evidence for F3, and a selection effect to report): 10 in the TCP
  SACK scoreboard of `src/internet/model/tcp-tx-buffer.cc` (`NS_ASSERT` at line 824
  `!(*item_it)->m_lost`, at line 877 `(*(m_sentList.begin()))->m_sacked == false`,
  and the counter checks `m_sackedOut + m_lostOut <= m_sentSize` / `m_sentSize >=
  m_sackedOut + m_lostOut`), 2 in `EpcX2::DoSendHandoverRequest` (`epc-x2.cc:1273`,
  "Missing infos for targetCellId = 1", 4 ms after the controller turns a cell ON).
  They are seeds 2033, 3003, 3032, 3037, 3075, 4007, 4031, 4032, 5031, 5100, 5104
  and 5111. None is the fixed `Buffer::AddAtEnd` abort.
- **Checkpoints are the 10,000-step ones in all 87 trainings.** The protocol's
  minimum (10,000 steps) is also the first validation point, and the validation loss
  only rises afterwards, so every training early-stopped at 50,000 steps with its
  first checkpoint selected. For offline gradient steps on 44k transitions that is
  already past the optimum (PPO-2 seed 0: validation loss 1.93 at 2,000 steps vs
  4.57 at 10,000). It changes individual actions, not the aggregate policy: the
  1,000-step and 10,000-step PPO-2 models pick the same action on 81.5% of 4,000
  real states (79.1% for DQN, 3,000 vs 10,000 steps) and both track the dataset's
  action distribution (all-ON 14–18% vs 15%; ≈4.4–4.6 cells ON). Diagnostic runs
  are in `examples/output/dl_v2/training/_diagnostico_grade_fina/`. Say so when
  the base-paper agents are described.

## Layout and repository boundaries

- **The root is a git repository** (`main`, remote `Eliothluy/Elioth_SBRC`) that
  also tracks the subproject files as plain files, while `ns-3-mmwave-oran/`,
  `ns-o-ran-gym/`, and `oran-e2sim/` are three independent nested git repos
  (branches `master`, `main`, `develop`) with their own history and remotes. A
  change inside a subproject therefore lives in two places: commit it in the
  subproject, and commit the root separately when asked.
- `ns-3-mmwave-oran/` — vendored ns-3.38 + mmWave/ns-O-RAN fork. Paper work lives in
  `scratch/scenario-three.cc`, `src/mmwave/helper/energy-heuristic.*`, and the LTE RRC
  handover guards. Local changes to `ns3`, `lte-enb-rrc.*`, and `sta-wifi-mac.h` are
  intentional; do not revert them.
- `ns-o-ran-gym/` — Python side. Two top-level packages under `src/`: `nsoran`
  (base env, datalake, DRL) and `environments` (Gym envs). **There is no
  `nsoran.environments` package**, despite what two legacy tests import.
- `oran-e2sim/` — upstream OSC E2 simulator fork. Not exercised by the Python tests;
  only touch it for E2-interface work.
- Paper sources at the root: the original PDF `Design and Evaluation of Deep
  Reinforcement\nLearning for Energy Saving in Open RAN.pdf` (arXiv:2410.14021,
  accepted at IEEE CCNC 2025 — **the filename contains a literal newline** between
  "Reinforcement" and "Learning", so escape it in shell commands),
  `Tradução_Desing ad evaluetion.md` (full Portuguese translation of the paper;
  the filename has spaces and a typo, so quote it), and `PAPER_IMPLEMENTATION.md`
  (Portuguese integration spec for this fork, organized as "Frentes" A–D:
  ns-3/ns-O-RAN, Gymnasium env, DRL, data/evaluation).
  `ns-o-ran-gym/examples/paper_runs/README.md` documents generated results and their
  caveats; it is not a source of truth.

## Paper sources and key numbers

Primary sources, in order of authority: the root PDF (arXiv:2410.14021, CCNC 2025),
`Tradução_Desing ad evaluetion.md` (Portuguese translation; its section structure mirrors
the paper; §V is around line 106), and
`PAPER_IMPLEMENTATION.md` (integration spec; it predates the direction fix and still
names `trafficModel=4` — see "Scenario direction"). Key numbers for quick reference:

- Problem: an energy-saving xApp turns the RF front-ends of NR cells ON/OFF (sleep
  mode 1, 71 µs wake-up; RF equipment ≈ 65% of BS power draw).
- State: 85 KPMs = 12 KPIs per cell × 7 NR cells + 1 global `bs_on` (number of active
  BSs). The 12 per-cell KPIs include throughput/energy ratio, RLF count and %
  (SINR < −5 dB), scheduled PRB count and %, 64-QAM transport blocks and MAC PDUs,
  PHY-layer bytes, and activation cost δ_i = 0.9^(0.01·T_Di) with T_Di in ms.
- Reward (Eq. 2): `w1·ρ − w2·γ − w3·ς − w4·δ − w2·B_sON`, Σ W_j = 1, each component
  quantile-normalized (uniform or normal).
- Table I agents (w1/w2/w3/w4 — normalization): PPO-1 0.51/0.19/0.20/0.10 — Normal;
  DQN 0.40/0.40/0.10/0.10 — Uniform; PPO-2 0.40/0.40/0.10/0.10 — Uniform;
  PPO-3 0.20/0.40/0.20/0.20 — Uniform; PPO-4 0.40/0.32/0.18/0.10 — Uniform;
  PPO-5 0.45/0.20/0.25/0.10 — Normal.
- Training is offline (as the O-RAN spec recommends): a dataset from ~3,000
  simulations / >300,000 data points. PPO via Stable-Baselines3 (batch 256,
  ent_coef 0.001–0.003, up to 1,200,000 timesteps, 100-step episodes, early stop
  after 4 evaluations without improvement, minimum 10,000 steps). DQN is REM-DQN
  with CQL (1-D CNN encoder + dense [512, 512, 256]).
- Scenario: NSA architecture, central LTE eNB with a co-located gNB plus 6 more gNBs
  1,700 m from the center (7 controlled NR cells, IDs 2–8; the translation text says
  "sete gNBs adicionais", a minor internal inconsistency — the paper's N=7 counts the
  NR cells). 3GPP UMi Street-Canyon, FR1 850 MHz, 20 MHz bandwidth, 9 UEs per
  BS = 63 UEs, random-walk mobility at 2–4 m/s, simTime 10 s, E2 indication
  periodicity 100 ms. Traffic mix (§V: **downlink** traffic): 25% TCP full-buffer
  (20 Mbps), 25% UDP bursty (~20 Mbps), 50% TCP bursty (half 750 kb/s, half 150 kb/s).
- Baselines: Always On; Random (uniform number of BSs off every 1 s); Static and
  Dynamic from [3] with tuples (N_On,P1, N_On,P2, N_Off) = (4,2,1), (3,2,2), (2,2,3),
  target SINR 13 dB, radius 2000 m, dynamic-TTT handover.
- Key results (500 evaluation points per agent/baseline): PPO-2 saves 24.2% energy vs
  Always On at −52.3% throughput; Static/Dynamic save +0.7%/+4.3% at −23.5%/−27.6%
  throughput; PPO-1 dominates the Static/Dynamic baselines (+1.2%/+4.8% energy,
  +7.2%/+3.1% throughput, max 2 UEs in RLF); DQN max 1 UE in RLF; PPO-4/PPO-5 save
  19.3%/13.6% at −46.2%/−34% throughput.

## Python commands

`python` is not on `PATH`. Run everything from `ns-o-ran-gym/` with the checked-in venv:

```bash
cd ns-o-ran-gym
.venv/bin/python -m pytest -q \
  tests/test_es_env_unit.py tests/test_real_data.py \
  tests/test_drl_shapes.py tests/test_agent_scripts.py   # 63 tests, ~2.5 s
.venv/bin/python -m pytest tests/test_drl_shapes.py -q -k rem   # single area
.venv/bin/python -m compileall src
```

- Full `pytest` currently fails collection: `tests/test_check_env.py` and
  `tests/test_time_ts.py` import the stale `nsoran.environments.ts_env` and hardcode
  `/workspace/...`. Use the four files above unless you are fixing those tests.
- `test_es_env_unit.py` uses fake datalakes (`setup_sim=False`); `test_real_data.py`
  builds fake run dirs. Neither needs ns-3. Live-env tests do.
- DRL smoke test (synthetic data, no ns-3; **pipeline check only, never a source of
  results** — see the Data policy above):

```bash
.venv/bin/python examples/ppo_1.py --synthetic 1000 --total-timesteps 256
.venv/bin/python examples/dqn.py   --synthetic 1000 --total-timesteps 256
```

- Real offline workflow: `examples/energy_saving.py` → a run folder under
  `examples/output/<uuid>/` → `examples/collect_real_dataset.py --run-dir ... --output ...`
  → `examples/ppo_N.py --dataset ... --evaluate --ns3-path ../ns-3-mmwave-oran` (or
  `examples/dqn.py`).
- Optional DRL deps (`torch`, `stable-baselines3`, `matplotlib`) are already installed
  in `.venv`; install extras with `pip install -e '.[drl]'` only if needed.

## ns-3 commands

```bash
cd ns-3-mmwave-oran
./ns3 build          # CMake wrapper, not waf
./ns3 run "scratch/scenario-three --configuration=3 --trafficModel=5 \
  --positionAllocator=2 --ues=9 --simTime=10 \
  --indicationPeriodicity=0.1 --heuristicType=3 --e2nrEnabled=1"
```

- Do **not** pass `--nBsNoUesAlloc` for the *test* scenario: it excludes gNBs from the
  UE positioning, while the paper evaluates with uniform positioning (9 UEs on each of
  the 7 gNBs). `paper_es_use_case.json` therefore leaves it out. **For the training
  dataset it is required**: the paper (§V-C) trains each heuristic variant on BOTH
  uniform and non-uniform positioning (ξ = `nBsNoUesAlloc` ∈ {1,2,3}) — the
  `paper_es_use_case_xi{1,2,3}.json` variants exist for that. Note: the paper text
  says the uniform disc is "centered in the eNB position", which contradicts its own
  ξ mechanism (there is no per-gNB region to exclude in a single central disc); the
  fork implements the coherent reading — a disc of radius ISD around each remaining
  gNB, UEs split evenly (documented at `scenario-three.cc:828`).

- The default profile is built (`build/`, not `build/optimized/`).
  `EnergySavingEnv(..., optimized=True)` expects `build/optimized/`; keep
  `optimized=False` for the default build.
- A 10 s paper simulation takes 68–73 min of wall time in the corrected scenario (measured
  on the 40-run baseline campaign, 26/11); use short runs for smoke checks.
- **`--e2nrEnabled=1` is mandatory for the paper scenario.** Without it ns-3 only
  writes the E2 KPM files of the LTE eNB (cell 1): the seven NR cells (2..8) produce
  no `cu-*-cell-*.txt` / `du-cell-*.txt` and every per-cell KPI of the 85-dimensional
  state stays at zero. `paper_es_use_case.json` now sets `e2nrEnabled`,
  `e2lteEnabled`, `enableE2FileLogging`, `e2du`, `e2cuUp` and `e2cuCp` explicitly.
- The ns-3 control handshake is: ns-3 posts `/sem_metrics_<uuid>` and then *blocks* on
  `/sem_control_<uuid>`; Python acquires the metrics semaphore, appends the action to
  `es_actions_for_ns3.csv` and releases the control semaphore; ns-3 then reads and
  truncates the file. A Python-side timeout that is shorter than the time ns-3 needs
  for one indication therefore truncates the episode — see the timeouts below.
- Running `./ns3 run` directly writes many trace files into the current working
  directory. Run it from a scratch/output directory if you want clean artifacts.

## Paper contract (shared by ns-3 and the Gym env)

- Controlled cells are `[2..8]` (cell 1 is the LTE eNB). Actions are `Discrete(128)`:
  bit `i` (LSB = cell 2) is 1 for ON, 0 for OFF.
- Observation is `Box(0, 1, shape=(85,))`: 12 KPIs × 7 cells + global `bs_on`.
- The external control file is `es_actions_for_ns3.csv` with header
  `timestamp,cellId,hoAllowed`; `hoAllowed=1` means ON. `bsState.txt` records the real
  RF state as `Timestamp UNIX Id State`.
- Paper scenario config: `src/environments/scenario_configurations/paper_es_use_case.json`.
  `examples/energy_saving.py` defaults to the legacy `es_use_case.json`; pass `--config`
  for paper runs.
- Table I agents and reward weights live in `src/nsoran/drl/config.py` (`PAPER_AGENTS`);
  `nsoran.drl` lazy-imports optional deps, so `--help` works without torch/SB3.
- Evaluation without `--ns3-path` replays the offline dataset and does not let actions
  affect transitions. Do not present those metrics as policy performance.
- `examples/paper_runs/dataset_paper_scale_300k.npz` is **synthetic**; its results
  validate pipeline/scale, not the paper. Real-run artifacts of the corrected scenario
  are in `examples/output/dl_v2/`.

## The research problem (the paper's central claim — lead with this everywhere)

> *Validity note (2026-11-25): the real-run evidence for F1–F3 below was collected
> with `trafficModel=4` (uplink — see "Scenario direction") and then deleted. The
> critique of the base papers' own published numbers stands; our simulated
> measurements are being redone on the corrected scenario.*

**Problem.** State-of-the-art O-RAN cell-sleep control (Bordin CCNC 2025; BEAM
NOMS 2026) formulates energy saving as scalar **reward maximization where QoS
appears only as weighted penalty terms — never as a constraint**. Proved on
real ns-3 runs, this produces three failures:

- **F1 — illusory savings.** Reported "energy savings" are undelivered traffic:
  E/thr worsens in 100% of baselines (Random = 1.98× Joules/bit); every energy
  point costs 1.6–2.9 throughput points (no point, real or published, beats the
  1:1 diagonal).
- **F2 — degenerate optimum (structural reward hacking).** The worst policy —
  Random, −59% throughput, RLF max 48 — is the mathematical optimum of Eq. (2)
  in 5/6 published weight sets, because the dominant term (`bs_on`, 40–89.7% of
  negative mass) is a *state* variable, not performance. BEAM's opposite
  structure yields the mirrored symptom: with the faithful full ε-schedule the
  greedy optimum learned is **never sleep** (all-ON, exact Always-On replica) —
  zero savings.
- **F3 — no service guarantee.** No formulation answers the operator's
  operational question; QoS is evaluation-only, and unrestricted sleep
  destabilized the ns-3 protocol stack itself (6/40 crashed runs, 100% in
  sleep policies).

**Research question.** *How much energy can be saved **without violating an
explicit service floor** (throughput ≥ τ_SLA, RLF ≤ κ, p95 latency ≤ bound) —
and how to train that **offline**, on real data, so the constraint holds **by
construction** rather than by weight luck?*

**Our thesis.** Reformulate as a **CMDP** — the constraint lives in the
*objective* (Lagrangian grid λ drawing the energy×QoS frontier) over genuine
offline RL — and prove with the zero-shot foundation-policy probe
(clef-flash ± SLA in the prompt) that **the QoS information is already in the
state; what was missing was the objective**. Diagnosis (F1–F3, audit D1–D4,
SLA-floored Pareto) + solution = one unified paper.

## Our proposals and comparison baselines (the paper's contribution)

The article's contribution is a triangle: two reimplemented base papers vs our
two proposals, everything on real ns-3 runs, results in **isolated folders**.

> *Historical section. Every number below (κ, τ_SLA, the λ-grid outcomes, the Tabela-I
> evaluation, the baseline campaign) came from `trafficModel=4` runs that were deleted
> on 2026-11-25; the folders named here no longer exist. The design (Frentes, flags,
> scripts) is still valid and is being re-run under `examples/output/dl_v2/` by
> `scripts/chain_relanche.sh` (superseded by `scripts/chain_relanche2.sh`). Read "Scenario
> direction" and "SLA grounding" first.*

**Base papers under comparison (result folders):**

- **#1 Bordin et al., CCNC 2025** (DOI 10.1109/CCNC54725.2025.10976108) — DRL
  offline with Eq. (2) → `examples/output/paper_bordin/` (symlinks to the 34/40
  baseline campaign, Tabela-I trainings seed 0 with measured CPU cost, and the
  seed-555 live evals; see `docs/plano_tecnico/eval_tabela_i_s0_resultado.md` —
  with the 2,079-transition dataset all six agents degenerate into behavior
  cloning / always-ON, which is why the Tier M dataset campaign is a hard
  prerequisite for any agent claim).
- **#2 BEAM, NOMS 2026** (DOI 10.1109/NOMS69089.2026.11668143) — multi-agent
  two-armed bandits. Faithfully reimplemented in `src/nsoran/drl/beam.py`
  (incremental mean update 1/n, decaying ε-greedy 1→0.05 over 1000 epochs,
  reward Eq. 4 with weights 0.51/0.19/0.20/0.10 — identical to Table I PPO-1,
  so only the learner differs from base #1). Driver `examples/beam_run.py`;
  campaign `scripts/run_beam_campaign.py` (persistent `bandit_state.json`:
  sequential training episodes, then greedy frozen evaluation on 5 seeds) →
  `examples/output/paper_beam/`. Documented adaptations (scenario 63 UEs/10 s,
  Θ scaled by 1/2, quantile normalization from `reward_calibration_d1d3`):
  `experiment-configs/base_papers_plan.md` §BEAM-A.

**Proposal 1 — CMDP (DRL + SLA in the objective), hypothesis H2.** Constrained
offline RL: Lagrangian grid λ ∈ {0; 0.5; 1; 2; 5; 10} with frozen dual
(`--qos-lambda-lr 0`, λ_max 10, τ_SLA 53,680 bytes/indication) on top of the
IQL agents; design audited adversarially in `docs/plano_tecnico/cmdp_design.md`
(Rev. 1, adjustments A1–A5 — the naive 1:1 dual diverges offline:
c̄_D 0.0757 > δ 0.05 saturates λ at ~388k steps). Implemented behind flags:
`--cmdp-mode/--qos-*` in the agent wrappers; grid runner
`scripts/run_cmdp_lambda_grid.py`; acceptance: ΔE ≥ +10% with ΔThr ≥ −10% and
outage ≤ κ_rel ≈ μ_AO+1σ (≈ 9,8 UEs — **κ=2 absolute is infeasible**, the
Always-On reference itself averages 7,59/max 18; auditoria A6) — otherwise the
deliverable is the infeasibility frontier. Open gap: `constraint_mode=barrier`
(soft SLA gate, Eq. 5.1′) is designed but not wired into training yet.

**Proposal 2 — clef-flash (foundation policy zero-shot with SLA in the
prompt), hypothesis H7.** `Cloudflare/clef-flash` (HF, Apache-2.0): decision
model (Qwen3.5-9B fine-tune) that maps a JSON state + typed question schema to
probabilities over all options in one pass — a `choice` question with the 128
actions is literally our `Discrete(128)`. Two arms, no training, **does not
depend on Tier M**: `nosla` (zero-shot) and `sla` (same prompt plus the SLA
instruction); acceptance: the `sla` arm stays in the viable region
(ΔThr ≥ −10%) — evidence that the QoS information is in the state and what was
missing was the objective. Runs in a **dedicated venv** (`.venv-clef`), 4-bit
quantized to fit the GTX 1660 (6 GB); fallback if the joint-schema head does
not survive quantization: Qwen3.5-9B base with the same protocol. Plan:
`experiment-configs/proposals_plan.md`.

**Campaign rules (hard-learned):** at most **4 concurrent ns-3 simulations** with
the ZCode client active (user decision of 26/11/2026). In the corrected scenario a
simulation peaks at 0.63–1.04 GB, measured with `/usr/bin/time -v`, so four leave
~9 GB free on the 15 GB machine. The old limit of 3 came from an OOM at 6 workers on
29/10, when each simulation of the uplink scenario grew to ~2.3 GB — do not raise
the limit on the basis of the old figures, measure again first, and keep the
`--min-free-mb` guard of the runners. Never start two campaign runners on the same
output folder. Long campaigns run via detached `setsid`/`nohup` runners so they
survive client crashes; when stopping one, kill it by the PID of an exact
`ps` match (a `pgrep -f` pattern matches your own shell) and remember that its
`sleep` child keeps the `flock` for up to two minutes. A sentinel that polls
`ps | grep <text>` never fires when <text> is part of its own command line
(that cost another idle hour on 27/11): match an anchored regex such as
`'^\.venv/bin/python scripts/x\.py'`. The jobs of the Tier M collector share its
session, so `pkill -s <sid>` kills all of them: to free one slot, kill the PID
tree of that one job. **The campaign is kept alive by
`ns-o-ran-gym/scripts/zelador.sh`**, run by the user's crontab every 10 minutes and
4 minutes after boot (installed on 2026-11-30, after two reboots on 28/11 left the
machine idle for ~49 h). It relaunches the Tier M collector (4 workers) and
`chain_relanche2.sh` whenever they are dead, unless `examples/output/dl_v2/PAUSAR`
exists (deliberate stop), or the chain logged `fim`, or it logged `cadeia parada`
(a failed step: a human decides). Detached runners and in-session sentinels die with
the machine; the zelador is the only mechanism that survives a reboot. To stop the
campaign on purpose: `touch examples/output/dl_v2/PAUSAR`, then kill the chain and
the collector's session. To resume: delete the file and run `bash scripts/zelador.sh`
(or wait up to 10 minutes). The crontab sets the PATH because the collector's warm
build needs `cmake`/`ninja` from `~/.local/bin`. Results are aggregated only
by `examples/compare_runs.py` (model D1 watts + PDCP latency p95 in ms —
`DRB.PdcpSduDelayDl` from `cu-up-cell-*.txt`, 6,237 samples per complete run).
**A step is done only when its outputs are there by content, never because a
command said 0.** On 06/12 `scripts/relanche_avalia.sh` redirected each
evaluation's output into a folder that did not exist: the redirection failed, the
command never ran, and `say "... exit=$?"` printed 0 because `$?` was the status
of the `$(basename ...)` substitution next to it. The chain discarded that
script's stderr, printed `(0 na seed 555)` and still marked the step done: 123
live evaluations "finished" in 7 minutes and the machine idled for ~45 h. Save
the status in a variable (`rc=$?`) before any command substitution, create the
directories you redirect into, keep the runner's stderr in a log, and count
finished work the way the collection does (`bsState.txt` with ≥ 700 lines).
Live evaluations keep 4 slots busy with a pool rather than waiting for a lot.
The same day the zelador relaunched the finished chain 122 times because it
looked for `: fim` while the chain logs `] fim`.


### The example scripts (`ns-o-ran-gym/examples/`)

| Script | Purpose |
|---|---|
| `energy_saving.py` | canonical environment driver (keeps the current ON/OFF state) |
| `collect_run.py` | drives the live paper scenario with a scripted policy (`keep`, `random`, `random-seconds`) and leaves the run folder behind — the entry point for real data collection |
| `collect_real_dataset.py` | converts one or more ns-3 run folders into the offline `.npz` dataset (`--run-dir` / `--runs-dir`, `--agent` for the Table I reward weights) |
| `compare_runs.py` | aggregates real runs into the paper's metrics (throughput, energy, RLF, activation cost) and the energy-saving / throughput delta with respect to a reference run (`--window N` compares over the same number of indications) |
| `fit_reward_calibration.py` | fits the reward-component calibration (the quantiles of Eq. 2) on the raw KPIs of real runs, so the reward is not compressed into the generic fallback ranges |
| `_agent_cli.py` | shared CLI used by `ppo_1.py`..`ppo_5.py` and `dqn.py` (train offline → evaluate live) |
| `ppo_1.py`..`ppo_5.py`, `dqn.py` | one thin wrapper per Table I agent |

### `examples/energy_saving.py` — the canonical example

`examples/energy_saving.py` is the reference driver for the DRL side. It is an
environment driver, not training: after `reset()`, each step re-applies the current
ON/OFF state (`env.bs_states_list()`) — replace that call with a policy's predict to
train/evaluate. CLI flags and defaults:

| Flag | Default | Note |
|---|---|---|
| `--config` | `/mnt/legitbet/elioth_sbrc/ns-o-ran-gym/src/environments/scenario_configurations/es_use_case.json` | hardcoded at `energy_saving.py:10` |
| `--output_folder` | `output` | run dirs land in `output/<uuid>/` relative to cwd |
| `--ns3_path` | `/mnt/legitbet/elioth_sbrc/ns-3-mmwave-oran/` | hardcoded at `energy_saving.py:14` |
| `--num_steps` | `1000` | step-loop bound |
| `--optimized` | off (`store_true`) | expects `build/optimized/` |

It constructs `EnergySavingEnv(ns3_path, scenario_configuration, output_folder,
optimized)` and nothing else; every other knob comes from the constructor defaults.

### `src/environments/es_env.py` — where the parameters live

`EnergySavingEnv(ns3_path, scenario_configuration, output_folder, optimized,
do_heuristic=True, *, reward_weights=None, w1..w4=None, normalization="uniform",
calibration_file=None, state_calibration_file=None, p_tx=1.0, prb_total=139.0,
rlf_sinr_threshold=-5.0, es_decay=0.9, es_time_factor=0.01,
du_aggregation="max", step_timeout=300.0, reset_timeout=300.0, setup_sim=True)`.

- Default reward is Table I PPO-1 (`w1..w4 = 0.51/0.19/0.20/0.10`); per-component
  quantile normalization via `normalization="uniform"|"normal"`, with optional
  `calibration_file` (RewardNormalizer) and `state_calibration_file`
  (MinMaxNormalizer).
- Per-cell energy proxy `TB.TotNbrDl.1 * p_tx`; PRB % divides by `prb_total` (139);
  activation cost = `es_decay ** (es_time_factor * T_on_ms)`.
- Hardcoded in the `super()` call: `scenario="scenario-three"`,
  `control_file="es_actions_for_ns3.csv"`, `log_file="EsActions.txt"`.
- `step_timeout` (300 s) bounds the semaphore wait in `step()`; on expiry the step
  returns `truncated=True` with `info["timeout"]`. `reset_timeout` (300 s) bounds the
  wait for the *first* indication in `reset()`. **Both must stay well above the ~50 s
  that one 100 ms indication costs in wall time**, otherwise the episode is truncated
  before ns-3 has produced any KPM (the old 30 s / 5 s defaults made every run fail
  after one step).
- `reset(seed=...)` overwrites the scenario's `RngRun`; `simTime`,
  `indicationPeriodicity`, and `ues` are read from the scenario JSON.

### Scenario configurations (`src/environments/scenario_configurations/`)

`es_use_case.json` is the scenario that runs on ns-3 by default (what
`energy_saving.py` uses without `--config`); `paper_es_use_case.json` is the paper
scenario (pass `--config` for paper runs). Every JSON key is forwarded to the ns-3
binary as `--key=value` (the env flattens `{k: [v]}` to `k=v`).

| Key | `es_use_case.json` (default) | `paper_es_use_case.json` (paper) |
|---|---|---|
| `configuration` | 0 | 3 |
| `trafficModel` | 3 | 5 (downlink; 4 is the deprecated uplink variant) |
| `positionAllocator` | — | 2 |
| `ues` | 3 | 9 |
| `simTime` | 10 | 10 |
| `indicationPeriodicity` | 0.1 | 0.1 |
| `heuristicType` | -1 | -1 |
| `RngRun` | 555 | 555 |
| `numberOfRaPreambles` | 40 | 40 |
| `handoverMode` | DynamicTtt | DynamicTtt |
| `outageThreshold` | -5.0 | -5 |
| `controlFileName` | es_actions_for_ns3.csv | es_actions_for_ns3.csv |
| `useSemaphores` | 1 | 1 |
| `e2nrEnabled` | — (absent) | 1 |
| `e2lteEnabled` | — (absent) | 1 |
| `enableE2FileLogging` | — (absent) | 1 |
| `e2du` / `e2cuUp` / `e2cuCp` | — (absent) | 1 / 1 / 1 |
| `bsOn`/`bsIdle`/`bsSleep`/`bsOff` | 5/0/0/2 | — (absent) |
| `reducedPmValues` | 0 | — (absent) |

Only `simTime`, `indicationPeriodicity`, and `ues` are consumed by the Python side;
`controlFileName`/`useSemaphores` are ns-3-only flags (the control filename is
hardcoded in Python as `es_actions_for_ns3.csv`).

### ns-3 control and datalake (`src/nsoran/`)

- `ns_env.py` — `NsOranEnv`, the base class that owns the ns-3 process. On first
  construction it runs `./ns3 configure` + `./ns3 build` inside `ns3_path`, resolves
  the `scenario-three` executable from the ns-3 build status, then launches it with
  `subprocess.Popen(cwd=output_folder/<uuid4>)` and `LD_LIBRARY_PATH` pointing at the
  build dir. Communication is **named POSIX semaphores + files only** (`posix_ipc`):
  ns-3 posts `/sem_metrics_<uuid>` when new KPMs are ready; Python posts
  `/sem_control_<uuid>` after writing an action. There are no sockets/E2TERM here —
  `oran-e2sim` is not on this path. `close()` terminates the process and unlinks
  both semaphores.
- `action_controller.py` — `ActionController.create_control_action()` appends the
  action rows to `es_actions_for_ns3.csv` (read by ns-3) and to the `EsActions.txt`
  log.
- `datalake.py` — `SQLiteDatabaseAPI` creates `database.db` (SQLite) inside each run
  folder and ingests the ns-3 traces `cu-cp-cell-*.txt`, `cu-up-cell-*.txt`, and
  `du-cell-*.txt` into tables `lte_cu_cp`, `gnb_cu_cp`, `lte_cu_up`, `gnb_cu_up`,
  and `du` (cellId 1 → `lte_*`; cellId comes from the filename).
  `EnergySavingEnv` adds `bsState` (from `bsState.txt`, cells 2–8) and `grafana`
  (per-step KPIs + reward). Observations are read with `read_kpms()`, an INNER JOIN
  across those tables on `(timestamp, ueImsiComplete)`.
- `drl/` — the DRL stack ("Frente C"): `config.py` (`PAPER_AGENTS`, `STATE_DIM=85`,
  `N_CELLS=7`, `N_ACTIONS=128`, `CELL_IDS=(2..8)`, `compute_reward`, action
  bit-encoding), `ppo.py` (SB3 PPO + `EarlyStopCallback`), `rem_dqn.py` +
  `networks.py` (REM-DQN with CQL and a 1-D CNN encoder), `offline.py` (`.npz`
  dataset contract + `OfflineReplayEnv`), `real_data.py` (ns-3 run folder → `.npz`,
  actions replayed from `EsActions.txt`, rewards from the `grafana` table),
  `evaluate.py` (live/offline evaluation, plots, CLI), and `train.py` (training CLI).

## SLA grounding (read before quoting any threshold)

`experiment-configs/sla_grounding.md` is the single source for where each SLA
term comes from; it separates three kinds of origin:

- **Normative (3GPP, latest Release 19 versions, read from the ETSI PDFs on
  2026-11-25).** TS 23.501 V19.9.0, clause 5.7.3.4 and Table 5.7.4-1: the
  simulator's default bearer is QCI 9 (`NGBR_VIDEO_TCP_DEFAULT`), whose packet
  delay budget is **300 ms** with **98 % of the packets** inside it ("in
  uncongested scenarios") and a packet error rate of 10⁻⁶. TS 28.552 V19.9.0
  defines the measurements: §5.1.1.1.6 "DL delay between NG-RAN and UE" is the
  quantity the ns-3 PDCP TX→RX delay represents; §5.1.1.3.1 `DRB.UEThpDl`
  (kbit/s); §5.1.1.2.1 `RRU.PrbUsedDl` (0–100 %); §5.1.3.3.1 `DRB.PdcpSduDelayDl`
  (0.1 ms, the delay *inside the CU-UP*).
- **Published form, from papers with a DOI** (all four verified on Crossref):
  PPO-EPO (IEEE ICC Workshops 2025, 10.1109/ICCWorkshops67674.2025.11162233)
  gives the throughput-floor *form* `R̄_after ≥ δ·R̄_before` with no δ value;
  Kairos (INFOCOM 2025, 10.1109/INFOCOM55648.2025.11044736) the tail-quantile
  delay-constraint form; the base paper (CCNC 2025) the "max 2 UEs in RLF" band.
- **Our declared choices:** δ ∈ {0.7, 0.8, 0.9} (primary 0.9) for the relative
  throughput floor. No 3GPP norm guarantees a bit rate for a non-GBR bearer and
  no paper publishes a numeric throughput floor for this scenario — say so.

The numbers are derived from the corrected-scenario Always-On by
`ns-o-ran-gym/scripts/deriva_valores.py` into `examples/output/dl_v2/sla_values.json`
(τ_SLA = δ·μ_AO in bytes per 100-ms indication; accepted outage = μ+1σ of Always-On
and the largest maximum of Static (4,2,1)). Measured on the 5 Always-On seeds of the
baseline campaign (26/11): μ_AO = 965,904 bytes/indication (77.3 Mbit/s, TB bytes
received at the UEs on the NR cells), floors 676,133 / 772,723 / 869,314; DL received
at the UE PDCP 65.7 Mbit/s; packet-weighted delay p50 395 ms, p98 4.56 s; **only
38–51 % of the downlink packets arrive within 300 ms** by the interval-mean estimator
(55–63 % assuming an exponential spread inside each 100-ms interval — independent
audit in `analysis/verificacao_dl/audita_runs_parte2.json`; either way far below the
98 % the norm asks); outage mean 6.62, max 14. Two properties of the paper's mix in
this fork, measured on those runs: the UDP group offers 95 % of the downlink load, so
each TCP full-buffer UE receives ≈0.4 Mbit/s of its nominal 20 Mbit/s; and under the
Random policy UEs stay associated with switched-off cells at ≈56 of the 99
indications. The
paper's traffic mix congests the network, so the normative latency requirement is not
met even with every cell on. Report that; do not tune the SLA over it. The baseline
table of the corrected scenario is `examples/output/dl_v2/analysis/baseline_summary.md`
(40 runs: Static −23.4 % and Dynamic −24.3 % throughput vs. Always-On; the paper
reports −23.5 % and −27.6 %). `run_cmdp_lambda_grid.py --qos-throughput-min` has no default
any more on purpose: always pass the derived floor.

## Gotchas

- **Latency unit.** `DRB.PdcpSduDelayDl(cellAverageLatency)` is written by ns-3 in
  units of 0.1 ms — the unit of TS 28.552 (`GetDlDelay(imsi, 3) / 1e5` in
  `lte-enb-net-device.cc:1215` and `mmwave-enb-net-device.cc:794`).
  `compare_runs.pdcp_latency_stats()` converts to ms (since 2026-11-25); values
  quoted before that date were 10× too high (the Always-On p95 is ≈20 ms, not
  ≈200 ms). Per-UE latency exists only in `DlE2PdcpStats*.txt` (column `delay`
  in seconds, the mean over the PDUs that were received);
  `examples/output/training/metricas_por_usuario.py` turns those files into
  per-user throughput and latency.
- **Throughput column semantics.** The per-UE column labelled
  `QosFlow.PdcpPduVolumeDL_Filter.UEID` in `du-cell-*.txt` is filled by the fork
  with the sum of transport-block sizes received at the UE
  (`mmwave-phy-trace.cc:262`, `params.m_tbSize`), in bytes per indication window
  — not with PDCP bytes, kbit or a rate. That sum over the seven NR cells is the
  environment's throughput.
- **Per-UE PDCP files come in pairs that repeat the same bytes.** `DlE2PdcpStats.txt`
  and `DlE2PdcpStatsLte.txt` (and the `Ul` pair) hold the same UE-interval rows with
  the same byte counts (e.g. 254,140 bytes in both for one UDP UE at 20 Mbps): read
  one file per direction, never add them. `delay` there is in seconds.
- Hardcoded absolute paths remain in `examples/energy_saving.py`
  (`/mnt/legitbet/...`) and the two legacy tests (`/workspace/...`). Always pass explicit
  `--ns3_path`, `--config`, and `--output_folder` rather than relying on defaults.
- The paper's aggressive ON/OFF policies can turn every cell off. The `lte-enb-rrc.cc`
  guards that keep UEs on LTE in that case are required to avoid an `EpcX2` crash;
  preserve them.
- A third guard in `LteEnbRrc::PerformHandover()` (`src/lte/model/lte-enb-rrc.cc`) drops
  *stale* handover events: the assertion
  `handoverInfo.sourceCellId == m_lastMmWaveCell[imsi]` does not hold when the xApp
  flips a cell while a handover is pending, and the abort
  (`The secondary cell to which the UE is attached has changed`) killed the simulation
  after ~0.3 s of a random policy. Preserve that guard too.
- `NsOranEnv.read_streams()` opens `stdout`/`stderr` in **append** mode. It used to
  open them with `"w+"`, which truncated them on every poll and silently discarded the
  ns-3 error message exactly when it was needed to diagnose a crash.
- `nsoran.drl.evaluate` reads the raw KPM totals from `info["raw_kpms"]["totals"]`
  (the key is `raw_kpms`, not `raw_kpis`). Without it the evaluator silently reported
  the min-max *normalised* observation proxy instead of the real throughput/energy.
- The offline dataset stores the **normalised** reward components (the dataset
  contract says so); `nsoran.drl.real_data` used to store the raw ones, which made
  `--apply-reward-config` produce rewards ~10⁶ times too large. Use
  `examples/fit_reward_calibration.py` to fit the quantile normalisation of Eq. (2)
  on the real runs before converting the dataset, otherwise the reward components
  are compressed into ≈0.005 by the generic fallback ranges.
- **Fixed:** the ns-3 fork aborted in the LTE/TCP stack during the paper scenario
  (the paper traffic mix exercises the SACK option much harder than the default
  mix). Three latent bugs of ns-3.38:
  (1) `TcpOptionSack::Deserialize()` computed `sackCount = (size - 2) / 8` in
  `uint8_t` arithmetic (a malformed option with `size < 2` underflowed to 254 and
  read 248 bytes past the option, corrupting the TCP scoreboard → SIGSEGV in
  `TcpTxBuffer::Update()`);
  (2) `TcpTxBuffer::Remove()`/`ResetLastSegmentSent()` left `m_highestSack.first`
  dangling after erasing an item of `m_sentList`;
  (3) `McEnbPdcp::DoReceivePdu()`/`LtePdcp::DoReceivePdu()` removed the PDCP
  header without checking the size of the PDU (the UE side already did) → a
  truncated PDU aborted the simulation with "read beyond the bounds of the
  available buffer space".
  Fixed in the fork (`src/internet/model/tcp-option-sack.cc`,
  `src/internet/model/tcp-tx-buffer.cc`, `src/lte/model/mc-enb-pdcp.cc`,
  `src/lte/model/lte-pdcp.cc`, `src/lte/model/lte-pdcp-header.cc`).
  Reproduce an abort with
  `NS3_LAUNCH_PREFIX="gdb -batch -ex run -ex 'bt 60' --args"`, which launches
  ns-3 under gdb (supported by `NsOranEnv.start_sim`).
  Validation: the *Always On* run with `RngRun=558` aborted at `t = 4.795932724 s`;
  with the three fixes the same run completes the full 10 s scenario.
- Gym run outputs (SQLite `database.db`, KPI traces, `EsActions.txt`) are written under
  `output_folder/<uuid>/`; the environment launches `scenario-three` with that as cwd.
- No test/lint CI exists (only mirror and PyPI release workflows). For C++ formatting,
  use the repo's `.clang-format`; Python has no enforced linter config.
