# Validação: o sentido do tráfego do cenário do artigo (25/11/2026)

**Pergunta.** O cenário do artigo base (Bordin et al., CCNC 2025) que rodamos no ns-3
carrega o tráfego de usuário no sentido que o artigo define?

**Conclusão.** Não carregava. O `trafficModel=4` (criado em 28/10/2026, commit `41dd88a2`
do `ns-3-mmwave-oran`) instala as fontes **nos UEs**, ou seja, gera tráfego de **uplink**;
o artigo define o tráfego como ***downlink***. O achado foi confirmado por três caminhos
independentes (seções 1–3) e por um quarto de conferência (seção 4). O cenário corrigido
é o `trafficModel=5`. As simulações do cenário antigo foram apagadas e as campanhas
relançadas (seção 6).

## 1. Texto original do artigo

Bordin et al., *Design and Evaluation of Deep Reinforcement Learning for Energy Saving in
Open RAN*, IEEE CCNC 2025 (DOI [10.1109/CCNC54725.2025.10976108](https://doi.org/10.1109/CCNC54725.2025.10976108)),
p. 4, Seção V-A "Simulation Scenario" (texto extraído do PDF com `pdftotext -layout`):

> Each UE moves at a uniform speed between 2 m/s and 4 m/s. **The user's downlink traffic
> is a mixture of four heterogeneous traffic models**: 25% of UEs has a Transmission
> Control Protocol (TCP) full-buffer traffic, with a data rate of 20 Mbps; another 25% has
> User Datagram Protocol (UDP) bursty traffic with bit-rate averaging around 20 Mbps, to
> simulate video streaming applications; the final 50% has a TCP bursty traffic where the
> first half has a bit-rate averaging 750 kb/s, while the latter half 150 kbps. The bursty
> traffic models feature on and off phases with a random exponential duration.

O segundo artigo base (BEAM, NOMS 2026, DOI
[10.1109/NOMS69089.2026.11668143](https://doi.org/10.1109/NOMS69089.2026.11668143)) usa a
mesma mistura de tráfego (tabela de cenário: "25% TCP full buffer a 20 Mb/s; 25% UDP em
rajadas a ≈20 Mb/s; 50% TCP em rajadas").

## 2. Código do simulador (`scratch/scenario-three.cc`)

| O quê | `trafficModel=4` (antigo) | `trafficModel=5` (corrigido) |
|---|---|---|
| Fontes OnOff | linhas 1116–1128: `clientHelper*.Install (ueNodes.Get (u))` | linhas 1149–1170: `clientHelper*.Install (remoteHost)` |
| Destino das fontes | `serverAddressTcp/Udp` = `remoteHostAddr` (linhas 931, 936) | `InetSocketAddress (ueIpIface.GetAddress (u), porta)` (linhas 1148–1169) |
| Receptores | no host remoto (linhas 939–940) | nos UEs (`sinkHelper*.Install (ueNodes.Get (u))`) |
| Sentido | **uplink** (UE → host remoto) | **downlink** (host remoto → UE) |

O caso 4 foi escrito copiando o padrão do repositório upstream, em que os "clients"
TCP/UDP ficam nos UEs (o `trafficModel=3` do upstream faz o mesmo para os grupos em
rajadas).

## 3. Medição na camada de aplicação

O próprio binário do simulador foi executado sem o ambiente Python, com log do
`OnOffApplication`, para os dois modelos (0,5 s simulados, 63 UEs, saída limpa):

```bash
cd ns-3-mmwave-oran
for tm in 4 5; do
  mkdir -p /tmp/validacao_dl/tm$tm
  NS_LOG="OnOffApplication=level_info|prefix_node|prefix_time" \
  ./ns3 run --no-build --cwd=/tmp/validacao_dl/tm$tm \
    "scratch/scenario-three --configuration=3 --trafficModel=$tm --positionAllocator=2 \
     --ues=9 --simTime=0.5 --indicationPeriodicity=0.1 --heuristicType=-1 \
     --useSemaphores=0 --RngRun=555" > /tmp/validacao_dl/tm$tm.log 2>&1
done
```

Contagem das linhas `on-off application sent N bytes to <endereço>`:

| | `trafficModel=4` | `trafficModel=5` |
|---|---|---|
| Saída do processo | exit 0 | exit 0 |
| Nós remetentes distintos | **20** (nós 12, 16, 19, 23, … = UEs) | **1** (nó 2 = host remoto) |
| Destinatários distintos | **1**: `1.0.0.2` (host remoto) | **26**: `7.0.0.x` (endereços dos UEs) |
| Pacotes / bytes enviados | 3.207 / 4,10 MB | 3.229 / 4,13 MB |
| Portas (UDP 60000 / TCP 50000) | 2,20 MB / 1,91 MB | 2,20 MB / 1,94 MB |

A numeração dos nós vem da ordem de criação do cenário: nó SGW/PGW (0), nó MME (1),
host remoto (2), 7 gNB (3–9), eNB LTE (10) e os 63 UEs (11–73).

## 4. Conferência nos traçados das simulações antigas (apagadas)

- Always-On, 5 seeds: ≈590 Mbit/s entregues ao PDCP de **uplink** contra ≈4,5 Mbit/s de
  **downlink**. O downlink era só respostas TCP (PDUs de 54–58 bytes); os 16 UEs UDP não
  tinham linha de downlink.
- Como a recompensa do artigo (Eq. 2) soma o **downlink** das células NR, a "vazão" de
  todos os resultados antigos era volume de respostas TCP, não dado de usuário.
- Conferência externa: a Fig. 3(a) do artigo mostra a vazão do Always-On entre 12 e
  30 Mbit/s. No cenário antigo a vazão da recompensa era de 6–7 Mbit/s; no cenário
  corrigido (três execuções completas de 10 s) é de 78–86 Mbit/s — a mesma ordem de
  grandeza do artigo.

## 5. Dois erros de leitura corrigidos no caminho

- **Unidade da latência.** O KPM `DRB.PdcpSduDelayDl` vem em 0,1 ms. Na norma mais
  recente, 3GPP TS 28.552 V19.9.0 (ETSI TS 128 552 V19.9.0, out/2026), cláusula
  5.1.3.3.1: "Each measurement is a real representing the mean delay in 0.1
  millisecond". Os valores reportados antes de 25/11 estavam 10× altos.
- **Arquivos de PDCP repetidos.** `DlE2PdcpStats.txt` e `DlE2PdcpStatsLte.txt` gravam os
  mesmos bytes do mesmo UE-intervalo (254.140 bytes nos dois para um UE UDP a 20 Mbps).
  Deve-se ler um arquivo por sentido.

## 6. O que foi feito

- `trafficModel=5` adicionado ao simulador; as quatro `paper_es_use_case*.json` passaram a
  usá-lo; teste unitário atualizado. O caso 4 foi mantido apenas para poder reproduzir a
  tabela da seção 3.
- Simulações do cenário antigo apagadas (124,8 GB) por instrução do pesquisador. Ficou
  só um registro pequeno em `ns-o-ran-gym/examples/output/_registro_cenario_ul/`
  (scripts, manifestos, logs das campanhas).
- Campanhas relançadas em `examples/output/dl_v2/` pela cadeia
  `ns-o-ran-gym/scripts/chain_relanche.sh` (linhas de base → SLA e escala do BEAM → BEAM →
  Tier M → dataset → Tabela I → CMDP → resumo).

## 7. Ponto de fidelidade em aberto

O artigo diz que os grupos em rajadas têm "*bit-rate averaging*" de 20 Mbps, 750 kb/s e
150 kb/s. No repositório upstream dos autores, esse valor é o `DataRate` do aplicativo, e
as fases on/off têm duração exponencial de média 1 s — logo a média efetiva é metade do
valor citado. O caso 5 mantém essa convenção (as mesmas taxas do caso 4). Se o artigo
quiser dizer a média de fato, as taxas dos três grupos em rajadas dobram, e a campanha
precisa ser refeita.
