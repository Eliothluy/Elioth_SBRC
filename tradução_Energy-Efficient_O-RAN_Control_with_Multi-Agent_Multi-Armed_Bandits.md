# Controle Eficiente em Energia para O-RAN com Bandidos Multi-Braços Multiagentes

**Título original:** *Energy-Efficient O-RAN Control with Multi-Agent Multi-Armed Bandits*

Shakeel Ahmad, Raoul Raftopoulos, Giovanni Schembra

University of Catania — CNIT Catania Research Unit, Catania, Itália

**Artigo de sessão de pôster — NOMS 2026 (IEEE Network Operations and Management Symposium).**
DOI: 10.1109/NOMS69089.2026.11668143

> **Nota:** esta é uma tradução do artigo original. As figuras não foram incorporadas ao arquivo; consulte o PDF original para visualizá-las. As referências bibliográficas foram mantidas no idioma original.

---

## Resumo

A eficiência energética é um objetivo fundamental nas Redes de Acesso de Rádio Abertas (O-RAN) de próxima geração, nas quais o controle inteligente de Unidades de Rádio (O-RUs) distribuídas pode reduzir significativamente o consumo de energia. Na O-RAN, esse controle é implementado por meio de *xApps* executadas no Controlador Inteligente de RAN de tempo quase real (*near-RT RIC*). No entanto, a maioria das *xApps* existentes com foco em energia baseia-se em Aprendizado por Reforço Profundo (DRL), uma técnica computacionalmente intensiva que acarreta altos custos de treinamento, convergência lenta e implantação limitada. Este artigo propõe o BEAM, uma *xApp* leve e totalmente descentralizada baseada em Bandidos Multi-Braços Multiagentes (*Multi-Agent Multi-Armed Bandits*), que possibilita o controle ON/OFF por O-RU com sobrecarga mínima e adaptação muito rápida. O BEAM considera dinamicamente a carga de tráfego, a qualidade do enlace e os custos de ativação para minimizar o consumo de energia, preservando o desempenho da rede. A estrutura foi implementada e avaliada no simulador ns-3-mmWave-O-RAN. Os resultados mostram que o BEAM supera soluções de última geração baseadas em DRL, alcançando vazão até 2× maior, mantendo probabilidade de falha de enlace de rádio (RLF) próxima de zero e proporcionando redução de até 4× no custo de energia.

**Termos de indexação:** O-RAN, Multi-Armed Bandit, Economia de Energia, 5G, ns-3, DRL.

---

## I. Introdução

Redes de Acesso de Rádio Abertas e programáveis (O-RAN) possibilitam um ciclo de controle em tempo quase real no qual *xApps* executadas no Controlador Inteligente de RAN de tempo quase real (*near-RT RIC*) observam Métricas-Chave de Desempenho (KPMs) e atuam no controle da RAN por meio da interface E2, com ciclos de controle que variam de 10 ms a 1 s. Em sistemas 5G, esse ciclo representa o principal mecanismo para o controle da RAN em conformidade com padrões e com múltiplos fornecedores, permitindo a coordenação, em tempo de execução, dos estados de energia e do tráfego das Unidades de Rádio (RUs), respeitando, ao mesmo tempo, restrições rigorosas de latência e segurança.

Nesse contexto, a eficiência energética constitui um objetivo de otimização crítico [1]. Relatórios do setor indicam que a RAN responde por aproximadamente 70% a 85% do consumo total de energia de uma operadora móvel; isso implica que mesmo melhorias modestas nas políticas de ativação das RUs podem gerar economias significativas em larga escala [2], [3]. A literatura recente tem modelado a ativação de RUs e problemas correlatos de controle em arquiteturas O-RAN como Processos de Decisão de Markov, abordando-os por meio de Aprendizado por Reforço Profundo (DRL), incluindo *Deep Q-Networks* (DQN) e *Proximal Policy Optimization* (PPO) [4], [5]. Por exemplo, [3] propõe o PPO-EPO, que otimiza o desligamento seletivo de RUs por meio de uma política PPO condicionada a um estado de rede de alta dimensão e a restrições explícitas, como limites de interferência, equilíbrio de Blocos de Recursos Físicos (PRBs) e limites de degradação de vazão. De forma semelhante, [6] apresenta o DRL-ESOR, que estende o ns-O-RAN para coletar grandes conjuntos de dados *off-policy* e treinar agentes PPO/DQN *offline* antes da implantação em ambiente *near-RT*.

Embora essas abordagens demonstrem a capacidade de aprender compromissos complexos entre energia e desempenho, elas enfrentam limitações práticas para RICs em ambiente de produção, incluindo a necessidade de grandes volumes de dados, uma sobrecarga computacional significativa para inferência e transparência limitada das decisões. Essas questões são particularmente problemáticas considerando as escalas de tempo de controle *near-RT*, que variam de 10 a 100 ms. Para enfrentar esses desafios, este artigo propõe uma arquitetura de *xApp* leve para o controle ON/OFF de RUs em tempo quase real em sistemas O-RAN, visando à economia de energia e, ao mesmo tempo, à preservação do desempenho da rede. A estrutura proposta, denominada BEAM (*Bandit-based Energy-Aware Management*), formula a ativação de cada RU como um problema de *Multi-Armed Bandit* (MAB) multiagente, implantando um agente *xApp* por RU no RIC *near-RT*. Cada agente aprende decisões de ativação com base em *feedback* agregado de KPMs, sem depender de representações de estado global ou de redes neurais.

> **Financiamento:** este trabalho foi parcialmente financiado pela União Europeia, no âmbito do Plano Nacional de Recuperação e Resiliência (NRRP) do NextGenerationEU, parceria “Telecommunications of the Future” (PE0000001 — programa “RESTART”), e pelo projeto de pesquisa “Programma ricerca di Ateneo UNICT 2024-26 NOVA — Network Optimization and Vulnerability Assessment”, da Universidade de Catania.

## II. Modelo do Sistema

Neste artigo, consideramos uma implantação O-RAN composta por vários gNodeBs (gNBs), cada um controlando múltiplas RUs, e vários Equipamentos de Usuário (UEs) que transmitem dados. A rede é gerenciada por um RIC de tempo quase real, no qual implantamos as *xApps* BEAM propostas. Cada *xApp* BEAM está associada a uma RU específica e é responsável por decidir, a cada período de controle *near-RT*, se a RU correspondente deve permanecer ativa ou entrar em modo de suspensão. O objetivo do sistema é minimizar o consumo de energia desligando RUs redundantes, mantendo ainda um desempenho de rede aceitável. Para isso, o processo de decisão deve satisfazer um conjunto de requisitos de desempenho relacionados a: (i) vazão dos UEs, garantindo que as taxas de dados dos usuários permaneçam acima de uma meta mínima; (ii) carga de escalonamento (*Scheduling Load*), representada pelo número de Blocos de Transporte de Enlace Descendente (DL-TBs) e pela utilização de recursos em termos do número de RUs ativas; (iii) Falhas de Enlace de Rádio (RLFs), que refletem a degradação do serviço ou a perda de cobertura quando um número excessivo de RUs é desativado; e (iv) custo de ativação, que penaliza a alternância frequente entre os estados ON e OFF das RUs, refletindo considerações de energia e estabilidade. Desativar um número excessivo de RUs pode reduzir a cobertura e degradar a vazão, pois alguns usuários podem não ser atendidos por nenhuma RU ativa próxima, ou as RUs ativas restantes podem ficar sobrecarregadas. Por outro lado, manter um número excessivo de RUs ativas aumenta a interferência e o consumo de energia sem ganhos significativos de vazão.

Especificamente, em cada época de decisão \(t\), o RIC *near-RT* emite ações binárias para cada RU no conjunto \(C\) de RUs. Cada RU pode estar ativa (ON) ou em suspensão (OFF), ou seja, \(a_c(t) \in \{0,1\}\) (1 = ativa, 0 = suspensa), e a ação conjunta é \(a(t) = [a_1(t),\ldots,a_C(t)]\). A configuração escolhida se aplica por uma época e é atualizada em \(t+1\).

Ao final de cada época, o RIC *near-RT* coleta relatórios E2 padrão de todas as RUs e calcula métricas agregadas, que são usadas para derivar uma única recompensa escalar. Essa recompensa é então compartilhada entre todos os agentes BEAM, permitindo que aprendam a otimizar a rede.

A seguir, descrevemos as métricas usadas na função de recompensa. A vazão agregada de enlace descendente em todas as RUs é \(\Phi(t) = \sum_{c=1}^{C}\phi_c(t)\), em que \(\phi_c(t)\) denota a vazão por célula. Se um número excessivo de RUs for desativado, \(\Phi(t)\) tende a diminuir porque alguns UEs podem deixar de ser cobertos por qualquer RU ativa e as células ativas restantes ficam sobrecarregadas, resultando em menos oportunidades de escalonamento e menores taxas de dados por usuário.

A carga de escalonamento quantifica a pressão geral de escalonamento experimentada pela rede, considerando tanto o tráfego efetivamente atendido quanto a extensão da desativação de recursos de rádio. Para calcular essa grandeza, seja \(B_c(t)\) o número de DL-TBs escalonados pela RU \(c\) na época \(t\). Os valores de DL-TB por RU são normalizados para o intervalo unitário: \(\bar B_c(t) = B_c(t)/B_{max}\), em que \(B_{max}\) é uma referência fixa (por exemplo, o máximo teórico ou observado). Seja \(a_c(t) \in \{0,1\}\) o estado de ativação da RU \(c\) (1 = ativa, 0 = suspensa) e \(C\) o número total de RUs. A proporção de RUs em suspensão (*sleep ratio*), isto é, a fração de RUs atualmente desativadas, é definida como:

$$
\rho(t) = \frac{1}{C}\sum_{c=1}^{C}\left[1-a_c(t)\right].
\tag{1}
$$

Por fim, a carga de escalonamento aumentada é expressa como:

$$
\Theta(t) = \frac{1}{C}\sum_{c=1}^{C}\bar B_c(t) + \rho(t).
\tag{2}
$$

Por construção, ambos os termos são adimensionais e de escala comparável, permitindo que \(\Theta(t)\) sirva como um indicador unificado da carga da rede e da agressividade da desativação.

A degradação da confiabilidade \(\Psi(t)\) é capturada pela contagem agregada de eventos de RLF em todas as células dentro da época e é calculada como \(\Psi(t) = \frac{1}{C}\sum_{c=1}^{C}\psi_c(t)\), em que \(\psi_c(t)\) conta os eventos na RU \(c\) com SINR de serviço na Camada 3 abaixo de −5 dB. Esse valor é então normalizado entre 0 e 1 para torná-lo comparável às demais KPMs.

**Custo de ativação.** O custo de ativação modela a penalidade de energia (e de estabilidade) incorrida quando uma RU em suspensão é reativada. Cada vez que uma RU transita do estado OFF para ON, ela experimenta um alto custo instantâneo que diminui gradualmente à medida que a RU permanece ativa. Esse mecanismo desencoraja a alternância frequente entre os estados ON e OFF, que, de outra forma, causaria picos de potência desnecessários e instabilidade do serviço. Seja \(\Delta t_c(t)\) o tempo decorrido em ON da RU \(c\) desde seu último evento de ativação. O custo de ativação por célula é definido como:

$$
\Xi_c(t) =
\begin{cases}
C_f (1-\lambda_f)^{\alpha\Delta t_c(t)}, & \text{se a RU } c \text{ estiver ON em } t,\\[4pt]
0, & \text{se a RU } c \text{ estiver OFF em } t,
\end{cases}
\tag{3}
$$

em que \(C_f > 0\) é o custo inicial de ativação, representando a penalidade imediatamente após ligar a RU; \(\lambda_f \in (0,1)\) controla a taxa de decaimento da penalidade ao longo do tempo, com valores menores produzindo decaimento mais rápido; e \(\alpha > 0\) é um parâmetro de escala temporal que ajusta a rapidez com que o custo se aproxima de zero à medida que a RU permanece ativa. A forma exponencial garante que a penalidade seja mais forte imediatamente após a ativação — capturando a sobrecarga transitória de energia e o possível atraso de reconfiguração —, mas decai à medida que a RU se estabiliza e contribui para o serviço da rede.

O custo de ativação agregado sobre todas as RUs é então \(\Xi(t) = \sum_{c=1}^{C}\Xi_c(t)\), representando a penalidade geral em nível de sistema para eventos de ativação recentes. Valores mais altos de \(\Xi(t)\) correspondem, portanto, a transições ON frequentes ou ativações de curta duração, que o agente de aprendizado é incentivado a evitar. Ao encorajar as RUs a permanecer no estado OFF sempre que a demanda de tráfego for baixa e ao penalizar reativações desnecessárias, o sistema reduz efetivamente o número total de transmissores ativos e a frequência de fases de inicialização de alta potência.

Cada época produz uma única recompensa escalar que codifica o compromisso desejado entre vazão, carga de escalonamento, confiabilidade e consumo de energia por meio de um conjunto de coeficientes de ponderação positivos:

$$
r(t) = w_\Phi \Phi(t) - w_\Theta \Theta(t) - w_\Psi \Psi(t) - w_\Xi \Xi(t),
\tag{4}
$$

em que valores mais altos de \(r(t)\) correspondem a melhor desempenho.

## III. BEAM: Bandido Binário Multiagente

Consideramos a ativação de RUs *near-RT* como um problema de otimização binária ao longo do horizonte temporal. Seja \(a_c(t) \in \{0,1\}\) o estado ON/OFF da RU \(c\) na época \(t\). O objetivo de planejamento em horizonte finito pode ser escrito como:

$$
\max_{\{a_c(t)\in\{0,1\}\}}\ \sum_{t=0}^{T-1} r(t) \quad \forall t.
\tag{5}
$$

em que \(r(t)\) é a recompensa por época definida na Eq. (4).

Especificamente, os termos \(\Theta(t)\) e \(\Xi(t)\) em \(r(t)\) introduzem dependências entre RUs e ao longo do tempo: \(\Theta(t)\) depende da fração geral de RUs ativas no cluster, enquanto \(\Xi(t)\) depende de transições ON/OFF recentes. Em contraste, \(\Phi(t)\) e \(\Psi(t)\) dependem apenas do tráfego atendido pelo conjunto atualmente ativo.

Primeiro, provamos que o problema de otimização em (5) é NP-difícil. Considere uma única época (\(T=1\)), elimine o termo de RLF \(\Psi(t)\) e o termo de custo de ativação \(\Xi(t)\), e seja \(\Phi(t)\) uma função modular e não decrescente do conjunto ativo, com ganhos por RU, enquanto \(\Theta(t)\) impõe uma penalidade de cardinalidade. Então, a Eq. (5) se reduz à seleção de um subconjunto de RUs para maximizar um benefício modular ponderado sujeito a um orçamento de custo, o que é equivalente a uma instância do problema da mochila 0-1 e, portanto, NP-difícil.

Quando a formulação é estendida para múltiplas épocas, a complexidade aumenta substancialmente. O termo de custo de ativação \(\Xi(t)\) introduz acoplamento temporal entre épocas, pois o custo incorrido por cada RU depende de seu histórico de ativação — isto é, de quanto tempo ela permaneceu no estado ON ou OFF. Como consequência, a decisão tomada em uma época influencia diretamente as escolhas viáveis e ótimas nas épocas subsequentes. O problema resultante torna-se, portanto, um programa binário multiperíodo que generaliza o caso de época única e permanece computacionalmente intratável para otimização exata sob restrições de tempo quase real.

Neste artigo, propomos a estrutura BEAM, que substitui a busca combinatória conjunta por \(C\) bandidos independentes de dois braços que atuam simultaneamente a cada época, implantados como múltiplas *xApps* (uma para cada RU). Para a RU \(c\), o conjunto de ações é \(\{0,1\}\) (0 = suspensão, 1 = ativa). Após aplicar a ação conjunta \(a(t)\), o ambiente retorna uma recompensa escalar \(r(t)\) (Seção II), que é transmitida a todas as *xApps* BEAM, de modo que cada agente receba o mesmo *feedback*.

Cada RU \(c\) mantém, para cada braço \(a \in \{0,1\}\), uma contagem de seleções \(n_{c,a}(t)\) e um retorno médio empírico \(\hat{\mu}_{c,a}(t)\). Apenas os valores do braço escolhido são atualizados usando a seguinte equação:

$$
\hat{\mu}_{c,a_c(t)}(t+1) = \hat{\mu}_{c,a_c(t)}(t) + \frac{1}{n_{c,a}(t)}\left[r(t) - \hat{\mu}_{c,a_c(t)}(t)\right],
\tag{6}
$$

em que \(1/n_{c,a}(t)\) é o tamanho do passo. Obviamente, a contagem do braço correspondente à ação \(a_c(t)\) aumenta apenas se esse braço for escolhido no passo de tempo \(t\):

$$
n_{c,a}(t+1) =
\begin{cases}
n_{c,a}(t)+1, & \text{se } a = a_c(t),\\
n_{c,a}(t), & \text{caso contrário}.
\end{cases}
\tag{7}
$$

O BEAM emprega um amostrador \(\varepsilon\)-greedy com decaimento. Na época \(t\), a ação escolhida é aleatória (com probabilidade \(\varepsilon_t\)) ou o melhor braço atual (com probabilidade \(1-\varepsilon_t\)):

$$
a_c(t) =
\begin{cases}
\mathrm{Uniform}\{0,1\}, & \text{com probabilidade } \varepsilon_t,\\[4pt]
\arg\max_{a\in\{0,1\}} \hat{\mu}_{c,a}(t), & \text{com probabilidade } 1-\varepsilon_t,
\end{cases}
\tag{8}
$$

com desempates uniformes. O cronograma de exploração é \(\varepsilon_t = \max\left(\varepsilon_{min}, \varepsilon_0 e^{-\kappa t}\right)\), em que \(\varepsilon_0 \in (0,1]\) é a taxa de exploração inicial, \(\varepsilon_{min} \in [0,1)\) é o valor mínimo de \(\varepsilon\), e \(\kappa > 0\) controla a taxa de decaimento. Esse cronograma preserva uma pequena exploração, ao mesmo tempo que proporciona convergência empírica rápida.

Em termos de complexidade, cada agente BEAM executa \(O(C)\) passos: duas avaliações de índice e uma atualização em tempo constante por RU. Por outro lado, a complexidade de memória é \(O(C)\) (duas médias e duas contagens por RU). Como a inferência consiste em aritmética sobre escalares, cada *xApp* pode facilmente cumprir o orçamento *near-RT* de 10–100 ms. Embora a recompensa compartilhada induza um sinal de aprendizado acoplado e não estacionário, mostramos na Seção IV que o BEAM é capaz de aprender boas políticas rapidamente.

## IV. Configuração do Sistema e Avaliação de Desempenho

Avaliamos a estrutura proposta usando a pilha O-RAN do ns-3 [7], [8]. Os principais parâmetros do cenário estão resumidos na Tabela I.

**Tabela I — Parâmetros de simulação.**

| Parâmetro | Valor |
|---|---|
| Topologia | 1 eNB (LTE), 7 gNBs (NR) |
| Portadora / Largura de banda | 850 MHz (sub-6), 20 MHz |
| Distância entre sítios | 1 km |
| População de UEs \(U\) | 10 |
| Mobilidade | Random-Walk-2D, velocidade 2–4 m/s |
| Mistura de tráfego | 25% TCP *full buffer* a 20 Mb/s; 25% UDP em rajadas a ≈20 Mb/s; 50% TCP em rajadas (metade a 750 kb/s, metade a 150 kb/s) |
| Época *near-RT* (\(\tau\)) | 0,1 s (periodicidade de indicação E2) |
| Duração do episódio | 10 s por episódio (100 épocas); 500 s por execução (50 episódios) |
| Agente | MAB binário multiagente (um por RU) |
| Amostrador | \(\varepsilon\)-greedy com decaimento (1 → 0,05 ao longo de 1000 épocas) |

Comparamos nosso bandido multiagente sem estado com duas linhas de base de DRL que operam sobre um vetor de observação explícito.

A primeira linha de base [6] é um controlador DRL treinado *offline* que alterna os front-ends de RF das células usando a mesma recompensa definida na Eq. (4). O agente recebe um estado de alta dimensão formado por KPMs exportadas via E2 a cada época, composto por: (i) vazão PDCP; (ii) um *proxy* de energia construído a partir de contagens de PDUs e da potência de transmissão nominal; (iii) o número de UEs em RLF; (iv) a fração de UEs em RLF em relação aos UEs conectados a \(i\); (v) a fração de PRBs agendados; (vi) o número de PDUs MAC usando 64-QAM; (vii) o total de bytes PDCP; (viii) uma característica de tempo de permanência usada para derivar o custo de ativação exponencial \(\delta_i(t)\); e (ix) o número de células ativas \(B_{sON}(a(t))\).[^3] A política é treinada *offline* em um conjunto de dados gerado no ns-3 (centenas de milhares de amostras) e avaliada *online* com a mesma periodicidade *near-RT*.

A segunda linha de base [3] é um controlador DRL centralizado baseado em PPO. O agente observa um estado compacto em nível de célula composto por: (i) a vazão DL total e média por célula; (ii) o número de PRBs agendados; (iii) o nível de interferência instantâneo; (iv) a potência de transmissão de cada célula; e (v) a carga relativa de UEs nas células vizinhas.

Avaliamos o algoritmo BEAM proposto em comparação com duas linhas de base DRL com estado — PPO-EPO e DRL-ESOR — em termos de vazão, recompensa acumulada por episódio, taxa de RLF, carga de escalonamento e custos de ativação em um cenário com 10 UEs (Fig. 1). Todas as execuções usam o mesmo período *near-RT*, os mesmos pesos de recompensa e a mesma normalização. Os pesos de recompensa relacionados à Eq. (4) são: \(w_\Phi = 0{,}51\), \(w_\Theta = 0{,}19\), \(w_\Psi = 0{,}20\), \(w_\Xi = 0{,}10\).

> **Fig. 1.** Comparação de desempenho entre BEAM, PPO-EPO e DRL-ESOR. (a) Vazão; (b) Recompensa acumulada por episódio; (c) Taxa de RLF; (d) Carga de escalonamento; (e) Custo de ativação.

Os resultados são mostrados na Fig. 1. Primeiramente, na Fig. 1(a), mostramos que o BEAM sai rapidamente da fase de aquecimento e se estabiliza na faixa superior de vazão, superando consistentemente ambas as linhas de base DRL. Sua vazão em regime permanente é aproximadamente 20% maior que a do PPO-EPO e cerca de 200% maior que a do DRL-ESOR.[^1] A recompensa por episódio na Fig. 1(b) reflete esse comportamento: o BEAM converge cedo e mantém a maior recompensa acumulada, com variabilidade mais estreita, enquanto o PPO-EPO se estabiliza em um patamar intermediário e o DRL-ESOR fica atrás. Como os três métodos otimizam o mesmo objetivo escalar com a mesma cadência, essa ordenação consistente entre as duas métricas confirma que a adaptação por RU do BEAM se alinha melhor ao compromisso energia–vazão alvo.

A Fig. 1(c) destaca a taxa média de RLF dentro de um episódio. Após a inicialização, o BEAM leva a probabilidade de RLF para perto de zero e a mantém com apenas oscilações superficiais, enquanto o PPO-EPO apresenta picos intermitentes na faixa de 0,1% a 0,2%, e o DRL-ESOR oscila entre 0% e 0,05%, com picos esporádicos acima de 0,1%. Essa estabilidade decorre das atualizações descentralizadas por RU, que evitam grandes transições ON/OFF síncronas, uma fonte comum de desconexões transitórias em políticas DRL centralizadas.

O mecanismo subjacente é visível na Fig. 1(d), em que o BEAM mantém um nível alto, porém controlado, de transmissões agendadas, consistentemente acima do DRL-ESOR e geralmente acima do PPO-EPO, o que sustenta a maior vazão e a baixa taxa de RLF. Crucialmente, a maior vazão do BEAM é alcançada sem uma carga de escalonamento elevada; em vez disso, a curva de carga é estável, indicando uso eficiente dos recursos agendados.

A Fig. 1(e) mostra, então, o custo de ativação no lado energético. A curva do BEAM diminui em direção a um patamar baixo e estável — sinalizando menos transições ON custosas e oscilações limitadas —, enquanto PPO-EPO e DRL-ESOR permanecem com penalidades de ativação mais altas e mais variáveis. No geral, o regime com 10 UEs evidencia o compromisso do BEAM: manter uma carga de escalonamento suficiente para garantir boa QoS, ao mesmo tempo que mantém o custo de ativação baixo e estável, em vez de alternar as RUs de forma agressiva.

## V. Conclusões

Este artigo apresentou o BEAM, uma *xApp* de bandido binário multiagente sem estado para o controle ON/OFF por RU em O-RAN *near-RT*. No BEAM, cada RU executa um aprendiz leve de dois braços que se atualiza a partir de uma recompensa escalar compartilhada, a qual codifica o compromisso energia–desempenho do operador. Comparamos o BEAM com duas linhas de base de última geração, denominadas PPO-EPO e DRL-ESOR, no ns3-oran, em dois cenários, com dez e vinte UEs.[^2] Em ambos os cenários, o BEAM convergiu consistentemente mais rápido, sustentou maior vazão e recompensa acumulada com variabilidade mais estreita após a convergência, manteve uma taxa de RLF zero e alcançou custo de ativação baixo e estável e carga de escalonamento controlada. Esses resultados confirmam que a adaptação descentralizada por RU e o ciclo de aprendizado leve do BEAM proporcionam desempenho robusto sem a sobrecarga computacional das *xApps* baseadas em DRL, tornando-o portátil entre pilhas de RIC e compatível com ciclos de controle *near-RT* de 10–100 ms.

## Referências

[1] D. López-Pérez, A. De Domenico, N. Piovesan, G. Xinli, H. Bao, S. Qitao, and M. Debbah, “A survey on 5G radio access network energy efficiency: Massive MIMO, lean carrier design, sleep modes, and machine learning,” *IEEE Communications Surveys & Tutorials*, vol. 24, no. 1, pp. 653–697, 2022.

[2] A. I. Abubakar, O. Onireti, Y. Sambo, L. Zhang, G. Ragesh, and M. A. Imran, “Energy efficiency of open radio access network: A survey,” in *2023 IEEE 97th Vehicular Technology Conference (VTC2023-Spring)*. IEEE, 2023, pp. 1–7.

[3] R. Ntassah, G. M. Dell’Aera, and F. Granelli, “PPO-EPO: Energy and Performance Optimization for O-RAN Using Reinforcement Learning,” 2025. [Online]. Available: https://arxiv.org/abs/2504.14749

[4] R. Raftopoulos, S. D’Oro, T. Melodia, and G. Schembra, “DRL-based latency-aware network slicing in O-RAN with time-varying SLAs,” in *2024 International Conference on Computing, Networking and Communications (ICNC)*. IEEE, 2024, pp. 737–743.

[5] A. Lacava, M. Polese, R. Sivaraj, R. Soundrarajan, B. S. Bhati, T. Singh, T. Zugno, F. Cuomo, and T. Melodia, “Programmable and Customized Intelligence for Traffic Steering in 5G Networks Using Open RAN Architectures,” *IEEE Transactions on Mobile Computing*, vol. 23, no. 4, pp. 2882–2897, Apr. 2024.

[6] M. Bordin, A. Lacava, M. Polese, S. Satish, M. A. Nittoor, R. Sivaraj, F. Cuomo, and T. Melodia, “Design and evaluation of deep reinforcement learning for energy saving in open RAN,” in *2025 IEEE 22nd Consumer Communications & Networking Conference (CCNC)*. IEEE, 2025, pp. 1–6.

[7] A. Lacava, M. Bordin, M. Polese, R. Sivaraj, T. Zugno, F. Cuomo, and T. Melodia, “ns-O-RAN: Simulating O-RAN 5G Systems in ns-3,” in *Proceedings of the 2023 Workshop on ns-3*, ser. WNS3 ’23. New York, NY, USA: Association for Computing Machinery, 2023, p. 35–44. [Online]. Available: https://doi.org/10.1145/3592149.3592161

[8] ——, “ns-O-RAN: Simulating O-RAN 5G Systems in ns-3,” in *Proceedings of the 2023 Workshop on ns-3*, ser. WNS3 ’23. New York, NY, USA: Association for Computing Machinery, 2023, p. 35–44. [Online]. Available: https://doi.org/10.1145/3592149.3592161

## Notas da tradução

[^1]: No PDF original, o texto repete “PPO-EPO” na segunda comparação (“about 200% higher than PPO-EPO”). Corrigimos para DRL-ESOR, coerente com o restante da seção.

[^2]: O PDF original menciona dois cenários (dez e vinte UEs) na conclusão, mas a Seção IV relata apenas o cenário com 10 UEs. Mantivemos a informação original.

[^3]: No PDF original, a enumeração do estado salta de (viii) para (xi); corrigimos para (ix).
