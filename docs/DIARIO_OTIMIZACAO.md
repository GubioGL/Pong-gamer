# Diário de modificações e otimização (para relatar e comentar no artigo)

Registrar aqui cada mudança, o motivo, o custo e o resultado, inclusive o que **não** funcionou.
Mais recente embaixo.

## 29/11/2026: protocolo comparável à literatura
- Pong: passos de treino 100 mil → 500 mil; decaimento do ε 40 mil → 100 mil; avaliação gulosa a cada 5 mil → 25 mil. Demais hiperparâmetros iguais. Snake inalterado.
- Teste final: 30 partidas de 21 pontos, métrica = saldo de pontos (`src/avaliacao.py`). O treino continua em partidas de 3 pontos.
- Níveis de sucesso fixados antes de qualquer treino no protocolo (ver `docs/PLANO.md`).
- Referências: aleatório −20,8 (0% de vitórias); jogador por regra +10,1 (93%).

## 29/11/2026: MLP no novo protocolo
- 10 sementes (1 a 10), duas configurações: `default` (`src/experimentos.py`) e `tuned` (melhor da busca de 50 mil passos, `data/ajuste50k`, trial 45: lr 3,32e-4, lr_out 3,08e-3, lote 64, rede-alvo 250, clip 100, ε em 15 mil passos, warmup 500, γ 0,99, buffer 50 mil).
- A busca usou a semente 0, partidas de 3 pontos e 50 mil passos (não 500 mil).
- CPU, 8 processos em paralelo com 2 núcleos cada (16 núcleos).
- GPU disponível: RTX 5050 Laptop, 8 GB. Ambiente separado `~/.venvs/pong-gpu` (jax[cuda12] 0.7.1), sem alterar o ambiente principal.

Resultado (saldo em partidas de 21 pontos, política final, IC 95% bootstrap, 10 sementes):

| configuração | saldo médio | IC 95% | vitórias | nível |
|---|---|---|---|---|
| default | −9,71 | [−15,09; −3,61] | 22% | 1 (acima do aleatório) |
| tuned | −0,87 | [−9,31; 7,33] | 53% | 1 (acima do aleatório) |

- Não atingiu o jogador por regra (+10,1) nem o nível da literatura (+15). Melhor semente: +14,6 (`tuned`, semente 1).
- `tuned` é bimodal: cerca de metade das sementes entre +5 e +15, metade entre −14 e −19.
- As avaliações gulosas durante o treino oscilam entre cerca de −3 e +4 (partidas de 3 pontos) até o fim: a política final depende do passo em que o treino parou. Hipótese não testada: esquecimento com buffer pequeno e atualização instável do DQN.
- Tempo: 2,5 a 6 min por semente (8 em paralelo).

## 29/11/2026: CPU contra GPU (máquina livre; CPU limitada a 2 núcleos)
Tempo em ms: passo de gradiente / escolha de uma ação.

| agente | lote | CPU | GPU | ganho por passo de treino (soma) |
|---|---|---|---|---|
| mlp | 32 | 0,095 / 0,069 | 0,230 / 0,138 | 0,45× (GPU pior) |
| vqc | 32 | 2,80 / 0,145 | 1,09 / 0,266 | 2,2× |
| vqc | 64 | 5,06 / 0,145 | 1,90 / 0,272 | 2,4× |
| cv_gauss | 32 | 5,00 / 0,282 | 2,75 / 0,661 | 1,5× |
| cv_gauss | 64 | 9,32 / 0,282 | 2,99 / 0,686 | 2,6× |
| cv | 32 | 10,70 / 0,662 | 6,54 / 1,31 | 1,4× |
| cv | 64 | 17,30 / 0,680 | 6,64 / 1,31 | 2,3× |

- A GPU compensa nos agentes quânticos em execução isolada; no MLP não. Para muitas execuções, a CPU roda várias em paralelo.
- A escolha de ação é cerca de 2× mais lenta na GPU (sincronização a cada passo).

## 29/11/2026: quânticos, rodada 1 (semente 1, 500 mil passos)
- Mesmos dois cenários do MLP: `default` e `tuned` (hiperparâmetros ajustados no MLP, não nos quânticos).
- `vqc` e `cv_gauss` na CPU (2 núcleos por execução); `cv` na GPU (duas execuções simultâneas).
- Uma só semente: serve para triagem, não para conclusão.

## 30/11/2026: quânticos, resultado da rodada 1 e diagnóstico
Rodada 1 (semente 1, 500 mil passos), saldo em partidas de 21 pontos (aleatório −20,8):

| agente | default | tuned (hiperparâmetros do MLP) |
|---|---|---|
| vqc | −21,0 | −20,1 |
| cv_gauss | −21,0 | −20,8 |
| cv | −21,0 | −20,8 |

Diagnóstico com experimentos curtos (scripts e saídas em `data/diagnostico_quantico/`, copiados do scratchpad; nada alterado em `src/`; semente única em todos):
- **Representação não é o problema principal.** Imitando o jogador por regra (aprendizado supervisionado, entropia cruzada, lr 1e-2/5e-2): vqc 81% de acerto e retorno +2,2; cv_gauss 87% e +2,2; cv 68% e +1,9 (só 500 passos). Referência: regra +2,7, aleatório −2,9.
- **Folga de ação minúscula.** Num MLP professor (retorno +4,1), diferença mediana entre as duas melhores ações = 0,0016 (p90 0,0056); desvio do Q entre estados = 0,11.
- **Regressão aos Q do professor (sem bootstrap), RMSE / concordância da ação gulosa:** mlp 0,034 / 0,70 (retorno +2,7 no melhor ponto); mlp_igual (93 par.) 0,090 / 0,61; vqc 0,075 / 0,32; cv_gauss 0,061 / 0,41 (10 mil passos); cv 0,078 / 0,36 (4 mil passos). Prever sempre a ação mais frequente daria 0,455. Retornos dos quânticos no nível aleatório.
- **Conflito valor x diferença entre ações.** Com peso extra nas diferenças entre ações, a concordância sobe (vqc 0,63 a 0,66; cv_gauss 0,64; cv 0,53 em 4 mil passos), mas o RMSE sobe para ≈ 0,11 (o valor do estado deixa de ser ajustado); com peso 30 o vqc volta a 0,36. Hipótese: cada ação tem leitura própria (qubits/modos separados) e precisa carregar V(s) e a vantagem; o MLP compartilha um tronco. Evidência indireta, não conclusiva.
- Perda TD no fim do treino: quânticos ≈ 1e-3; MLP ≈ 1e-4.

Tentativas que **não** funcionaram (retorno de 3 pontos ≈ −2,9 = aleatório; semente 0; configuração do MLP salvo indicação):
- vqc, saída reparametrizada Q = m + s(q − m), 100 mil passos: s = 0,1 divergiu (Q médio 34); s = 0,02 interrompido sem resultado.
- vqc com leitura dueling (V = média de ⟨Z_i⟩, 2 parâmetros a mais): regressão melhora (RMSE 0,060, concordância 0,51), DQN de 100 mil passos continua aleatório (também com ação repetida 6 e lr 3e-3/3e-2).
- Ação repetida por 6 quadros (muda a tarefa), 100 mil passos: MLP aprende já em 10 mil passos (saldo +6,6; regra +13,4); mlp_igual aprende parcialmente (−17,8 e −9,2, 2 sementes); vqc (lr 3,3e-4 e 3e-3) e cv_gauss (3e-3) continuam aleatórios.
- Controle clássico pequeno: mlp_igual, tuned, 500 mil passos, sementes 1 a 6 (protocolo normal): saldos −21,0, −21,0, −21,0, −20,3, **+6,6**, −20,1. Falhar em 1 semente não distingue os quânticos de um MLP do mesmo tamanho.

Busca de 50 mil passos (`run/ajuste_rapido.py`, semente 0, `data/ajuste50k_quantico/<agente>`):
- Atenção ao orçamento: a busca do MLP em `data/ajuste50k` usou **64** tentativas (40 + 24), não 48 (32 + 16).
- vqc, 48 tentativas: nenhuma aprendeu. Melhor (trial 28): select −2,58, test −2,74 (default −2,87; aleatório −2,94): lr 1,28e-3, lr_out 5,89e-2, lote 16, rede-alvo 50, clip 10, ε em 25 mil passos, warmup 500, γ 0,98, buffer 10 mil. Nas 32 primeiras configurações, o MLP teve 13 com select > −2,5; o vqc, 0.
- cv_gauss, **31 de 48** tentativas (só a 1ª rodada; trial 29 e a 2ª rodada interrompidos por tempo): nenhuma aprendeu (0 com select > −2,5; MLP nas mesmas configurações: 13). Melhor (trial 11): select −2,775, test −2,906: lr 4,8e-3, lr_out 1,82e-3, lote 32, rede-alvo 50, clip 1, ε em 35 mil passos, warmup 1000, γ 0,99, buffer 20 mil. Uma busca anterior com 3 processos foi abortada com 4 tentativas (lenta) e sobrescrita.
- cv: busca **não feita** (estimativa ≈ 5 h na GPU com 2 processos).
- Conclusão provisória: nos limites testados, ajuste de hiperparâmetros não fez os quânticos aprenderem. Isso não demonstra que não possam aprender (1 semente de busca, 50 mil passos, leitura e codificação fixas).

Propostas (**não aplicadas**; mudam o protocolo e teriam de valer para todos os agentes, MLP inclusive): policy gradient (item 5 do PLANO; o objetivo atua direto sobre a diferença entre ações, como na imitação que funcionou); retorno de n passos; leitura dueling (sozinha não bastou em 100 mil passos); várias sementes do `mlp_igual` como referência de mesmo tamanho.

## 30/11/2026: quânticos, rodada 2 (semente 1, 500 mil passos, melhores configurações da busca)
`data/experimentos_busca_q/`, CPU, 2 núcleos por execução. Flags nos arquivos `.json` de cada execução.

| agente | saldo (21 pontos) | tempo |
|---|---|---|
| vqc (trial 28 da busca) | −21,0 | 16 min |
| cv_gauss (trial 11, busca incompleta) | −21,0 | 45 min |
| cv | não relançado (sem busca) | |

Nível aleatório, como na rodada 1. Otimização encerrada sem resultado bom para os quânticos.
