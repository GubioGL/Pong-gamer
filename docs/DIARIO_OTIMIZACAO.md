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
