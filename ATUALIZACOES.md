# Relatório de atualizações

O que mudou em cada commit, em linguagem simples, para quem acompanha o projeto.
Mais recente em cima. Formato e regras: skill `registrar-atualizacao` (o agente `escriba` mantém este arquivo).

## 2026-11-30 (10ª rodada): PPO e frame skip

| Commit | O que mudou | Arquivos principais |
|---|---|---|
| (este commit) | Treino passa de DQN para **PPO**; o Pong passa a decidir **a cada 4 quadros** (resultados anteriores não são comparáveis). Ablação do MLP: rede maior e RMSProp não ajudam; frame skip leva o DQN a +16,9. Com PPO (5 sementes): MLP +7,5, CV Kerr −7,2, CV gaussiano −13,2, MLP pequeno −19,2, VQC −19,7. Artigo atualizado (siglas, fluxo, suplemento). | `src/rl/ppo.py`, `games/pong/env.py`, `src/experimentos.py`, `run/`, `paper/` |

## 2026-11-30 (9ª rodada): agentes quânticos com DQN (registro de resultado negativo)

| Commit | O que mudou | Arquivos principais |
|---|---|---|
| (este commit) | Quânticos no protocolo de 21 pontos (semente 1, 500 mil passos): **nenhum aprendeu** (saldo −21,0 a −20,1; aleatório −20,8), com configuração padrão, a ajustada no MLP e a de busca própria (busca incompleta no CV gaussiano, ausente no CV com Kerr). Diagnósticos e CPU x GPU no diário. | `data/`, `docs/DIARIO_OTIMIZACAO.md` |

## 2026-11-29 (8ª rodada): protocolo comparável à literatura e MLP

| Commit | O que mudou | Arquivos principais |
|---|---|---|
| (este commit) | **Teste final do Pong em partidas de 21 pontos** (saldo −21 a +21), com níveis de sucesso fixados antes dos treinos; treino do Pong passa a 500 mil passos (**resultados antigos de 100 mil passos não são comparáveis**). **MLP, 10 sementes:** padrão −9,7 e ajustado −0,9 de saldo (regra: +10,1; literatura: +15). Aprende acima do aleatório, mas é instável entre sementes. Inclui a busca de hiperparâmetros de 10 e 50 mil passos e o diário de otimização. | `src/avaliacao.py`, `src/experimentos.py`, `run/`, `data/`, `paper/main.tex`, `docs/DIARIO_OTIMIZACAO.md` |

## 2026-11-27 (7ª rodada): MLP validado e ajuste do otimizador

| Commit | O que mudou | Arquivos principais |
|---|---|---|
| (este commit) | **MLP validado com treino completo** (100 mil passos): no Snake sobe de −1,0 para ~17 pontos (referência por regra: 18,3); no Pong aprendia, mas de forma instável. **Falha corrigida:** a avaliação gulosa a cada 5000 passos, prometida no artigo, estava desligada. **Ajuste:** no Pong, taxa de aprendizado `1e-3` → `3e-4` (média das últimas avaliações −0,88 → +0,66; atualizar a rede-alvo mais devagar piorou). Snake ficou em `1e-3` (diferença dentro do ruído). Varredura gravada em `data/ajuste/` e na tabela S6 do suplemento. **Ressalva:** só o MLP foi ajustado; os agentes quânticos não. Novos: `run/resumo_treino.py` (resumo curto dos treinos, para colar numa conversa) e `--set chave=valor` no `run/treinar.py`. | `src/experimentos.py`, `run/treinar.py`, `run/resumo_treino.py`, `data/ajuste/`, `paper/main.tex` |

## 2026-11-27 (6ª rodada): artigo com Material Suplementar

| Commit | O que mudou | Arquivos principais |
|---|---|---|
| (este commit) | **Artigo reorganizado.** O corpo traz só as ideias: os jogos, o que cada agente faz, o fluxo do treino em 4 passos sem números, e os resultados (descrição qualitativa a escrever + gráficos). Todo o detalhe técnico foi para o **Supplementary Material** no fim (S1 máquina e software, S2 jogos, S3 modelos com camadas, registros, inicialização, taxas e nº de parâmetros, S4 simulação CV/cvjax, S5 algoritmo e hiperparâmetros, S6 estatística, S7 custo). As tabelas do suplemento são geradas do código (`run/tabelas_suplementares.py` → `paper/supp/`). Pontuações de referência dos jogadores por regra e aleatório agora vêm de script (`data/referencia/baselines.csv`), e a máquina da medição de custo é salva em `data/custo/maquina.json`. PDF: 14 páginas, sem erros nem avisos. | `paper/main.tex`, `paper/supp/`, `run/tabelas_suplementares.py`, `src/maquina.py` |

## 2026-11-27 (5ª rodada): artigo compilado

| Commit | O que mudou | Arquivos principais |
|---|---|---|
| (este commit) | O artigo compila sem erros nem avisos (pdflatex + bibtex, 11 páginas). A tabela 1 saía da margem e passou a ter colunas fixas. O marcador "a conferir" das referências passou de `note` (que aparecia no PDF como "check") para `checknote`, que o BibTeX ignora; a regra no `CLAUDE.md` e nas skills foi atualizada. | `paper/main.tex`, `paper/references.bib`, `CLAUDE.md` |

## 2026-11-27 (4ª rodada): cvjax em repositório próprio

| Commit | O que mudou | Arquivos principais |
|---|---|---|
| (este commit) | A biblioteca `cvjax` foi publicada em <https://github.com/GubioGL/cvjax> (branch `main`, com o histórico via `git subtree`). README dela com instalação pelo GitHub, versões fixadas para os testes e `.gitignore`. README do Pong-gamer explica como sincronizar. | `libs/cvjax/README.md`, `libs/cvjax/pyproject.toml`, `README.md` |

## 2026-11-27 (3ª rodada): rede CV com Kerr e biblioteca cvjax

| Commit | O que mudou | Arquivos principais |
|---|---|---|
| (este commit) | Documentação, referências (incluindo o artigo de regressão do autor) e este relatório. Os testes da `cvjax` entram no `pytest` do projeto (38 no total). | `README.md`, `docs/PLANO.md`, `referencias/ARTIGOS.md` |
| `4b06367` | **Artigo:** seção nova sobre o treino (passo a passo do DQN), o que entra e sai de cada rede, figura do fluxo jogo → rede → ação, seção CV reescrita para a rede com Kerr. Tabela de custo gerada do CSV. | `paper/main.tex`, `paper/tab_custo.tex`, `run/figuras_artigo.py` |
| `cf342e4` | **Agente `cv` com Kerr** nos jogos (2 números por modo, um modo por ação, leitura ⟨x̂⟩). O agente gaussiano antigo virou `cv_gauss` (ablação). | `src/agentes/cvfock.py`, `src/experimentos.py` |
| `d2e4ce6` | **Biblioteca `cvjax`:** rede neural quântica CV (`CVNeuralNetLayers` do PennyLane) na base de Fock, em JAX, com elementos de matriz exatos e testes contra PennyLane e The Walrus. Créditos: PennyLane, Strawberry Fields, The Walrus, CV-QuForge (Tiago) e QuIara (Tiago e Alexandre). | `libs/cvjax/` |

**Por quê:** o agente CV anterior só tinha portas gaussianas, sem a não linearidade Kerr da rede de Killoran et al. A camada do PennyLane com Kerr precisa de um dispositivo de Fock que não funciona mais com o PennyLane atual (`pennylane-sf` exige `pennylane<0.30`), por isso a biblioteca própria.
**Atenção:** o agente CV com Kerr é o mais caro (Pong 28 ms/passo, Snake 110 ms/passo em CPU).
**Próximos passos:** acelerar o CV no Snake (otimizador-de-desempenho); revisão física dos três circuitos (fisico-revisor); rodar as sementes.

## 2026-11-27 (2ª rodada): cobrinha, agentes quânticos e rascunho do artigo

| Commit | O que mudou | Arquivos principais |
|---|---|---|
| (este commit) | README e este relatório atualizados. | `README.md`, `ATUALIZACOES.md` |
| `8661220` | **Rascunho do artigo** com estrutura completa e equações. Figuras reais: os dois jogos, os dois circuitos e o custo medido por passo. Figuras de resultados **ilustrativas** (dados sintéticos, com marca d'água), mostrando a comparação que queremos fazer. | `paper/main.tex`, `run/figuras_artigo.py`, `run/medir_custo.py` |
| `e62db01` | **Agentes de IA:** DQN único para todos, circuito variacional de **qubits**, rede quântica de **variáveis contínuas** (gaussiana) e duas redes clássicas. Tudo em PennyLane + JAX; o simulador CV foi conferido contra o PennyLane. Script de treino. | `src/rl/dqn.py`, `src/agentes/`, `run/treinar.py` |
| `4408f0a` | **Jogo da cobrinha** jogável e como ambiente de IA (4 ações, 8 números de observação), com o mesmo visual retrô. | `games/snake/`, `cobrinha.py` |
| `eb24548` | **Pong com visual retrô** de fliperama: fundo preto, peças brancas, placar em blocos, bipes. O fundo verde continua com `--tema campo`. | `games/retro.py`, `games/pong/play.py` |
| `70eac76` | Pesquisa no GitHub de agentes e skills: 6 skills copiadas (PennyLane, estatística, figuras, escrita, revisão por pares, desempenho) e 4 agentes novos (RL, desempenho, estatística, revisão). | `.claude/`, `docs/agentes/FONTES-EXTERNAS.md` |

**Por quê:** ter os dois jogos e os três tipos de agente prontos para treinar, e o artigo estruturado antes dos experimentos.
**Mudança de plano:** o backend numérico passou de PyTorch para **JAX**. O servidor do PyTorch para CPU estava bloqueado no ambiente de desenvolvimento, e o JAX instala em CPU pelo PyPI e acelera os circuitos no PennyLane.
**Próximos passos:** revisão do `fisico-revisor` nos dois circuitos; validar que o MLP aprende num treino completo; rodar 5–10 sementes por agente; trocar as figuras ilustrativas pelas reais.

## 2026-11-27: Organização do projeto e Pong terminado

| Commit | O que mudou | Arquivos principais |
|---|---|---|
| (este commit) | Plano de pesquisa, README novo e este relatório. | `docs/PLANO.md`, `README.md`, `ATUALIZACOES.md` |
| `e5a02e3` | **Pong terminado.** Regras separadas da janela, para servir de ambiente de IA (3 ações, observação de 6 números). Corrigidos: caminhos de imagem do Windows, raquete que pulava, bola que grudava, raquete da CPU saindo da tela. Novidades: ângulo da bola, aceleração, níveis da CPU, telas de início/pausa/fim, partida até 7, fundo do campo, agente "seguidor", 9 testes. | `games/pong/env.py`, `games/pong/play.py`, `tests/` |
| `b0e05b0` | Equipe de 8 subagentes do Claude Code, 6 skills e o comando `/maestro`. Cada agente usa o modelo mais barato que resolve a tarefa (Haiku/Sonnet/Opus). | `.claude/`, `CLAUDE.md`, `.mcp.json` |
| `e4abc7d` | Lista anotada de 32 artigos sobre agentes quânticos em jogos, comparações com redes clássicas, fundamentos e baselines, com o `.bib` para o artigo. | `referencias/ARTIGOS.md`, `paper/references.bib` |
| `f9247ed` | Estrutura do `paper-template`: `src/`, `run/`, `data/`, `paper/` (LaTeX com sincronização Overleaf). | `paper/main.tex`, `src/paths.py`, `.github/` |

**Por quê:** preparar o repositório para comparar agentes quânticos variacionais e redes neurais clássicas em Pong e Snake, com as fontes reunidas e o fluxo de trabalho organizado.
**Próximos passos:** jogo Snake (fase 1); DQN + rede clássica (fase 2); agente quântico (fase 3). Ver `docs/PLANO.md`.
