# Aprendizado por Reforço e Busca em Tempo de Teste para o Truco Goiano

**Construção de um benchmark de exploitabilidade e de um agente competitivo de baralho completo**

Repositório oficial de código, checkpoints treinados, dados experimentais e aplicação interativa do Trabalho de Conclusão de Curso (TCC) em Ciência da Computação — **Instituto de Informática, Universidade Federal de Goiás (INF/UFG), 2026**.

- **Autor:** Gustavo Ribeiro Moura
- **Orientador:** Prof. Lucas Araújo Pereira

---

## Visão Geral

O Truco Goiano 2v2 de baralho completo (27 cartas com manilhas fixas, 3 cartas por jogador e escada de apostas `1 → 3 → 6 → 9 → 12`) é um jogo de informação imperfeita com milhões de conjuntos de informação, onde métodos tabulares exatos (como CFR) tornam-se inviáveis. Este repositório entrega:

1. **Simulador de referência (`src/truco_2v2.py`) e simulador vetorizado em PyTorch/GPU (`src/truco_vec.py`)**, validados passo a passo por 25 testes automatizados (`tests/test_truco_vec.py`).
2. **Benchmark de exploitabilidade**, combinando *Local Best Response* (LBR) com filtragem bayesiana exata de crenças (`src/lbr.py`, `src/lbr_vec.py`), torneio todos-contra-todos espelhado por assento (`src/eval_laptop.py`) e um explorador neural treinado por RL (`Explorador-RL`).
3. **Treinamento de autojogo PPO em GPU (`src/ppo_selfplay.py`)**, produzindo os agentes `PPO-Base`, `PPO-Pool`, `Explorador-RL` e `PPO-Inverso`, além de um adaptador para `Deep CFR` (`src/deepcfr_adapter.py`).
4. **Busca bayesiana 1-ply em tempo de teste (`src/search_vec.py`)**, que reduz a exploitabilidade do `PPO-Base` para LBR negativo (`−58 ± 24 mp/d`) e neutraliza o `Explorador-RL` em ~51 ms por jogada em GPU de notebook (RTX 3050).
5. **Aplicação web interativa (`truco-app/`)**, permitindo jogar 2v2 no navegador ou celular contra todos os agentes do TCC.

---

## Estrutura do Repositório

```text
.
├── src/
│   ├── truco_2v2.py           # Simulador de referência em Python puro (fonte da verdade das regras)
│   ├── truco_vec.py           # Simulador vetorizado em PyTorch (CPU/GPU)
│   ├── lbr.py                 # Motor sequencial de LBR e atualização bayesiana de crenças
│   ├── lbr_vec.py             # LBR vetorizado em GPU, crenças em lote e políticas heurísticas
│   ├── ppo_selfplay.py        # Treinador PPO (autojogo, pool+KL, explorador RL e PPO-Inverso)
│   ├── search_vec.py          # Busca bayesiana 1-ply em tempo de teste (argmax / bayes / softmax)
│   ├── eval_laptop.py         # Avaliação de precisão: LBR (com decomposição) e round-robin espelhado
│   ├── deepcfr_adapter.py     # Adaptador para inferência do Deep CFR no simulador vetorizado
│   ├── simple_truco.py        # Porte do jogo reduzido para OpenSpiel
│   ├── victor_original.py     # Implementação de referência anterior (equivalência de regras)
│   └── test_equivalence.py    # Teste de equivalência exata (DFS) vs. implementação de referência
├── scripts/
│   ├── truco_hu.py            # Contagem exata da árvore do Truco 1v1 (heads-up)
│   ├── estimate_2v2.py        # Estimativa estratificada do número de infosets no 2v2
│   ├── count_public.py        # Contagem exata de estados e histórias públicas no 2v2
│   └── real_sample.py         # Amostragem de subproblemas reais por mão no 2v2
├── tests/
│   └── test_truco_vec.py      # 25 testes cruzados (VecTruco vs. truco_2v2, simetria, vazamento, GPU)
├── checkpoints/               # 5 checkpoints finais do TCC (~2,2 MB no total)
│   ├── ppo_base.pt            # PPO-Base (132.881 parâmetros)
│   ├── ppo_pool.pt            # PPO-Pool (132.881 parâmetros)
│   ├── explorador_rl.pt       # Explorador-RL (132.881 parâmetros)
│   ├── ppo_inverso.pt         # PPO-Inverso (132.881 parâmetros)
│   └── deepcfr.pt             # Deep CFR (33.033 parâmetros)
├── truco-app/                 # Mesa interativa FastAPI + WebSocket (jogue contra os agentes)
├── results/                   # JSON/JSONL compactos que sustentam tabelas e figuras do Cap. IV
└── figures/
    └── make_thesis_figures.py # Regera todas as 10 figuras oficiais do TCC em PT-BR (300 DPI)
```

---

## Instalação

Requer Python 3.10+ e PyTorch (CPU ou CUDA). Para treinamento PPO em larga escala e busca interativa rápida, recomenda-se GPU NVIDIA com CUDA.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Nota sobre o OpenSpiel:** apenas `src/simple_truco.py` e `src/test_equivalence.py` requerem `open_spiel`. Toda a suíte principal do 2v2 (testes, LBR, PPO, busca 1-ply, `deepcfr_adapter.py` e `truco-app`) funciona apenas com PyTorch.

---

## Como Executar

### 1. Rodar os 25 testes de verificação do simulador

```bash
python3 -m pytest -v tests/test_truco_vec.py
```

Verifica equivalência passo a passo entre `VecTruco` e `truco_2v2`, cobertura completa de estados terminais e empates, simetria espelhada entre duplas, ausência de vazamento de cartas adversárias nas observações, máscara de ações legais e consistência CPU/GPU.

### 2. Avaliar LBR e Round-Robin Espelhado

Os valores são reportados em **milipontos por mão (`mp/d`)**, com intervalo de confiança de 95%.

```bash
# LBR de precisão (ambos os assentos + decomposição de vazamento)
python3 src/eval_laptop.py --mode lbr \
  --policies checkpoints/ppo_base.pt,checkpoints/ppo_pool.pt,deepcfr,maxcard \
  --pairs 2048 --device cuda

# Torneio todos-contra-todos espelhado (use --device cpu se não tiver GPU)
python3 src/eval_laptop.py --mode roundrobin \
  --policies checkpoints/ppo_base.pt,checkpoints/ppo_pool.pt,checkpoints/explorador_rl.pt,deepcfr,trucorunner,maxcard,random \
  --games 8192 --include_self --device cuda
```

### 3. Executar a Busca Bayesiana 1-Ply em Tempo de Teste

```bash
python3 src/search_vec.py \
  --blueprint checkpoints/ppo_base.pt \
  --K 16 64 256 1024 \
  --rules argmax bayes:3 bayes:30 \
  --games 4096 --device cuda
```

### 4. Treinar Agentes com PPO em GPU

```bash
# Autojogo PPO-Base (reduza --n_envs conforme a VRAM disponível)
python3 src/ppo_selfplay.py \
  --run meu_ppo_base --n_envs 32768 --device cuda --minutes 15

# Treinar um Explorador-RL contra o PPO-Base congelado
python3 src/ppo_selfplay.py \
  --run meu_explorador --frozen_opp checkpoints/ppo_base.pt \
  --pool_frac 1.0 --baseline_frac 0.0 --n_envs 32768 --device cuda --minutes 30
```

### 5. Jogar na Aplicação Interativa (`truco-app`)

```bash
cd truco-app
./run.sh
# Acesse http://localhost:8765 no navegador
```

### 6. Reproduzir as 10 Figuras do TCC

```bash
python3 figures/make_thesis_figures.py
# Figuras salvas em figures/out/ (PNG, 300 DPI)
```

---

## Resumo dos Resultados Principais (Capítulo IV)

Todos os valores abaixo estão em **milipontos por mão (`mp/d`)** com IC 95% (LBR menor indica menor exploitabilidade; no round-robin, maior é melhor).

| Agente | LBR Mão | LBR Pé | LBR Média | Round-Robin (média vs. 8 op.) | Taxa de Vitória |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **PPO-Base + Busca** (*K*=1.024, `argmax`) | `82 ± 32` | `−198 ± 34` | **`−58 ± 24`** | *+394 ± 31 vs. PPO-Base* | — |
| **PPO-Base** | `290 ± 55` | `99 ± 57` | **`194 ± 40`** | `+1.521` | 61,1% |
| **PPO-Pool** | `314 ± 54` | `108 ± 55` | **`211 ± 39`** | **`+1.577`** | 61,3% |
| *MaxCard-Fold* *(régua exata)* | `1.000` | `1.000` | `1.000 ± 0` | — | — |
| *TrucoRunner* | `948 ± 54` | `1.290 ± 58` | `1.119 ± 39` | `−237` | 37,0% |
| **Explorador-RL** *(melhor resposta a PPO-Base)* | `1.334 ± 84` | `1.228 ± 87` | `1.281 ± 61` | `+573` *(+356 vs. PPO-Base)* | 52,5% |
| *MaxCard* | `1.906 ± 72` | `1.812 ± 75` | `1.859 ± 52` | `−530` | 45,2% |
| **Deep CFR** | `2.869 ± 181` | `1.731 ± 151` | `2.300 ± 118` | `+263` | 50,6% |
| *Random* | `3.036 ± 218` | `2.792 ± 242` | `2.914 ± 163` | `−324` | 57,7% |
| **PPO-Inverso** *(calibração)* | `3.139 ± 94` | `3.888 ± 111` | `3.514 ± 73` | `−1.551` | 20,8% |
| *Maniac* | `5.871 ± 257` | `6.589 ± 281` | `6.230 ± 190` | `−1.293` | 63,9% |

**Principais conclusões:**
- **Validação do benchmark:** o LBR de 1 passo ordena corretamente a escada de políticas, mas é um limitante inferior frouxo para o `PPO-Base` (`194 mp/d` vs. `+356 ± 35 mp/d` obtidos pelo `Explorador-RL` puro e `+605 ± 72 mp/d` pelo `Explorador-RL` equipado com busca 1-ply).
- **Efeito da busca em tempo de teste:** adicionar busca bayesiana 1-ply sobre `PPO-Base` atinge teto de ~`+420 mp/d` contra a política base, derruba o LBR para `−58 ± 24 mp/d` (`K=1.024`) e reduz o ganho do `Explorador-RL` de `+356` para `+4 ± 60 mp/d` (`K=4.096`), mantendo latência interativa de `51–76 ms/jogada` na RTX 3050 para `K ≤ 1.024`.
- **Assimetria estrutural de assento:** em políticas fortes, ser **pé** (assento 1, que age por último na 1ª vaza) confere vantagem informacional consistente (~`111 mp/d` em autojogo do `PPO-Base`).

---

## Licença

Distribuído sob a licença [MIT](LICENSE).
