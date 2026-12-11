# Checkpoints dos Modelos Treinados

Todos os checkpoints finais avaliados no Capítulo IV do TCC estão incluídos diretamente neste diretório (~2,2 MB no total).

| Arquivo | Agente no TCC | Arquitetura | Parâmetros | Atualização | Tamanho | SHA-256 (prefixo) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `ppo_base.pt` | **PPO-Base** | MLP `244 → 256 → 256 → (16 + 1)` | 132.881 | 40.800 | 524 KB | `7ee0fb81a60c8c97` |
| `ppo_pool.pt` | **PPO-Pool** | MLP `244 → 256 → 256 → (16 + 1)` | 132.881 | 15.500 | 524 KB | `e13c1e3451aa2925` |
| `explorador_rl.pt` | **Explorador-RL** | MLP `244 → 256 → 256 → (16 + 1)` | 132.881 | 54.800 | 523 KB | `ed887cd9c40585b7` |
| `ppo_inverso.pt` | **PPO-Inverso** | MLP `244 → 256 → 256 → (16 + 1)` | 132.881 | 46.300 | 523 KB | `6d32e1c4f03ef324` |
| `deepcfr.pt` | **Deep CFR** | MLP `119 → 128 → 128 → 9` | 33.033 | melhor | 132 KB | `608bcfc49db02da0` |

## Descrição

- **`ppo_base.pt` (`PPO-Base`)**: autojogo PPO vetorizado em GPU (RTX 3090, 131.072 ambientes paralelos, 8 h), usado como política base principal e como base para a busca 1-ply (`PPO-Base + Busca`).
- **`ppo_pool.pt` (`PPO-Pool`)**: autojogo PPO com pool histórico de adversários e regularização KL (*magnet*).
- **`explorador_rl.pt` (`Explorador-RL`)**: melhor resposta aproximada treinada por PPO (12,3 h) contra o `PPO-Base` congelado.
- **`ppo_inverso.pt` (`PPO-Inverso`)**: política treinada com sinal de recompensa invertido (`--sign -1`), usada como ponto de calibração na extremidade superior da escala de exploitabilidade.
- **`deepcfr.pt` (`Deep CFR`)**: rede de política média treinada via Deep CFR (OpenSpiel, CPU) no jogo completo de 3 cartas e 4 níveis de aposta, carregada no simulador vetorizado por meio de `src/deepcfr_adapter.py`.
