# truco-app — Mesa Interativa de Truco Goiano

Aplicação web (FastAPI + WebSocket) para jogar Truco Goiano 2v2 no navegador ou celular contra todos os agentes treinados neste TCC (`PPO-Base`, `PPO-Pool`, `Explorador-RL`, `PPO-Inverso`, `Deep CFR`, `PPO-Base + Busca` e heurísticas).

## Como executar

Instale as dependências a partir da raiz do repositório (`pip install -r requirements.txt`) e execute:

```bash
cd truco-app
./run.sh
# ou diretamente:
python3 server.py
```

Acesse `http://localhost:8765`, informe seu nome, clique em **Criar mesa**, escolha um assento e compartilhe o QR code / link de convite. O número de rollouts da busca em tempo de teste (`PPO-Base + Busca`, requer GPU CUDA) pode ser ajustado via variável de ambiente `SEARCH_K` (padrão `1024`).

## Estrutura

- `server.py` — servidor FastAPI + WebSocket (salas em memória, QR code via `segno`).
- `game.py` — lógica de sala (4 assentos, `VecTruco(n=1)` por mão, naipes cosméticos, modo técnico/espectador).
- `bots.py` — carregamento sob demanda dos checkpoints em `../checkpoints/` usando `../src/`.
- `db.py` — registro automático de mãos e decisões em `data/games.db` (SQLite, ignorado pelo Git).
- `static/` — frontend sem build (`index.html`, `app.js`, `style.css`, `cardmeister.min.js`).
