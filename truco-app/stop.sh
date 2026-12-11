#!/usr/bin/env bash
# Para instâncias em segundo plano do servidor do truco-app.
pgrep -af "truco-app.*server.py|python.*server.py" | grep -v "pgrep" | awk '{print $1}' | xargs -r kill
echo "stopped"
