#!/bin/zsh
set -eu
cd "${0:A:h}"
url=http://127.0.0.1:8765
if curl -fsS --max-time 2 "$url/health" 2>/dev/null | grep -q 'llada-live-mlx'; then
  open "$url"
  exit 0
fi
if [[ ! -x .venv/bin/python || ! -f models/LLaDA3.0-Live-MLX-8bit/thinker/model.safetensors || ! -f models/LLaDA3.0-Live-MLX-8bit/talker/model.safetensors ]]; then
  echo 'Follow README.md to install the runtime and download the model first.'
  exit 1
fi
(
  for n in {1..80}; do
    if curl -fsS --max-time 1 "$url/health" 2>/dev/null | grep -q 'llada-live-mlx'; then
      open "$url"
      exit 0
    fi
    sleep 0.25
  done
) &
exec .venv/bin/python -m llada_live_mlx serve
