#!/bin/bash
# 1-minute probe: can we actually start a container on a 4x4090D (4:q) node?
# The single-GPU 4090 request lands on G136 where docker is denied for us.
set -uo pipefail
echo "[probe] host=$(hostname) date=$(date -u +%FT%TZ)"
echo "[probe] id=$(id)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
startdocker -P /ghome/zhaojy -D /gdata1/zhaojy/ \
  -u "--shm-size 8G -e HOME=/gdata1/zhaojy -e USER=zhaojy -e LOGNAME=zhaojy" \
  -c "hostname; python3 -c 'import torch;print(\"torch\",torch.__version__,\"cuda\",torch.cuda.device_count())'" \
  bit:5000/xiongzw_py310_torch26
echo "[probe] startdocker exit=$?"
