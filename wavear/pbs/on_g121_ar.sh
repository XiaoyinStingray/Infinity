#!/bin/bash
# Like tools/on_g121.sh, but with a distinct container name so it can coexist
# with another `zhaojy` container (e.g. a running dataset build).
# startdocker derives the name from $PBS_JOBID, hence the override.
#   ssh G121 bash <this file> bash /ghome/zhaojy/tasks/Infinity/wavear/pbs/gate0_env.sh
set -u
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export PBS_JOBID=${PBS_JOBID:-_ar}
IMG=${IMG:-bit:5000/xiongzw_py310_torch26}
PROXY=${PROXY:-http://202.38.69.70:3129}
[ $# -ge 1 ] || { echo "usage: $0 <cmd...>"; exit 2; }
exec /usr/local/sbin/startdocker \
  -P /ghome/zhaojy -D /gdata1/zhaojy/ \
  -u "--shm-size 32G -e HOME=/gdata1/zhaojy -e USER=zhaojy -e LOGNAME=zhaojy -e http_proxy=$PROXY -e https_proxy=$PROXY -e no_proxy=bit,127.0.0.1,localhost -v /gdata/public:/gdata/public:ro" \
  -c "$*" "$IMG"
