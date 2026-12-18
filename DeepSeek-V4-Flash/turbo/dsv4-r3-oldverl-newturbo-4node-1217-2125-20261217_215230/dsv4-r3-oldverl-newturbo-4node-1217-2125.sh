#!/bin/bash
set -o pipefail

# Save CANN plog before any Ray/CANN/NPU initialization.
export ASCEND_PROCESS_LOG_PATH="/efs_rl/y00943488/v4-turbo/log/dsv4-r3-oldverl-newturbo-4node-1217-2125-device/$(date -u -d '+8 hours' +'%Y%m%d_%H%M%S')/${HOSTNAME:-unknown}"
mkdir -p "${ASCEND_PROCESS_LOG_PATH}" || exit 1
echo "[device-log] ${ASCEND_PROCESS_LOG_PATH}"

ray stop --force || true

set -x 
CANN_DIR=/usr/local/Ascend
source $CANN_DIR/ascend-toolkit/set_env.sh
set +u
source $CANN_DIR/nnal/atb/set_env.sh --cxx_abi=1
set -u
# export PYTHONPATH="${PYTHONPATH:-}"
export FSDP_TURBO_REPO=/efs_rl/y00943488/v4-turbo/FSDPTurbo_cp_0_merge_new_1127_rebuild
export VERL_DIR=/efs_rl/y00943488/v4-turbo/verl-r3-oldverl-newturbo-1217-2125
export PYTHONPATH=/vllm:${PYTHONPATH}
export PYTHONPATH=/efs_rl/y00943488/v4-turbo/vllm-ascend-async-portfix-1213:${PYTHONPATH}
export PYTHONPATH=${VERL_DIR}:${FSDP_TURBO_REPO}:${PYTHONPATH}
export VLLM_USE_V2_MODEL_RUNNER=1
echo "[R3] VLLM_USE_V2_MODEL_RUNNER=${VLLM_USE_V2_MODEL_RUNNER} PYTHONPATH=${PYTHONPATH}"

# Keep the child launcher and Ray workers on the same source trees as this
# outer launcher; PYTHONPATH alone is not sufficient when the child derives
# WORKING_DIR and runtime_env from VERL_DIR.

export MEMORY_LOG_PATH="/efs_rl/y00943488/v4-turbo/log/memory/$(date -u -d '+8 hours' +'%Y%m%d_%H%M%S')"
export VERL_HOST_MEMORY_DEBUG="${VERL_HOST_MEMORY_DEBUG:-0}"
export VERL_HOST_MEMORY_DEBUG_MAX_UPDATES="${VERL_HOST_MEMORY_DEBUG_MAX_UPDATES:-0}"
export VERL_HOST_MEMORY_DEBUG_INTERVAL="${VERL_HOST_MEMORY_DEBUG_INTERVAL:-2}"
export VERL_HOST_MEMORY_DEBUG_DIR="${VERL_HOST_MEMORY_DEBUG_DIR:-${MEMORY_LOG_PATH}}"
# check model and data
# export FSDPTURBO_ROOT=/efs_rl/z00886395/codes/FSDPTurbo
echo "===================================================="

# get node_ip and socket_name
export LOCAL_IP=$(hostname -I | awk '{print $1}')
export SOCKET_IFNAME="$(python3 -c 'import os,psutil,socket; ip=os.environ["LOCAL_IP"]; print(next(iface for iface,addrs in psutil.net_if_addrs().items() for addr in addrs if addr.family==socket.AF_INET and addr.address==ip))')"

export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
echo "[info] IFACE=${GLOO_SOCKET_IFNAME}"
export VERL_LOGGING_LEVEL=INFO
# CANN_DIR=/usr/local/Ascend
# source $CANN_DIR/ascend-toolkit/set_env.sh
# source $CANN_DIR/nnal/atb/set_env.sh
export TRANSFORMERS_VERBOSITY=error
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES='true'
export CUDA_DEVICE_MAX_CONNECTIONS="1"
export VLLM_USE_V1="1"
export HCCL_CONNECT_TIMEOUT="600"
export HCCL_EXEC_TIMEOUT="600"
export RAY_DEDUP_LOGS="1"
export VLLM_ASCEND_ENABLE_NZ="0"
export VLLM_ALL2ALL_BACKEND="flashinfer_all2allv"
# Training uses concurrent FSDP/TP/EP communicators. Avoid the global AIV
# path implicated in the step-2 MoE AllToAllV timeout (20260928_141937).
# Set this before ray start on EVERY node; existing Ray workers must restart.
# export HCCL_OP_EXPANSION_MODE="AI_CPU"
# echo "[info] HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE} (training communication)"
export SWE_REX_LOG_STREAM_LEVEL="ERROR"
unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY
export HYDRA_FULL_ERROR=1

export HF_DEACTIVATE_ASYNC_LOAD=0
export RAY_DEBUG=0
export RAY_DEBUG_POST_MORTEM=0
export ASCEND_LAUNCH_BLOCKING=0
export ASCEND_RT_VISIBLE_DEVICES='0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15'
#TASK_QUEUE_ENABLE，下发优化，图模式设置为1，非图模式设置为2
export TASK_QUEUE_ENABLE=1
export HCCL_ASYNC_ERROR_HANDLING=0
export GLOO_CONNECT_TIMEOUT=600
# HCCL socket ranges are assigned per node after NODE_RANK is known.
export HCCL_BUFFSIZE=200
export HCCL_ENTRY_LOG_ENABLE=1
export HCCL_DEBUG=INFO
export CPU_AFFINITY_CONF=1
export PYTORCH_NPU_ALLOC_CONF="max_split_size_mb:2048"
export PYTHONUNBUFFERED=1
export RAY_memory_usage_threshold=0.99
## VLLM AND CUSTOM
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600

# export ASCEND_PROCESS_LOG_PATH="/efs_rl/l00870118/run_glm52_pp8/process_logs_32/$(date -u -d '+8 hours' +'%Y%m%d_%H%M%S')"

# git -C /verl apply /efs_rl/l00870118/run_glm52_pp8/0001-apply-vllm-patch.patch

RAY_PORT=6379

# ModelArts injected envs:
NNODES="${MA_NUM_HOSTS:-1}"
NODE_RANK="${VC_TASK_INDEX:-0}"
export NNODES NODE_RANK

# Pick the first host as head
HEAD_HOST="${VC_WORKER_HOSTS%%,*}"

# Use the same explicit authentication mode and private token on every node.
# The platform job ID isolates credentials from other jobs. Never print the token.
set +x
unset RAY_AUTH_TOKEN
export RAY_AUTH_MODE=token
RAY_AUTH_TOKEN_PATH="$(python3 - <<'PY_RAY_AUTH'
import hashlib
import os
from pathlib import Path
import secrets
import tempfile
import time

job = os.environ.get("MA_JOB_NAME") or os.environ.get("MA_HJ_NAME") or os.environ.get("VC_WORKER_HOSTS")
if not job:
    raise SystemExit("[ray-auth] platform job identity is missing")
base = Path("/efs_rl/z00886395/shell/dsv4/.ray-auth")
job_dir = base / hashlib.sha256(job.encode()).hexdigest()
token_path = job_dir / "auth_token"
ready_path = job_dir / "head-started"
if int(os.environ["NODE_RANK"]) == 0:
    base.mkdir(mode=0o700, exist_ok=True)
    job_dir.mkdir(mode=0o700, exist_ok=True)
    job_dir.chmod(0o700)
    ready_path.unlink(missing_ok=True)
    # Publish once per job, atomically; retries retain the same credentials.
    fd, tmp = tempfile.mkstemp(prefix=".token-", dir=job_dir)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(secrets.token_hex(32) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp, token_path)
        except FileExistsError:
            pass
        token_path.chmod(0o600)
    finally:
        os.unlink(tmp)
else:
    # Startup synchronization only: the head publishes this after ray start.
    deadline = time.monotonic() + 600
    while not (token_path.is_file() and ready_path.is_file()):
        if time.monotonic() >= deadline:
            raise SystemExit("[ray-auth] timed out waiting for head startup and shared token")
        time.sleep(1)
print(token_path)
PY_RAY_AUTH
)" || exit 1
export RAY_AUTH_TOKEN_PATH
set -x

# Reserve this pool for the FSDP actor/ref workers only.  A TCP port can be
# reused on different hosts, so all four nodes intentionally use the same
# range; the vLLM DP engines are placed in separate pools below.
export HCCL_IF_BASE_PORT=50000
export HCCL_HOST_SOCKET_PORT_RANGE=52000-52999
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61999

# vLLM has GEN_DP=8 and creates an EngineCore actor for every DP rank.  Those
# actors inherit this launcher environment unless their Ray runtime_env
# overrides it.  The vLLM patch uses the following values to allocate one
# non-overlapping 256-port host/NPU pool per DP rank:
#   DP0: host 53000-53255 / NPU 62000-62255, ...,
#   DP7: host 54792-55047 / NPU 63792-64047.
export VLLM_ASCEND_HCCL_DP_IF_BASE_PORT_START=51000
export VLLM_ASCEND_HCCL_DP_IF_BASE_PORT_STRIDE=100
export VLLM_ASCEND_HCCL_DP_HOST_PORT_START=53000
export VLLM_ASCEND_HCCL_DP_NPU_PORT_START=62000
export VLLM_ASCEND_HCCL_DP_PORT_STRIDE=256

echo "[info] node=${NODE_RANK}, fsdp HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT}, host_range=${HCCL_HOST_SOCKET_PORT_RANGE}, npu_range=${HCCL_NPU_SOCKET_PORT_RANGE}"
echo "[info] vLLM DP HCCL pools: IF base ${VLLM_ASCEND_HCCL_DP_IF_BASE_PORT_START}+${VLLM_ASCEND_HCCL_DP_IF_BASE_PORT_STRIDE}*dp, host ${VLLM_ASCEND_HCCL_DP_HOST_PORT_START}+${VLLM_ASCEND_HCCL_DP_PORT_STRIDE}*dp, npu ${VLLM_ASCEND_HCCL_DP_NPU_PORT_START}+${VLLM_ASCEND_HCCL_DP_PORT_STRIDE}*dp"

if [[ "${VERL_HOST_MEMORY_DEBUG}" =~ ^(1|true|yes|on)$ ]]; then
  if mkdir -p "${VERL_HOST_MEMORY_DEBUG_DIR}"; then
    python3 /efs_rl/z00886395/codes/verl-fsdpturbo/verl/utils/host_memory_debug.py \
      --sample-node --interval "${VERL_HOST_MEMORY_DEBUG_INTERVAL}" \
      --node-rank "${NODE_RANK}" --node-ip "${LOCAL_IP}" --parent-pid "$$" \
      > "${VERL_HOST_MEMORY_DEBUG_DIR}/sampler_node${NODE_RANK}_${LOCAL_IP}.log" 2>&1 &
    HOST_MEMORY_SAMPLER_PID=$!
    echo "[host-memory] node=${NODE_RANK} sampler_pid=${HOST_MEMORY_SAMPLER_PID} directory=${VERL_HOST_MEMORY_DEBUG_DIR}"
  else
    echo "[host-memory][warning] cannot create diagnostic directory; worker stdout diagnostics remain enabled"
  fi
fi

if [[ "${NNODES}" -eq 1 ]]; then
  echo "[info] single node: start ray head locally"
  ray start --head --port=${RAY_PORT} --dashboard-host=0.0.0.0 || exit 1
  touch "${RAY_AUTH_TOKEN_PATH%/*}/head-started" || exit 1
else
  if [[ "${NODE_RANK}" -eq 0 ]]; then
    echo "[info] start ray head on ${HEAD_HOST}"
    ray start --head --port=${RAY_PORT} --dashboard-host=0.0.0.0 --node-ip-address="$HEAD_HOST" || exit 1
    touch "${RAY_AUTH_TOKEN_PATH%/*}/head-started" || exit 1
    sleep 10
  else
    echo "[info] start ray worker, connect to ${HEAD_HOST}:${RAY_PORT}"
    ray start --address="${HEAD_HOST}:${RAY_PORT}" || exit 1
    sleep 5
  fi
fi

LOG_BASE="/efs_rl/y00943488/v4-turbo/log"
RUN_TAG="dsv4-r3-oldverl-newturbo-4node-1217-2125"

# IMPORTANT: only run the training entry on rank0, others just sleep
if [[ "${NODE_RANK}" -eq 0 ]]; then
  echo "[info] launch training on head"
  RUN_ID="${RUN_TAG}-$(date -u -d '+8 hours' +'%Y%m%d_%H%M%S')"
  RUN_DIR="${LOG_BASE}/${RUN_ID}"
  mkdir -p "${RUN_DIR}"
  SH_PATH=/efs_rl/y00943488/v4-turbo/sh/dsv4-r3-oldverl-newturbo-4node-1217-2125-config.sh
  cp ${SH_PATH} "${RUN_DIR}/"
  cp "$(readlink -f "${BASH_SOURCE[0]}")" "${RUN_DIR}"
  LOG_PATH="${RUN_DIR}/${RUN_ID}.log"
  
  # cd /efs_rl/z00886395/shell/dsv4
  bash ${SH_PATH} 2>&1 | tee ${LOG_PATH}
else
  echo "[info] worker node: keep container alive"
  sleep infinity
fi
