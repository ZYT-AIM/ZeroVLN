#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
source "$REPO/scripts/env/environment.example.sh"
CACHE="${GPU_CACHE_ROOT:-${TMPDIR:-/tmp}/zerovln-cache}/teacher"
for key in TMPDIR XDG_CACHE_HOME HF_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR CUDA_CACHE_PATH PYTORCH_KERNEL_CACHE_PATH TORCH_EXTENSIONS_DIR MPLCONFIGDIR RTC_CACHE_PATH PPU_LIB_RTC_CACHE_PATH VLLM_CACHE_ROOT VLLM_RPC_BASE_PATH NUMBA_CACHE_DIR DG_CACHE_DIR; do
  mkdir -p "$CACHE/${key,,}"
  export "$key=$CACHE/${key,,}"
done
# shared storage cannot host Unix socket files. Linux abstract IPC creates no filesystem
# entry and also stays below sockaddr_un's 107-byte path limit.
export VLLM_RPC_BASE_PATH="@zerovln-teacher-$$"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$REPO/verl:$REPO/vln_demo/src:${PYTHONPATH:-}
export SAGE_SPLIT=official_gvln_action_head_p0_v3full827train
export SAGE_PRIVILEGED_STATE=1
export SAGE_COLLISION=usd_rooms SAGE_FURNITURE_COLLISION=none SAGE_ROBOT_RADIUS=0.07
export SAGE_CAMERA_HEIGHT=1.2 SAGE_HFOV=115 SAGE_LAZY_EPISODES=1 SAGE_RENDER_URL="${SAGE_RENDER_URL:-http://127.0.0.1:${TEACHER_RENDER_PORT:-8001}}"
cd "$REPO"
case "${1:-}" in
 nlp)
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  exec "${RULE_NLP_PYTHON:-${PYTHON:-python3}}" -B "$REPO/scripts/eval/serve_rule_call_nlp.py" --model "${RULE_NLP_MODEL:?Set the spaCy model path}" --port "${TEACHER_NLP_PORT:-8002}" ;;
 brain)
  export VLLM_GPUS="${VLLM_GPUS:-${CUDA_VISIBLE_DEVICES:?Set VLLM_GPUS or CUDA_VISIBLE_DEVICES}}" VLLM_TP_SIZE="${VLLM_TP_SIZE:-2}" VLLM_PORT="${TEACHER_BRAIN_PORT:-8000}" VLLM_MTP_TOKENS=0
  export RULE_TEACHER_SAMPLING_PROFILE=v6_depth ACTION_HEAD_ENABLE_QUERY_TAIL=0
  export VLLM_ENFORCE_EAGER=0 VLLM_GPU_MEMORY_UTILIZATION=0.7 VLLM_ENABLE_PREFIX_CACHING=1
  unset VLLM_SCHEDULER_CLS
  export VLLM_MAX_MODEL_LEN=32768 VLLM_MAX_NUM_SEQS=0 VLLM_MAX_NUM_BATCHED_TOKENS=8192
  exec bash "$REPO/scripts/serve/vllm/vllm-vln-35B.sh" ;;
 render)
  RS="${ACTION_HEAD_RENDER_REPO:-$REPO/third_party/gaussian_renderer}"
  export PYTHONPATH=$REPO/vln_demo/render_libs:$RS/submodules/diff-plane-rasterization:$RS/submodules/simple-knn:$RS
  exec "${RYNNBRAIN_VENV:?Set the navigation environment}/bin/python" "$RS/render_sim_dynamic.py" --scenes_root "${SAGE_SCENES_ROOT:?}" --port "${TEACHER_RENDER_PORT:-8001}" --gpus "${TEACHER_RENDER_GPUS:?Set renderer device indices}" --sh_degree 3 --max_scenes_per_gpu 4 ;;
 gym)
  export SAGE_USD_COLLISION_MASK_ROOT="${SAGE_USD_COLLISION_MASK_ROOT:?Set the SAGE collision-mask directory}"
  "${PYTHON:-python3}" -B - <<'PY'
import os, time, urllib.request
for attempt in range(120):
    try:
        with urllib.request.urlopen(os.environ['SAGE_RENDER_URL'].rstrip('/') + '/ping', timeout=2) as response:
            if response.status == 200:
                break
    except OSError:
        pass
    if attempt % 10 == 0:
        print('Waiting for the dedicated teacher renderer before Gym initialization', flush=True)
    time.sleep(1)
else:
    raise SystemExit('Teacher renderer not ready; Gym was not started')
PY
  exec "${PYTHON:-python3}" -B -m vln_gym.server --port "${TEACHER_GYM_PORT:-8003}" --backend sage --scene sage-840275 --episode_id official_840275_13_0 --split "$SAGE_SPLIT" --max_steps 1000 ;;
 *) shift; exec "${RYNNBRAIN_VENV:?Set the navigation environment}/bin/python" -B "$@" ;;
esac
