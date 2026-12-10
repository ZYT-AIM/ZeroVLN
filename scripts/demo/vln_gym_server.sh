#!/usr/bin/env bash
# HTTP Gym for R2R-CE, RxR-CE and SAGE-3D.
set -uo pipefail

# ---- 路径(迁移到新机器时改这里) ----
VENV=${RYNNBRAIN_VENV:?Set the navigation environment}
NAV=${RYNNBRAIN_NAV_DIR:?Set the navigation source directory}
DATA_ROOT=${RYNNBRAIN_DATA_ROOT:-$NAV/data}
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../vln_demo" && pwd)   # vln_demo 根

PORT=${DEMO_HTTP_PORT:-8899}
SCENE=${DEMO_SCENE:-2azQ1b91cZZ}
EPISODE_ID=${DEMO_EPISODE_ID:-11}
SPLIT=${DEMO_SPLIT:-val_unseen}
MAX_STEPS=${DEMO_MAX_STEPS:-500}
BACKEND=${DEMO_BACKEND:-r2r}
GYM_WORK_DIR=${GYM_WORK_DIR:-$HERE/../tmp/vln_gym/$PORT}

echo "[vln_gym_server] backend=$BACKEND port=$PORT scene=$SCENE ep=$EPISODE_ID split=$SPLIT"
echo "[vln_gym_server] VENV=$VENV"
echo "[vln_gym_server] NAV=$NAV"
echo "[vln_gym_server] DATA_ROOT=$DATA_ROOT"

source "$VENV/bin/activate"

# ---- 软渲染四件套 + libEGL/libOpenGL 路径 ----
export LD_LIBRARY_PATH="$HERE/lib:$VENV/lib:${LD_LIBRARY_PATH:-}"
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
       MESA_LOADER_DRIVER_OVERRIDE=llvmpipe GALLIUM_DRIVER=llvmpipe \
       HABITAT_SIM_GPU_DEVICE_ID=-1 MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet

# ---- RynnBrain 仿真参数（语言/转角/HFOV/sliding 同 vln_demo 默认）----
export RYNNVLN_LANGUAGE=en RYNNVLN_TURN_ANGLE=30 RYNNVLN_HFOV=120 RYNNVLN_ALLOW_SLIDING=1
export RYNNBRAIN_NAV_DIR="$NAV"
# Imported modules under the shared NAV/venv remain read-only as well.
export PYTHONDONTWRITEBYTECODE=1
# bench 不含 vLLM，MODEL_PATH 占位（env.py 里 setdefault，VLNEvaluator model=None 不会真加载）
export MODEL_PATH="${MODEL_PATH:-/dummy/vln_gym_no_vllm}"

# ---- 每个 gym 在自己的 workspace 内挂 data + 放 yaml，NAV 保持只读 ----
# Hydra 和数据路径仍按 CWD 解析；按端口隔离避免几十个 gym 同时覆盖配置。
mkdir -p "$GYM_WORK_DIR" || exit 2
ln -sfn "$DATA_ROOT" "$GYM_WORK_DIR/data" || exit 2
cp -f "$HERE/src/vln_demo.yaml" "$GYM_WORK_DIR/vln_demo.yaml" || exit 2

# vln_gym 包在 $HERE/src 下；PYTHONPATH 带上让它能 -m 启动，agent_tools 同理
export PYTHONPATH="$HERE/src:$NAV/src:${PYTHONPATH:-}"
cd "$GYM_WORK_DIR" || exit 2
echo "[vln_gym_server] GYM_WORK_DIR=$(pwd)"

echo "[vln_gym_server] starting HTTP gym server on 0.0.0.0:$PORT backend=$BACKEND (CPU soft-render, no vLLM)"
exec python3 -m vln_gym.server \
  --port "$PORT" --scene "$SCENE" --episode_id "$EPISODE_ID" \
  --split "$SPLIT" --max_steps "$MAX_STEPS" --backend "$BACKEND"
