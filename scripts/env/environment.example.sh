# Sourced by the public launchers. Export individual variables to override the layout.
_zerovln_defaults() {
  local repo envs nav models sources gpu_count devices first gpus_per_host nodes
  local workers world tp pp ep index item sage_digest
  local -a allocation
  repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
  envs=${ENV_ROOT:-$HOME/.venvs/zerovln}
  if [[ -z ${PYTHON:-} ]]; then
    if [[ -n ${VIRTUAL_ENV:-} && -x $VIRTUAL_ENV/bin/python ]]; then PYTHON=$VIRTUAL_ENV/bin/python
    elif [[ -x $envs/train/bin/python ]]; then PYTHON=$envs/train/bin/python
    else PYTHON=$(command -v python3); fi
  fi
  export PYTHON
  if [[ $PYTHON == */* ]]; then export PATH="${PYTHON%/*}:$PATH"; fi
  export RYNNBRAIN_VENV=${RYNNBRAIN_VENV:-$envs/demo}
  export ZEROVLN_DATA_ROOT=${ZEROVLN_DATA_ROOT:-$repo/assets}
  export RL_ARTIFACT_ROOT=${RL_ARTIFACT_ROOT:-$repo/outputs}
  export GPU_CACHE_ROOT=${GPU_CACHE_ROOT:-${TMPDIR:-/tmp}/zerovln-${UID}}
  nav=$ZEROVLN_DATA_ROOT/navigation
  models=$ZEROVLN_DATA_ROOT/models
  sources=$ZEROVLN_DATA_ROOT/src
  export RYNNBRAIN_NAV_DIR=${RYNNBRAIN_NAV_DIR:-$sources/RynnBrain/navigation}
  export VERL_SOURCE_ROOT=${VERL_SOURCE_ROOT:-$sources/verl}
  export MEGATRON_ENV=${MEGATRON_ENV:-$sources/megatron-env}
  export INITIAL_CHECKPOINT=${INITIAL_CHECKPOINT:-$ZEROVLN_DATA_ROOT/checkpoints/ZeroVLN}
  export FAST_BACKBONE=${FAST_BACKBONE:-$models/Qwen3.5-4B}
  export SLOW_MODEL=${SLOW_MODEL:-$models/Qwen3.6-35B-A3B}
  export TRAINING_CONFIG=${TRAINING_CONFIG:-$INITIAL_CHECKPOINT/training_config.json}
  export TRAIN_CASES=${TRAIN_CASES:-$nav/train_cases.jsonl}
  if [[ -f $nav/source_object_map.json || -n ${SAGE_SOURCE_OBJECT_MAP:-} ]]; then
    export SAGE_SOURCE_OBJECT_MAP=${SAGE_SOURCE_OBJECT_MAP:-$nav/source_object_map.json}
  fi
  if [[ -n ${SAGE_SOURCE_OBJECT_MAP:-} && -z ${SAGE_SOURCE_OBJECT_MAP_SHA256:-} && -r $SAGE_SOURCE_OBJECT_MAP.sha256 ]]; then
    read -r sage_digest _ < "$SAGE_SOURCE_OBJECT_MAP.sha256" || :
    export SAGE_SOURCE_OBJECT_MAP_SHA256=$sage_digest
  fi
  export SAGE_ROOT=${SAGE_ROOT:-$nav/SAGE-3D}
  export SAGE_SCENES_ROOT=${SAGE_SCENES_ROOT:-$nav/sage_gs_root}
  export SAGE_USD_COLLISION_MASK_ROOT=${SAGE_USD_COLLISION_MASK_ROOT:-$nav/sage_usd_rooms_masks}
  export SAGE_PROTOCOL_ROOT=${SAGE_PROTOCOL_ROOT:-$nav/sage}
  export SAGE_MANIFEST=${SAGE_MANIFEST:-$SAGE_PROTOCOL_ROOT/closedloop_subset.json}
  export SAGE_NAVMESH_ROOT=${SAGE_NAVMESH_ROOT:-$SAGE_PROTOCOL_ROOT/navmeshes-structural-v1}
  export NAVMESH_ROOT=${NAVMESH_ROOT:-$nav/navmesh}
  export MP3D_SCENES_ROOT=${MP3D_SCENES_ROOT:-$RYNNBRAIN_NAV_DIR/data/scene_datasets/mp3d}
  export MP3D_HOUSE_ROOT=${MP3D_HOUSE_ROOT:-$nav/mp3d}
  export PUBLISHED_INPUTS=${PUBLISHED_INPUTS:-$ZEROVLN_DATA_ROOT/openloop/inputs/three-source-inputs.json}
  export PUBLISHED_INDEX=${PUBLISHED_INDEX:-$ZEROVLN_DATA_ROOT/openloop/indexes}
  export BASE_HEAD_CHECKPOINT=${BASE_HEAD_CHECKPOINT:-$ZEROVLN_DATA_ROOT/checkpoints/initialized-expert}
  export BASE_QUERY_CHECKPOINT=${BASE_QUERY_CHECKPOINT:-$models/query_initialization}
  export EXPR_NAME=${EXPR_NAME:-trajectory-rloo}
  export COLLECTION_PLAN=${COLLECTION_PLAN:-$ZEROVLN_DATA_ROOT/collection/plan.json}

  if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    devices=$CUDA_VISIBLE_DEVICES
    [[ $devices != -1 ]] || devices=
  else
    gpu_count=$("$PYTHON" -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null | tail -n 1) || gpu_count=0
    devices=
    if [[ $gpu_count =~ ^[0-9]+$ ]]; then
      for ((index=0; index<gpu_count; index++)); do devices+="${devices:+,}$index"; done
    fi
  fi
  export ZEROVLN_VISIBLE_DEVICES="$devices"
  IFS=, read -ra allocation <<< "$devices"
  gpus_per_host=${#allocation[@]}
  if ((gpus_per_host)); then
    first=${allocation[0]}
    export VLLM_GPUS=${VLLM_GPUS:-$first${allocation[1]:+,}${allocation[1]:-}}
    export ACTION_HEAD_VLLM_GPUS=${ACTION_HEAD_VLLM_GPUS:-$VLLM_GPUS}
    export VLLM_GPU=${VLLM_GPU:-$first} SAGE_RENDER_GPU=${SAGE_RENDER_GPU:-$first}
    export TEACHER_RENDER_GPUS=${TEACHER_RENDER_GPUS:-$first}
  fi
  nodes=${NNODES:-${SLURM_NNODES:-1}}
  export OPENLOOP_NNODES=${OPENLOOP_NNODES:-$nodes}
  export OPENLOOP_GPUS_PER_NODE=${OPENLOOP_GPUS_PER_NODE:-$gpus_per_host}
  export RLOO_NNODES=${RLOO_NNODES:-$nodes}
  if [[ -z ${RLOO_LEARNER_GPUS_LAYOUT:-} ]]; then
    RLOO_LEARNER_GPUS_LAYOUT=
    for ((index=0; index<RLOO_NNODES; index++)); do
      RLOO_LEARNER_GPUS_LAYOUT+="${RLOO_LEARNER_GPUS_LAYOUT:+,}$gpus_per_host"
    done
  fi
  export RLOO_LEARNER_GPUS_LAYOUT
  IFS=, read -ra allocation <<< "$RLOO_LEARNER_GPUS_LAYOUT"
  world=0; tp=2
  for item in "${allocation[@]}"; do
    [[ $item =~ ^[0-9]+$ ]] || { echo 'Invalid RLOO learner GPU count' >&2; return 2; }
    world=$((world + item))
    if (( item % 2 )); then tp=1; fi
  done
  pp=1; ep=1
  if ((world >= 8 && world % (tp*2) == 0)); then pp=2; fi
  for item in 4 2; do
    if ((world >= tp*pp*item && world % (tp*pp*item) == 0)); then ep=$item; break; fi
  done
  export RLOO_TP=${RLOO_TP:-$tp} RLOO_PP=${RLOO_PP:-$pp} RLOO_CP=${RLOO_CP:-1} RLOO_EP=${RLOO_EP:-$ep}
  export RLOO_VLLM_TP=${RLOO_VLLM_TP:-$tp}
  if [[ ! $RLOO_VLLM_TP =~ ^[1-9][0-9]*$ ]]; then echo 'RLOO_VLLM_TP must be positive' >&2; return 2; fi
  export RLOO_VLLM_REPLICAS=${RLOO_VLLM_REPLICAS:-$((world / RLOO_VLLM_TP))}
  export RLOO_FAST_WORKERS=${RLOO_FAST_WORKERS:-$RLOO_NNODES}
  workers=8
  for item in 16 32 64; do if ((gpus_per_host >= item)); then workers=$item; fi; done
  export TRAIN_GYMS=${TRAIN_GYMS:-$workers} TRAIN_PORT_BASE=${TRAIN_PORT_BASE:-8950}
  export RLOO_ROLLOUT_ACTORS=${RLOO_ROLLOUT_ACTORS:-$((TRAIN_GYMS * RLOO_NNODES))}
  if ((RLOO_NNODES == 1)); then export RAY_ADDRESS=${RAY_ADDRESS:-local}
  else export RAY_ADDRESS=${RAY_ADDRESS:-auto}; fi
}
_zerovln_defaults
unset -f _zerovln_defaults
