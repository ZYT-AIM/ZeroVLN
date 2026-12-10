"""Read published training inputs and prepare local action-expert training."""
import hashlib
import json
import os
from pathlib import Path

from control_io_retry import retry_estale, retry_atomic_json


def load(path):
    return json.loads(retry_estale(Path(path).read_text, str(path)))


def save(path, value):
    path = Path(path)
    def write():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name+f'.tmp.{os.getpid()}')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
        os.replace(temporary, path)
    retry_atomic_json(write, path)


def sha(path):
    def digest():
        result = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b''):
                result.update(chunk)
        return result.hexdigest()
    return retry_estale(digest, str(path))


def bind(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def checked(record):
    if sha(record['path']) != record['sha256']:
        raise ValueError('changed bound input: '+record['path'])
    return load(record['path'])


def prepare_published_training(config):
    root = Path(config['root'])
    publication = load(config['published_inputs'])
    anchors = sum(e['counts']['accepted_anchors'] for e in publication['sources'].values())
    stride = float(config.get('checkpoint_stride_epochs', 0.5))
    epoch, steps = half_epoch_steps(anchors, stride=stride)
    base = checked(config['v6_template'])
    version = config.get('action_head_as_tool_version', 'v6')
    weights = config.get('source_sampling_ratio', {'r2r':1, 'rxr':1, 'sage':2})
    manifest = publication['sources']['r2r']['manifest']['path']
    base['shared'].update(manifest=manifest, output_root=str(root/'checkpoints'),
        fast_backbone=config['fast_backbone'], published_source_index=config['published_index'],
        source_sampling_ratio=weights, action_head_as_tool_version=version)
    base['initialization']['output_root'] = str(root/'initialization')
    base['training'].update(total_epochs=5, save_freq=1, val_freq=0, val_subset=0,
                           learning_rate=float(config.get('learning_rate', base['training']['learning_rate'])))
    base['scales']['D16'].update(max_steps=5*epoch, run_name=config['run_name'])
    layout = training_layout(config)
    nodes = len(layout['devices'])
    base['training'].update(nnodes=nodes, nproc_per_node=layout['nproc_per_node'],
                            anchors_per_gpu=layout['anchors_per_gpu'])
    cfg = root/'experiment_config.json'
    save(cfg, base)
    source = config['training_source']
    init = root/'initialization/d16'
    env = dict(ACTION_HEAD_CODE_ROOT=source, REPO=source, MANIFEST=manifest,
        ACTION_HEAD_AS_TOOL_VERSION=version,
        ACTION_HEAD_PUBLISHED_INDEX=config['published_index'],
        ACTION_HEAD_SOURCE_RATIO=':'.join(str(weights[n]) for n in ('r2r','rxr','sage')),
        PYTHON=config['python'], SLOW_MODEL=base['shared']['slow_model'],
        LEARNING_RATE=str(base['training']['learning_rate']),
        ACTION_HEAD_FAST_BACKBONE=config['fast_backbone'], ACTION_HEAD_FAST_VISUAL_MODE='live',
        ACTION_HEAD_SCALE_NAME='D16',
        NNODES=str(nodes), NPROC_PER_NODE=str(layout['nproc_per_node']),
        ACTION_HEAD_ANCHORS_PER_GPU=str(layout['anchors_per_gpu']),
        ACTION_HEAD_TOTAL_EPOCHS='5', MAX_STEPS=str(epoch*5), SAVE_FREQ='1', VAL_FREQ='0', VAL_SUBSET='0',
        ACTION_HEAD_CHECKPOINT_STEPS=','.join(map(str,steps)), ACTION_HEAD_STEP_OFFSET='0',
        ACTION_HEAD_RESUME_DATA_STEPS='0', ACTION_HEAD_WARM_START_CHECKPOINT='',
        ACTION_HEAD_EXPERIMENT_CONFIG=str(cfg), ACTION_HEAD_EXPERIMENT_CONFIG_SHA256=sha(cfg),
        HEAD_CHECKPOINT=str(init/'head'), QUERY_CHECKPOINT=str(init/'query'),
        OUTPUT_DIR=str(root/'checkpoints'/config['run_name']), TENSORBOARD_DIR=str(root/'tensorboard'),
        RUN_NAME=config['run_name'], PYTHONPATH=source+'/verl:'+source+'/vln_demo/src',
        ACTION_HEAD_TRAIN_PROFILE='suffix_v1', ACTION_HEAD_LR_WARMUP_STEPS='0',
        ACTION_HEAD_CLIP_GRAD='1.0', ACTION_HEAD_NOISE_SEED_POLICY='anchor_v1',
        ACTION_HEAD_FROZEN_QUERY_BACKEND='query_only', FSDP_SIZE='1', ACTION_HEAD_FLA_L2NORM_DYNAMIC_NB='1',
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
        PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    if config.get('prefix_reuse'):
        if version != 'v8' or weights != {'sage':1, 'r2r':1, 'rxr':2}:
            raise ValueError('v8 prefix training requires named SAGE:R2R:RxR=1:1:2')
        env.update(ACTION_HEAD_PREFIX_REUSE='1', ACTION_HEAD_EPISODE_SAMPLER='1',
                   ACTION_HEAD_PREFIX_CACHE_GIB=str(config.get('prefix_cache_gib', 4)),
                   ACTION_HEAD_PREFIX_CACHE_TOKENS='16384')
    if config.get('fm_prefix_reuse'):
        if config.get('prefix_reuse') or version != 'v8' or weights != {'sage':1, 'r2r':1, 'rxr':2}:
            raise ValueError('v8 FM prefix training replaces MoE prefix reuse at SAGE:R2R:RxR=1:1:2')
        # v8 keeps full history (up to ~96k tokens / ~200 images per anchor);
        # without expandable segments the frozen-MoE activations fragment and
        # OOM even on the uncached path.
        env.update(ACTION_HEAD_FM_PREFIX_REUSE='1', ACTION_HEAD_EPISODE_SAMPLER='1',
                   ACTION_HEAD_FROZEN_QUERY_BACKEND='legacy_suffix',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    if config.get('v8_label_profile'):
        if version != 'v8' or config['v8_label_profile'] not in ('fine16', 'coarse4', 'exec4'):
            raise ValueError('v8 label profile must be fine16, coarse4 or exec4')
        env['ACTION_HEAD_V8_LABEL_PROFILE'] = config['v8_label_profile']
    if config.get('local_replica_load'):
        env['ACTION_HEAD_LOCAL_REPLICA_LOAD'] = '1'
    # Explicit, frozen communication overrides do not alter training semantics.
    communication = config.get('communication_environment', {})
    if any(not key.startswith(('NCCL_', 'GLOO_')) for key in communication):
        raise ValueError('communication override contains a non-communication setting')
    env.update({key: str(value) for key, value in communication.items()})
    if config.get('git_runtime'):
        env['ACTION_HEAD_VERL_REPO'] = config['git_runtime']['verl_checkout']
    launch = dict(experiment_config=str(cfg), experiment_config_sha256=sha(cfg), environment=env,
        initialize_argv=[config['python'],'-B',source+'/verl/sft/initialize_action_head_scale.py',
                         '--experiment-config',str(cfg),'--scale','D16'],
        train_argv=['bash',source+'/scripts/train/action_head_dualvln_sft/entry.sh',
                    '--action-head-as-tool-version',version])
    resume = config.get('warm_start')
    if resume:
        report = checked(resume['report'])
        offset = int(report['global_step'])
        if not 0 < offset < epoch*5 or offset % epoch:
            raise ValueError('published warm start requires a completed epoch boundary')
        if report.get('ok') is not True or report.get('global_batch_size') != 64:
            raise ValueError('invalid warm start checkpoint')
        for record in resume['artifacts']:
            if bind(record['path']) != record:
                raise ValueError('warm start checkpoint changed')
        checkpoint = Path(resume['report']['path']).parent
        env.update(HEAD_CHECKPOINT=str(checkpoint/'action_head'),
            QUERY_CHECKPOINT=str(checkpoint/'dualvln_query'),
            MAX_STEPS=str(epoch*5-offset), ACTION_HEAD_STEP_OFFSET=str(offset),
            ACTION_HEAD_RESUME_DATA_STEPS=str(offset),
            ACTION_HEAD_WARM_START_CHECKPOINT=str(checkpoint),
            ACTION_HEAD_CHECKPOINT_STEPS=','.join(str(s-offset) for s in steps if s>offset))
        steps = [s for s in steps if s > offset]
    save(root/'launch-plan.json',launch)
    save(root/'schedule.json',dict(ok=True,anchors=anchors,global_batch=64,steps_per_epoch=epoch,
        training_layout=layout,epochs=5,checkpoint_steps=steps,
        checkpoints=len(steps),max_steps=5*epoch,exposures_per_epoch=epoch*64,
        exposure_per_source={name:epoch*64*weights[name]//sum(weights.values()) for name in weights},
        named_source_sampling_ratio=weights,
        source_sampling='exact_1_1_2_per_global_batch_source_without_replacement_cycles',
        source_publication=bind(config['published_inputs']),config=bind(cfg),
        half_epoch_rounding='first completed update at or after the boundary'))
    return launch


def half_epoch_steps(anchors, batch=64, epochs=5, stride=0.5):
    if anchors <= 0:
        raise ValueError('no training anchors')
    denom = round(1.0 / float(stride))
    if denom < 1:
        raise ValueError('checkpoint_stride_epochs must be <= 1.0')
    epoch = (anchors+batch-1)//batch
    # Round to the first completed update at/after each stride boundary.
    return epoch, sorted({(k*epoch + denom - 1) // denom for k in range(1, epochs*denom + 1)})


def training_layout(config):
    nodes = int(config.get('nodes') or os.environ['OPENLOOP_NNODES'])
    local = int(config.get('gpus_per_node') or os.environ['OPENLOOP_GPUS_PER_NODE'])
    if nodes < 1 or local < 1 or 64 % (nodes * local):
        raise ValueError('open-loop world size must be positive and divide the 64-anchor batch')
    return dict(mode='configured', devices=[list(range(local)) for _ in range(nodes)],
        nproc_per_node=local, world_size=nodes*local, anchors_per_gpu=64//(nodes*local),
        global_batch=64, idle_devices=[[] for _ in range(nodes)])
