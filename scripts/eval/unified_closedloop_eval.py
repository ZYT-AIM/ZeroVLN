"""The public entry for full, RL-companion and open-loop navigation evaluation.

Purpose is provenance only. All modes use the same suite, rollout, executor,
scorers and four-attempt pairing; selection and checkpoint weights may differ.
"""
import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'scripts/train'))
from rule_teacher_training_handoff import load, save, sha
import action_head_benchmark_suite as suite
from closedloop_evaluation_contract import (VERSION, V8_VERSION, selection_config,
    verify_normalized, contract_for, protocol)

PURPOSES = ('full', 'rl-companion', 'openloop-companion')
CORE = ('scripts/eval/unified_closedloop_eval.py',
    'scripts/train/supervise_rule_teacher_collection.py',
    'scripts/train/service_log_spool.py',
    'third_party/gaussian_renderer/render_sim_dynamic.py', 'third_party/gaussian_renderer/render_sim.py',
    'third_party/gaussian_renderer/gaussian_renderer/cpu.py',
    'third_party/gaussian_renderer/gaussian_renderer/cpu_composite.cpp',
    'third_party/gaussian_renderer/scene/cpu_gaussian_model.py',
    'third_party/gaussian_renderer/scene/gaussian_data.py',
    'vln_demo/src/remote_habitat/scene_cache.py', 'vln_demo/src/remote_habitat/worker.py',
    'vln_demo/src/remote_habitat/server.py',
    'verl/action_head/serve/qwen_query_worker.py',
    'scripts/eval/closedloop_evaluation_contract.py',
    'scripts/eval/action_head_benchmark_suite.py',
    'scripts/eval/action_head_suite_stage.py',
    'scripts/eval/action_head_suite_closedloop.py',
    'scripts/eval/v6_vlnce_eval.py',
    'scripts/eval/evaluation_metrics.py',
    'scripts/eval/gaussian_renderer_compat.py', 'scripts/eval/gaussian_renderer_compat.json',
    'scripts/eval/scene_lifetime.py',
    'verl/action_head/runtime.py', 'vln_demo/src/vln_gym/env.py',
    'verl/action_head/evaluation_context.py', 'verl/action_head_rl/rollout.py',
    'verl/action_head/protocol_v8.py', 'verl/action_head/serve/continuous_context.py',
    'verl/action_head/context_compaction.py',
    'vln_demo/batch/model_gateway.py',
    'vln_demo/src/verl_access/context_budget.py',
    'vln_demo/src/verl_access/vlm_policy.py',
    'verl/action_head/serve/native_r3_capture.py',
    'vln_demo/src/vln_gym/fm_action.py', 'vln_demo/src/vln_gym/observation_profile.py',
    'verl/scripts/eval/action_head_fm_p0_p2/curriculum_action_head_eval.py',
    'verl/scripts/eval/qwen36_4query_ckpt_sweep/closedloop_eval.py')


def git_runtime(require_container=False):
    if os.environ.get('GPU_DIRECT_RUN') == '1':
        if Path.cwd().resolve() != REPO:
            raise ValueError('run from the selected local checkout')
        commit = None
        if (REPO / '.git').exists():
            commit = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
        return dict(repository=str(REPO), commit=commit, checkout=str(REPO))
    from run_git_task import clean_repository
    origin = subprocess.check_output(['git','-C',str(REPO),'remote','get-url','origin'],text=True).strip()
    clean_repository(origin)
    commit = subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
    if subprocess.check_output(['git','-C',str(REPO),'status','--porcelain','--untracked-files=no'],text=True).strip():
        raise ValueError('evaluation checkout has uncommitted tracked changes')
    if require_container and Path.cwd().resolve()!=REPO:
        raise ValueError('GPU evaluation must start from its container-local Git checkout')
    return dict(repository=origin,commit=commit,checkout=str(REPO))


def seal_plan(plan, purpose):
    verify_normalized(plan['config'])
    if plan['config']['closedloop_protocol'] == V8_VERSION:
        wanted = protocol(V8_VERSION)['services']['max_model_len']
        for ckpt in plan['config']['checkpoints']:
            model = load(Path(ckpt['brain'])/'config.json')
            text = model.get('text_config', model)
            if int(text.get('max_position_embeddings', 0)) < wanted:
                raise ValueError('v8 evaluation exceeds the model native window; no RoPE override')
    plan['closedloop_contract'] = contract_for(plan['config'])
    plan['purpose'] = purpose
    plan['runtime_repo'] = str(REPO)
    plan['source_provenance'] = dict(git_runtime=git_runtime(),
        core={name:sha(REPO/name) for name in CORE}, protocol=protocol(plan['config']['closedloop_protocol'], plan['config']['evaluation_repeats'], plan['config'].get('context_compaction'), plan['config'].get('max_tool_calls')),
        purpose_is_metadata_only=True)
    plan['code_sha256'].update({str(REPO/name):sha(REPO/name) for name in CORE})
    plan['plan_sha256'] = suite.digest({k:v for k,v in plan.items() if k!='plan_sha256'})
    return plan


def prepare(config_path, output, purpose):
    git_runtime()
    output = suite.artifact_root(output)
    if output.exists():
        raise ValueError('prepare requires a new output; preserve previous attempts')
    config = selection_config(load(config_path))
    config.update(evaluation_repeat_index=1)
    save(output/'selection.json', config)
    first = suite.prepare(output/'selection.json', output/'rounds/repeat_01')
    first['config_template'] = {k:v for k,v in first['config'].items() if k!='checkpoints'}
    seal_plan(first,purpose)
    save(Path(first['output'])/'plan.json',first)
    rounds=[]
    for repeat in range(1, (1 if config.get('pooled_attempts') else config['evaluation_repeats'])+1):
        plan=copy.deepcopy(first)
        plan['output']=str(output/f'rounds/repeat_{repeat:02d}')
        plan['config']['evaluation_repeat_index']=repeat
        plan['plan_sha256']=suite.digest({k:v for k,v in plan.items() if k!='plan_sha256'})
        path=Path(plan['output'])/'plan.json';save(path,plan);rounds.append(str(path))
    run=dict(schema=VERSION,output=str(output),purpose=purpose,
        contract=contract_for(config),rounds=rounds,
        git_runtime=first['source_provenance']['git_runtime'])
    save(output/'run.json',run)
    save(output/'base-plan.json',first)
    return run


def run_round(plan_path,rank):
    actual=git_runtime(require_container=True)
    plan=load(plan_path);suite.verify(plan)
    if plan.get('closedloop_contract') != contract_for(plan.get('config', {})):
        raise ValueError('old evaluation plans are historical only; prepare unified evaluation')
    if actual != plan['source_provenance']['git_runtime']:
        raise ValueError('actual container checkout differs from prepared plan')
    verify_dependencies(plan['config']['benchmarks'])
    return suite.run(plan_path,rank)


def verify_dependencies(benchmarks):
    if os.environ.get('GPU_DIRECT_RUN') == '1':
        if 'sage-3d' in benchmarks and Path(os.environ.get('ACTION_HEAD_RENDER_REPO', '')).resolve() != REPO/'third_party/gaussian_renderer':
            raise ValueError('use the CPU renderer in this checkout')
        if any(b in benchmarks for b in ('r2r', 'rxr')):
            navigation = Path(os.environ.get('ACTION_HEAD_NAVIGATION_REPO', ''))
            if not navigation.is_absolute() or not (navigation/'data').is_dir():
                raise FileNotFoundError(f'Missing RynnBrain navigation data at {navigation / "data"}. Install the navigation checkout and its datasets here, or override RYNNBRAIN_NAV_DIR.')
        return
    """Reject shared source fallbacks before releasing GPUs or starting services."""
    inputs=[]
    if 'sage-3d' in benchmarks:
        render = Path(os.environ.get('ACTION_HEAD_RENDER_REPO', ''))
        if render.resolve() != REPO/'third_party/gaussian_renderer':
            raise ValueError('SAGE CPU renderer must use the versioned container checkout')
        for name in ('render_sim_dynamic.py', 'gaussian_renderer/cpu.py',
                     'gaussian_renderer/cpu_composite.cpp', 'scene/cpu_gaussian_model.py'):
            if not (render/name).is_file():
                raise ValueError('CPU renderer source is missing: '+name)
    if any(b in benchmarks for b in ('r2r','rxr')):
        inputs.append(('ACTION_HEAD_NAVIGATION_REPO','40f19547941454835ff5e63c22994da74605cfea'))
    for key,expected in inputs:
        value=os.environ.get(key)
        if not value or not Path(value).is_absolute():
            raise ValueError('container-local Git dependency required: '+key)
        root=Path(value).parent if key=='ACTION_HEAD_NAVIGATION_REPO' else Path(value)
        commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
        if commit!=expected:
            raise ValueError('evaluation dependency version differs: '+key)
        if subprocess.check_output(['git','-C',str(root),'status','--porcelain','--untracked-files=no'],text=True).strip():
            raise ValueError('evaluation dependency source changed: '+key)
        if key=='ACTION_HEAD_NAVIGATION_REPO' and not (Path(value)/'data').is_dir():
            raise ValueError('native dataset directory is missing')
        if key=='ACTION_HEAD_RENDER_REPO':
            from gaussian_renderer_compat import CONTRACT,patched_source
            for file in CONTRACT['files']:patched_source(root/file,root)
            for sub,package in [('diff-plane-rasterization','diff_plane_rasterization'),('simple-knn','simple_knn')]:
                if not (root/'render_server/submodules'/sub/package/'_C.so').is_file():
                    raise ValueError('compiled renderer library is missing: '+package)


def summarize(run):
    from evaluation_metrics import summarize_outputs
    plans=[load(p) for p in run['rounds']]
    for plan in plans:suite.verify(plan)
    results={}
    for ckpt in plans[0]['config']['checkpoints']:
        results[ckpt['name']]=summarize_outputs(plans[0],
            [Path(p['output']) for p in plans],ckpt['name'])
    result=dict(evaluation_valid=True,contract=run['contract'],checkpoints=results,
                purpose=run['purpose'],source_runs=run['rounds'])
    save(Path(run['output'])/'summary.json',result)
    return result


def run_all(run_path,rank):
    run=load(run_path)
    if run['contract'] != contract_for(load(run['rounds'][0])['config']):
        raise ValueError('evaluation run contract differs')
    for path in run['rounds']:
        code=run_round(Path(path),rank)
        if code:
            save(Path(run['output'])/f'failure-node{rank}.json',
                dict(round=path,exit_code=code,time=time.time()))
            return code
    if rank==0:summarize(run)
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--config',type=Path,required=True)
    prep.add_argument('--output',type=Path,required=True);prep.add_argument('--purpose',choices=PURPOSES,required=True)
    start=sub.add_parser('run');start.add_argument('--run',type=Path,required=True);start.add_argument('--rank',type=int,required=True)
    round_=sub.add_parser('run-round',help='internal shared companion/suite backend')
    round_.add_argument('--plan',type=Path,required=True);round_.add_argument('--rank',type=int,required=True)
    check=sub.add_parser('verify');check.add_argument('--run',type=Path,required=True)
    status=sub.add_parser('status');status.add_argument('--run',type=Path,required=True)
    console=sub.add_parser('console',help='interactive visualization using the same suite services and collectors')
    console.add_argument('--config',type=Path,required=True)
    console.add_argument('--output',type=Path,required=True)
    console.add_argument('--dependency-spec',type=Path,required=True)
    console.add_argument('--port',type=int,choices=range(5000,5006),default=5002)
    args=p.parse_args()
    if args.command=='prepare':print(prepare(args.config,args.output,args.purpose))
    elif args.command=='console':
        from unified_closedloop_console import launch
        return launch(args.config,args.output,args.port,args.dependency_spec)
    elif args.command=='run':return run_all(args.run,args.rank)
    elif args.command=='run-round':return run_round(args.plan,args.rank)
    elif args.command=='verify':
        run=load(args.run)
        for path in run['rounds']:suite.verify(load(path))
        print(dict(verified=True,contract=run['contract'],rounds=len(run['rounds'])))
    else:
        run=load(args.run);print(dict(contract=run['contract'],summary=(Path(run['output'])/'summary.json').exists(),
            nodes=[dict(round=i+1,status=[{k:v for k,v in load(p).items() if k in ('state','updated','stage','evaluation_valid')}
                   for p in Path(load(path)['output']).glob('nodes/*/status.json')])
                   for i,path in enumerate(run['rounds'])]))
    return 0


if __name__=='__main__':raise SystemExit(main())
