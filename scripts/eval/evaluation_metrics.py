import math
from pathlib import Path
from rule_teacher_training_handoff import load, bind


def paired_metrics(rounds, expected_ids, expected_repeats=None):
    """Reject partial/duplicate attempts; pair by instruction ID, not scene/episode."""
    k = len(rounds)
    if k < 1 or (expected_repeats is not None and k != expected_repeats) or len(expected_ids) != len(set(expected_ids)):
        raise ValueError('need all requested rounds and unique case identities')
    for rows in rounds:
        if set(rows) != set(expected_ids):
            raise ValueError('repeat case coverage differs')
        for row in rows.values():
            if row.get('evaluation_valid') is not True or type(row.get('success')) is not bool:
                raise ValueError('invalid attempts cannot become navigation failures')
            if not math.isfinite(row['spl']) or not 0 <= row['spl'] <= 1:
                raise ValueError('invalid SPL')
    n = len(expected_ids)
    if not n:
        raise ValueError('empty evaluation')
    wins = sum(row['success'] for rows in rounds for row in rows.values())
    any_wins = sum(any(rows[key]['success'] for rows in rounds) for key in expected_ids)
    result = dict(evaluation_valid=True, cases=n, valid_attempts=k*n,
        pass_at_1=dict(value=wins/(k*n), numerator=wins, denominator=k*n),
        spl=sum(row['spl'] for rows in rounds for row in rows.values())/(k*n),
        per_round_sr=[sum(row['success'] for row in rows.values())/n for rows in rounds])
    if k > 1:
        result[f'pass_at_{k}'] = dict(value=any_wins/n, numerator=any_wins, denominator=n, k=k)
    if all('oracle_success' in row for rows in rounds for row in rows.values()):
        result['osr'] = sum(row['oracle_success'] for rows in rounds for row in rows.values())/(k*n)
    return result


def summarize_outputs(base, outputs, checkpoint_name):
    """Shared paired scoring for full, RL-companion and open-loop evaluation."""
    k = base.get('config', {}).get('evaluation_repeats', 4)
    if base.get('config', {}).get('pooled_attempts'):
        if len(outputs) != 1:
            raise ValueError('pooled evaluation requires one service lifecycle per checkpoint')
        output = Path(outputs[0])
        if load(output/'summary.json').get('evaluation_valid') is not True:
            raise ValueError('incomplete pooled suite')
        plan = load(output/'plan.json')
        metrics, evidence = {}, []
        for stage in plan['stages']:
            if stage['checkpoint'] != checkpoint_name:
                continue
            path = output/'stages'/f"{stage['index']:02d}_{stage['benchmark']}"/checkpoint_name/'aggregate.json'
            aggregate = load(path)
            n = len(load(stage['manifest'])['cases'])
            paired = aggregate.get('paired_metrics', {})
            if (aggregate.get('evaluation_valid') is not True or aggregate.get('expected') != n
                    or paired.get('evaluation_valid') is not True or paired.get('cases') != n
                    or paired.get('valid_attempts') != n*k
                    or paired.get(f'pass_at_{k}', {}).get('k', 1) != k):
                raise ValueError('pooled stage is missing or invalid repeated attempts')
            metrics[stage['benchmark']] = paired
            evidence.append(bind(path))
        if not metrics:
            raise ValueError('pooled checkpoint has no stages')
        return dict(evaluation_valid=True, checkpoint=checkpoint_name, repeats=k,
            benchmarks=metrics, evidence=evidence, attempts=list(map(str,outputs)))
    if len(outputs) != k or len(set(map(str, outputs))) != k:
        raise ValueError('requested number of distinct attempt directories required')
    outputs = list(map(Path, outputs))
    for output in outputs:
        if load(output/'summary.json').get('evaluation_valid') is not True:
            raise ValueError('incomplete/invalid suite cannot enter paired metrics')
    metrics = {}
    evidence = []
    stages = [s for s in base['stages'] if s.get('checkpoint') == checkpoint_name]
    if not stages:
        stages = base['stages']  # Legacy companion base templates have placeholder checkpoint names.
    for stage in stages:
        bench = stage['benchmark']
        cases = load(stage['manifest'])['cases']
        expected = {c['logical_id']: c for c in cases}
        rounds = []
        identity = None
        for output in outputs:
            plan = load(output/'plan.json')
            ckpt = next(c['identity'] for c in plan['config']['checkpoints'] if c['name'] == checkpoint_name)
            if identity is not None and identity != ckpt:
                raise ValueError('checkpoint identity differs across attempts')
            identity = ckpt
            directory = output/'stages'/f"{stage['index']:02d}_{bench}"/checkpoint_name
            aggregate = load(directory/'aggregate.json')
            if aggregate.get('evaluation_valid') is not True or aggregate.get('expected') != len(cases):
                raise ValueError('invalid per-benchmark aggregate')
            pattern = ('node_*/evaluation/worker_*/rollouts/**/*.json' if bench == 'sage-3d'
                       else f'node_*/evaluation/{bench}/rollouts/*.json')
            rows = {}
            for path in sorted(directory.glob(pattern)):
                row = load(path)
                key = row.get('logical_id')
                if key not in expected or key in rows:
                    raise ValueError('unknown or duplicate rollout')
                if any(row.get(k) != v for k,v in expected[key].items()):
                    raise ValueError('rollout manifest identity changed')
                selected = {k: row[k] for k in ('evaluation_valid','success','spl')}
                # Native OSR is stored in the native_metrics block.
                native = row.get('native_metrics', {})
                if 'oracle_success' in row:
                    selected['oracle_success'] = row['oracle_success']
                elif 'oracle_success' in native:
                    selected['oracle_success'] = native['oracle_success']
                rows[key] = selected
            rounds.append(rows)
            evidence.append(bind(directory/'aggregate.json'))
        metrics[bench] = paired_metrics(rounds, list(expected), k)
    return dict(evaluation_valid=True, checkpoint=checkpoint_name, repeats=k,
        benchmarks=metrics, evidence=evidence, attempts=list(map(str, outputs)))
