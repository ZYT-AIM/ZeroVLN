import os
from supervise_rule_teacher_collection import CACHE_KEYS


def runtime_environment(runtime, name, extra):
    env = dict(os.environ, **{k: str(v) for k, v in extra.items()})
    for key in CACHE_KEYS:
        path = runtime/name/key.lower()
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['ACTION_HEAD_LOCAL_RANK_CACHE_ROOT'] = str(runtime/name/'ranks')
    env['LOCAL_RUNTIME_ROOT'] = str(runtime/name)
    return env
