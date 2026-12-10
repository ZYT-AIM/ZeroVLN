"""Rescale rollout groups while preserving source sampling proportions."""


def set_batch_size(config, batch_size):
    if batch_size <= 0 or batch_size % config['group_size']:
        raise ValueError('episode batch must be a positive multiple of group_size')
    groups = batch_size // config['group_size']
    old_groups = config['num_groups_per_step']
    sources = config.get('case_source_groups', {})
    if sources and any(groups * value % old_groups for value in sources.values()):
        raise ValueError('batch size must preserve the exact source group proportions')
    config['case_source_groups'] = {k: groups * v // old_groups for k, v in sources.items()}
    config.update(num_groups_per_step=groups, rollout_groups_in_flight=groups)
