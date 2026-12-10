"""Read and write evaluation receipts."""
import json
import importlib.util
import hashlib
import os
from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO / 'scripts/train'),
               str(_REPO / 'verl/scripts/eval/qwen36_4query_ckpt_sweep')]
from common import atomic_json


def install_control_io(root, controller):
    """Reopen this suite's control receipts with its frozen retry helper."""
    root = Path(root).absolute()
    if getattr(controller, '_suite_control_io_root', None) == str(root):
        return
    helper_path = _REPO / 'scripts/train/control_io_retry.py'
    spec = importlib.util.spec_from_file_location('_suite_frozen_control_io', helper_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    def owns(path):
        return Path(path).absolute().is_relative_to(root)
    def retry(operation, path, name):
        label = json.dumps(dict(path=str(path), operation=name, pid=os.getpid(),
                                host=__import__('socket').gethostname()))
        return helper.retry_estale(operation, label)
    for name in ('read_text', 'exists', 'stat'):
        original = getattr(Path, name)
        def wrapped(path, *args, _original=original, _name=name, **kwargs):
            if not owns(path):
                return _original(path, *args, **kwargs)
            return retry(lambda: _original(path, *args, **kwargs), path, _name)
        setattr(Path, name, wrapped)
    original_glob = Path.glob
    def glob(path, *args, **kwargs):
        if not owns(path):
            return original_glob(path, *args, **kwargs)
        return iter(retry(lambda: list(original_glob(path, *args, **kwargs)), path, 'glob'))
    Path.glob = glob
    # Preserve the supervisor's bounded receipt size, but don't swallow ESTALE
    # or malformed/permission errors as an empty, apparently absent receipt.
    if hasattr(controller, 'read_status_json'):
        def read_status(path):
            def read():
                with Path(path).open('rb') as stream:
                    body = stream.read(2 * 1024 * 1024 + 1)
                if len(body) > 2 * 1024 * 1024:
                    raise ValueError('oversized control receipt: ' + str(path))
                value = json.loads(body)
                if not isinstance(value, dict):
                    raise ValueError('control receipt must be an object: ' + str(path))
                return value
            try:
                return retry(read, path, 'open_read_json')
            except FileNotFoundError:
                return {}
        controller.read_status_json = read_status
    original_atomic = atomic_json
    for module in (controller, sys.modules[__name__], sys.modules.get('common')):
        if module is None:
            continue
        for name in ('atomic_json', 'save'):
            original = getattr(module, name, None)
            if original is None:
                continue
            # The old supervisor save uses .partial; reuse the PID-bound
            # atomic writer so the existing lost-temp guard stays exact.
            writer = original_atomic if name == 'save' else original
            def write(path, *args, _original=writer, **kwargs):
                if not owns(path):
                    return _original(path, *args, **kwargs)
                return helper.retry_atomic_json(lambda: _original(path, *args, **kwargs), path)
            setattr(module, name, write)
    controller._suite_control_io_root = str(root)
    print(json.dumps(dict(event='suite_control_io_installed', root=str(root),
        helper=str(helper_path), sha256=hashlib.sha256(helper_path.read_bytes()).hexdigest(),
        pid=os.getpid())), flush=True)
