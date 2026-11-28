"""Run the frozen K1 predictor under the reviewed operation cap."""
import json
from pathlib import Path
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
CAPS = {'full': 8, 'suffix': 4, 'native': 37, 'jvp': 18, 'transcoder': 40}


class Budget:
    def __init__(self, path):
        self.path = path
        self.used = dict.fromkeys(CAPS, 0)
        self.started = time.monotonic()

    def reserve(self, kind):
        if self.used[kind] >= CAPS[kind]:
            raise RuntimeError(f'K1 operation cap exceeded: {kind}')
        self.used[kind] += 1
        with self.path.open('a', encoding='utf-8') as ledger:
            ledger.write(json.dumps({'reserve': kind, 'counts': self.used}) + '\n')

    def counted(self, kind, operation, *args, **kwargs):
        self.reserve(kind)
        result = operation(*args, **kwargs)
        with self.path.open('a', encoding='utf-8') as ledger:
            ledger.write(json.dumps({'ok': kind, 'counts': self.used}) + '\n')
        return result


def restore(path, identity, n, width):
    with np.load(path, allow_pickle=False) as data:
        if data['identity'].item() != identity:
            raise ValueError(f'Checkpoint belongs to another snapshot: {path}')
        arrays = {key: data[key] for key in ('z', 'd')}
    if any(a.shape != (n, width) or a.dtype != np.float32 or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError(f'Invalid checkpoint activation array: {path}')
    return arrays


def save(path, identity, arrays):
    temp = path.with_suffix('.tmp.npz')
    np.savez(temp, identity=identity, **arrays)
    temp.replace(path)


def run():
    from . import predict
    import torch

    snapshot = json.loads((HERE / 'pre_run_k1_snapshot.json').read_text(encoding='utf-8'))
    identity = snapshot['snapshot_sha256']
    torch.set_num_threads(2)
    cache = HERE / 'k1_runtime'
    cache.mkdir(exist_ok=True)
    attempt = cache / f'ledger_{time.time_ns()}.jsonl'
    budget = Budget(attempt)
    original_stream = predict.Stream
    original_collect = predict.RB.collect
    original_save = predict.save_json
    restored = 0
    output = HERE / 'predictions_g2.json'
    pending = cache / f'pending_{attempt.stem}.json'

    def stream(*args, **kwargs):
        model = original_stream(*args, **kwargs)
        base_forward = model.base.forward

        def recorded_forward(*args, **kwargs):
            kind = 'full' if len(model.base.layers) == model.L else 'suffix'
            return budget.counted(kind, base_forward, *args, **kwargs)

        model.base.forward = recorded_forward
        return model

    def collect(patcher, site, records):
        nonlocal restored
        size = len(records)
        if size not in (128, 256):
            raise ValueError(f'Unexpected K1 split size: {size}')
        path = cache / f'collect_{size}.npz'
        if path.exists():
            arrays = restore(path, identity, size, patcher.S.cfg.hidden_size)
            restored += 1
        else:
            captured = original_collect(patcher, site, records)
            arrays = {key: captured[key].numpy() for key in ('z', 'd')}
            save(path, identity, arrays)
        completed = 1 if size == 128 else 2
        print(f'K1 collect {completed}/2 ({completed / 2:.0%}), {time.monotonic() - budget.started:.1f} s elapsed', flush=True)
        return {key: torch.from_numpy(array) for key, array in arrays.items()}

    def measured(method, kind):
        def wrapped(*args, **kwargs):
            return budget.counted(kind, method, *args, **kwargs)
        return wrapped

    for method, kind in [('f', 'native'), ('taylor', 'jvp'), ('tc', 'transcoder')]:
        setattr(predict.RB.Site, method, measured(getattr(predict.RB.Site, method), kind))
    predict.Stream = stream
    predict.RB.collect = collect
    predict.save_json = lambda path, data: original_save(pending if Path(path) == output else path, data)
    predict.main('g2')
    expected = dict(CAPS, full=CAPS['full'] - 2 * restored, suffix=CAPS['suffix'] - 2 * restored)
    if budget.used != expected:
        raise RuntimeError(f'K1 operation accounting mismatch: {budget.used}, expected {expected}')
    pending.replace(output)


def selftest():
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as folder:
        path = Path(folder) / 'collect.npz'
        arrays = {'z': np.ones((2, 3), dtype=np.float32), 'd': np.zeros((2, 3), dtype=np.float32)}
        save(path, 'test', arrays)
        assert all(np.array_equal(restore(path, 'test', 2, 3)[k], v) for k, v in arrays.items())
        for identity, width in [('other', 3), ('test', 4)]:
            try:
                restore(path, identity, 2, width)
            except ValueError:
                pass
            else:
                raise AssertionError('Incompatible checkpoint accepted')
        ledger = Path(folder) / 'ledger.jsonl'
        budget = Budget(ledger)
        for _ in range(CAPS['full']):
            assert budget.counted('full', lambda: 42) == 42
        try:
            budget.reserve('full')
        except RuntimeError:
            pass
        else:
            raise AssertionError('Budget cap not enforced')
        assert len(ledger.read_text(encoding='utf-8').splitlines()) == 2 * CAPS['full']
    print(json.dumps({'ok': True, 'caps': CAPS}))


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        selftest()
    else:
        run()
