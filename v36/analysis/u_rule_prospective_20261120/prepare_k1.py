"""Build the K1 canonical pre-run contract from existing evidence and cheap checks."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from .k1_worker import CAPS


ROOT = Path.cwd()
D = Path('analysis/u_rule_prospective_20261120')
B = Path('analysis/ext_B_20261119')
MODEL = Path('models/gemma-2-2b')
TC = Path('models/gemma_scope/gemma-2-2b/layer_22/width_16k/average_l0_68/params.npz')
MODULE = 'analysis.u_rule_prospective_20261120.k1_worker'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def check_cmd(*argv):
    return subprocess.check_output([sys.executable, *argv], encoding='utf-8').strip()


def main():
    from . import predict
    from transformers import AutoTokenizer

    freeze = read(D / 'FROZEN.json')
    for name, digest in freeze['sha256'].items():
        assert hashlib.sha256((D / name).read_bytes()).hexdigest() == digest
    blocks = predict.RB.name_blocks()
    ids = [{b['block'] for b in split} for split in blocks]
    assert list(map(len, ids)) == [32, 64] and ids[0].isdisjoint(ids[1])
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    alignment = []
    for split in blocks:
        records = predict.RB.records(split)
        recipients = tokenizer([r['text'] for r in records])['input_ids']
        donors = tokenizer([r['donor'] for r in records])['input_ids']
        assert all(len(seq) > 1 and seq[0] == tokenizer.bos_token_id for seq in recipients + donors)
        assert all(a[-1] == b[-1] for a, b in zip(recipients, donors))
        alignment.append({'blocks': len(split), 'pairs': len(records), 'matched_last_tokens': len(recipients)})
    readout = tokenizer([' she', ' he'], add_special_tokens=False)['input_ids']
    assert readout == [[1284], [693]]
    assert [item['pairs'] for item in alignment] == [128, 256]

    provenance = read(MODEL / 'DOWNLOAD_PROVENANCE.json')
    weights = {str(MODEL / name).replace('\\', '/'): info['sha256']
               for name, info in provenance['files'].items() if name.endswith('.safetensors')}
    assert sorted(weights) == sorted(p.as_posix() for p in MODEL.glob('*.safetensors'))
    write(D / 'k1_weights.json', {'files': weights})

    pilot_path = B / 'pilot_gemma-2-2b.json'
    pilot = read(pilot_path)
    assert pilot['equiv_ok'] and pilot['equiv_insert_vs_zpatch'] <= 1e-4
    assert min(pilot['fvu']['gate_text'].values()) <= 0.50
    # Same Stream, Site, tokenizer and CPU code as EXT-B. Charge a second factor
    # on prediction and reserve five minutes for startup, readout-free algebra and hashing.
    projected_s = 12 * pilot['collect_s'] + 2 * 96 * pilot['predict_s'] + 300
    assert projected_s < 1800
    score_test = json.loads(check_cmd(str(D / 'score.py'), '--selftest'))
    worker_test = json.loads(check_cmd('-m', MODULE, '--selftest'))
    assert score_test['ok'] and worker_test == {'ok': True, 'caps': CAPS}
    result = B / 'result_gemma-2-2b.json'
    assert result.exists() and not (D / 'predictions_g2.json').exists()
    frozen_tag = subprocess.check_output(['git', 'rev-parse', freeze['freeze_tag']], encoding='utf-8').strip()
    assert frozen_tag.startswith(freeze['commit'])

    evidence = D / 'k1_evidence.json'
    write(evidence, {
        'hooks': {'equiv_insert_vs_zpatch': pilot['equiv_insert_vs_zpatch'],
                  'scope': 'EXT-B same model/site L22; K1 collects native deltas and makes local predictions, with no patched readout effects.'},
        'data': {'tokenizer_ok': True, 'alignment': alignment, 'readout_token_ids': readout,
                 'revision': provenance['revision'], 'frozen_predictor_tag': frozen_tag,
                 'existing_ext_b_outcome': True, 'predictions_materialized_before_outcome': False},
        'pilot': {'projected_s': projected_s, 'fvu_min': min(pilot['fvu']['gate_text'].values()),
                  'estimated_not_measured_end_to_end': True, 'reserve_s': 300,
                  'scope': 'K1 reuses EXT-B per-batch timings and omits all patched-readout/null scoring forwards.'},
        'accounting': {'caps': CAPS, 'forward_cap': sum(CAPS.values()), 'backward': 0,
                       'scope': 'Counts batched full/suffix calls and each local native/JVP/TC evaluation; not token-by-token FLOPs.'},
        'restart': {'checkpoint_and_cap_selftest_ok': worker_test['ok'], 'scorer_selftest_ok': score_test['ok']},
    })
    schedule = D / 'k1_schedule.json'
    write(schedule, {'operations': [{'id': f'{kind}_{i + 1}', 'kind': 'forward'}
                                   for kind, n in CAPS.items() for i in range(n)]})

    files = [D / name for name in ('PREREG.md', 'FROZEN.json', 'ANEKS_U1.md', 'predict.py', 'score.py',
                                    'k1_worker.py', 'prepare_k1.py')]
    files += [B / name for name in ('run.py', 'extlib.py', 'FROZEN.json', 'REVIEW_OPUS_R2.md')]
    files += [pilot_path, result, TC, Path('analysis/cheap_tests_20261118/common.py'),
              Path('tools/waiter_u_rule.py'), Path('analysis/ext_chain_20261119/B_gemma2_DONE')]
    corpus = Path('analysis/AB_confirmatory_execution_20261101/corpus')
    files += [corpus / name for name in ('qualified_pools_v1.json', 'corpus_v1.json')]
    files += [MODEL / name for name in provenance['files'] if not name.endswith('.safetensors')]
    files += [MODEL / 'DOWNLOAD_PROVENANCE.json']
    files += [p for p in (Path('analysis/__init__.py'), D / '__init__.py') if p.exists()]

    def gate(category, pointer, op, expected, reason):
        return dict(id=category, category=category, evidence=evidence.as_posix(),
                    pointer=pointer, op=op, expected=expected, reason=reason)

    write(D / 'k1_contract.json', {
        'schema_version': 1, 'id': 'U_RULE_K1_GEMMA2', 'kind': 'experiment', 'primary_agent': '/root',
        'purpose': 'Predict the best readout method at six doses without readout labels, using the frozen vector-FIT rule.',
        'tracked_files': [p.as_posix() for p in files], 'tracked_trees': [],
        'input_manifests': [(D / 'k1_weights.json').as_posix()], 'circuits': [],
        'gates': [gate('hooks', '/hooks/equiv_insert_vs_zpatch', 'le', 1e-4, 'Inherited EXT-B hook equivalence at Gemma-2 L22.'),
                  gate('data', '/data/tokenizer_ok', 'eq', True, 'Local tokenizer and disjoint FIT/TEST checked.'),
                  gate('pilot', '/pilot/projected_s', 'le', 1800, 'Prediction-only scope estimated below 30 minutes from EXT-B primitives.'),
                  gate('accounting', '/accounting/forward_cap', 'eq', sum(CAPS.values()), 'Worker logs all calls against explicit caps.'),
                  gate('restart', '/restart/checkpoint_and_cap_selftest_ok', 'eq', True, 'Atomic capture checkpoints bound to reviewed inputs.')],
        'structural_scope': 'No reduced circuit. K1 extracts L22 pre-FFN activation, predicts native post-FFN changes, and later scores against a separately frozen EXT-B outcome.',
        'entrypoint': {'module': MODULE, 'args': []}, 'schedule': schedule.as_posix(),
        'budget': {'forward': sum(CAPS.values()), 'backward': 0},
    })
    print(f'K1 preflight: {alignment}; ETA {projected_s / 60:.1f} min; budget {sum(CAPS.values())} calls')


if __name__ == '__main__':
    main()
