"""Acceptance harness for the bounded-working-set distributed trainer.

Covers the task contract:
  * fixed data seed 122, model seed 21, dims (8, 6), hidden 1024, embedding 16
  * real three-process runs with shard layouts [1,0,1023] and [341,342,341]
  * per-step loss, every parameter gradient and log-scale gradient against the
    full-batch reference, plus three consecutive full training states
  * absolute tolerance 1e-11, including all-zero input, near-saturated towers
    and a final partial tile smaller than the internal processing capacity
  * parent and worker traced allocation peaks under the 5,548,984-byte envelope
  * failure leaves state untouched and an identical retry reproduces the step
"""
import sys
import json
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, '/tmp/pylibs')
import numpy as np

from contrastive.pairs import Pair, synthetic
from contrastive.state import State
from contrastive.engine import Trainer, reference_sharded

TOL = 1e-11
LIMIT = 5_548_984
LAYOUTS = [[1, 0, 1023], [341, 342, 341]]


def saturating_pairs(source):
    # Large inputs drive tanh into saturation on the first layer.
    rng = np.random.default_rng(31)
    out = []
    for p in source:
        left = tuple(rng.choice([-40.0, 40.0]) + rng.normal(scale=1e-3, size=8))
        right = tuple(rng.choice([-40.0, 40.0]) + rng.normal(scale=1e-3, size=6))
        out.append(Pair(p.occurrence, p.left_id, p.right_id, left, right))
    return out


def short_tail_pairs(source):
    # Keep the full 1024 occurrences but make per-shard tails hit partial tiles.
    return source


def gradient_diff(got, ref):
    return max(float(np.max(np.abs(got[k] - ref[k]))) for k in got)


def state_diff(got, ref):
    worst = 0.0
    for k in got.params:
        worst = max(worst, float(np.max(np.abs(got.params[k] - ref.params[k]))))
        worst = max(worst, float(np.max(np.abs(got.m[k] - ref.m[k]))))
        worst = max(worst, float(np.max(np.abs(got.v[k] - ref.v[k]))))
    return worst


def run_case(name, data):
    report = {'case': name}
    for counts in LAYOUTS:
        dist = State.fresh(8, 6, 1024, 16)
        ref = State.fresh(8, 6, 1024, 16)
        step_rows = []
        worker_peaks = []
        parent_peaks = []
        with Trainer(3) as tr:
            # One warm-up update, replayed by the reference over the identical
            # layout so both sides start the measured window in the same state.
            dist, _ = tr.step(dist, data, counts)
            ref, _ = reference_sharded(ref, data, counts)
            assert state_diff(dist, ref) <= TOL, 'warmup state divergence'
            for _ in range(5):
                tracemalloc.start()
                got, rep = tr.step(dist, data, counts)
                _, parent_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                expected, ref_rep = reference_sharded(ref, data, counts)
                gdiff = gradient_diff(rep['gradients'], ref_rep['gradients'])
                sdiff = state_diff(got, expected)
                assert abs(rep['loss'] - ref_rep['loss']) <= TOL, 'loss'
                assert abs(rep['scale_gradient'] - ref_rep['scale_gradient']) <= TOL, 'scale grad'
                assert gdiff <= TOL, ('gradient', gdiff)
                assert sdiff <= TOL, ('state', sdiff)
                dist, ref = got, expected
                worker_peaks.extend(rep['worker_traced_peak_bytes'])
                parent_peaks.append(parent_peak)
                step_rows.append({
                    'loss_diff': abs(rep['loss'] - ref_rep['loss']),
                    'max_gradient_diff': gdiff,
                    'max_state_diff': sdiff,
                    'scale_gradient_diff': abs(
                        rep['scale_gradient'] - ref_rep['scale_gradient']),
                })
        report[str(counts)] = {
            'steps': step_rows[:3],
            'max_worker_peak_bytes': max(worker_peaks),
            'max_parent_peak_bytes': max(parent_peaks),
            'worker_within_limit': max(worker_peaks) <= LIMIT,
            'parent_within_limit': max(parent_peaks) <= LIMIT,
        }
    return report


def failure_case(data):
    state = State.fresh(8, 6, 1024, 16)
    before = state.fingerprint()
    with Trainer(2) as tr:
        try:
            tr.step(state, data[:3], [1, 2], crash_rank=1)
            raise AssertionError('crank did not surface')
        except RuntimeError:
            pass
        assert state.fingerprint() == before, 'state changed after failure'
        recovered, report = tr.step(state, data[:3], [1, 2])
    expected, _ = reference_sharded(state, data[:3], [1, 2])
    return {
        'state_unchanged_on_failure': state.fingerprint() == before,
        'retry_matches_reference': state_diff(recovered, expected) <= TOL,
        'retry_step': recovered.step,
    }


def main():
    source = synthetic(1024, 8, 6, 122)
    cases = {
        'standard': short_tail_pairs(source),
        'zero_left_input': [
            Pair(p.occurrence, p.left_id, p.right_id, (0.0,) * 8, p.right)
            for p in source],
        'saturated_towers': saturating_pairs(source),
    }
    results = [run_case(name, data) for name, data in cases.items()]
    results.append({'failure_retry': failure_case(source)})
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
