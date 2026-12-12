"""Process wiring for the bounded-working-set distributed trainer.

The protocol is unchanged in role: every worker encodes its own occurrences,
only normalized features cross the boundary, the parent redistributes the full
feature set, each worker differentiates its own anchor rows against every
global key, feature derivatives return to the owning worker for the tower
pullback, and parameter gradients are summed before a single Adam commit.

What changes is the footprint. Workers stream the objective in fixed global
key tiles and recompute hidden activations in row tiles, so neither the full
N x N comparison matrices nor the full two-tower hidden activations are held.
All reduction tiles are global positions, therefore every shard shape
reproduces the full-batch reference arithmetic within rounding.
"""
import multiprocessing as mp
import os
import time
import tracemalloc
import numpy as np
from .pairs import Registry
from .schedule import shard, balanced
from .towers import StreamEncoder
from .objective import shard_contribution, merge_feature_contributions
from .gradients import owned, parameter_sum_hi
from .state import commit, commit_streaming
from .transport import Session, worker_receive


def _worker(conn):
    try:
        while True:
            msg = conn.recv()
            if msg is None:
                return
            step, phase, payload = msg
            if phase != 'start':
                raise RuntimeError('expected start')
            pairs, params, scale, crash = payload
            if crash:
                os._exit(23)
            # Tracing starts only after the step's raw inputs and model are
            # available; their buffers are owned by the caller and excluded.
            tracemalloc.start()
            dl = params['left_w1'].shape[0]
            dr = params['right_w1'].shape[0]
            left = np.asarray([p.left for p in pairs], dtype=float).reshape(-1, dl)
            right = np.asarray([p.right for p in pairs], dtype=float).reshape(-1, dr)
            enc_l = StreamEncoder(left, params, 'left')
            enc_r = StreamEncoder(right, params, 'right')
            conn.send((step, 'features', (enc_l.y, enc_r.y, os.getpid())))
            aa, bb, ix = worker_receive(conn, step, 'global')
            if len(ix):
                result = shard_contribution(aa, bb, ix, scale, len(aa))
            else:
                result = _empty_contribution(aa, bb)
            conn.send((step, 'contribution', result))
            # Global features and the objective contribution are no longer
            # needed; release them before the tower pullback so the two large
            # phases never stack their working sets.
            del aa, bb, ix, result
            ga, gb = worker_receive(conn, step, 'owned_gradient')
            pg = enc_l.pullback(ga)
            pg.update(enc_r.pullback(gb))
            # Serialization of the final gradient is part of the traced window.
            conn.send((step, 'parameter_gradient', pg))
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            conn.send((step, 'allocation_peak', peak))
            del pairs, params, left, right, enc_l, enc_r, ga, gb, pg, payload, msg
    except (EOFError, BrokenPipeError):
        pass
    finally:
        conn.close()


def _empty_contribution(aa, bb):
    # An empty shard still participates in the protocol; it contributes
    # nothing to any global accumulator. Both feature gradients are DD pairs.
    zero_a = (np.zeros_like(aa), np.zeros_like(aa))
    zero_b = (np.zeros_like(bb), np.zeros_like(bb))
    return (0.0, zero_a, zero_b, 0.0)


class Trainer:
    def __init__(self, world=2, timeout=15.):
        if not isinstance(world, int) or world < 1:
            raise ValueError('positive world required')
        self.world = world
        self.timeout = timeout
        self._counter = 0
        self._workers = []
        self._connections = []

    def _start(self):
        context = mp.get_context('spawn')
        for _ in range(self.world):
            parent, child = context.Pipe()
            proc = context.Process(target=_worker, args=(child,), daemon=True)
            proc.start()
            child.close()
            self._workers.append(proc)
            self._connections.append(parent)

    def close(self):
        # Never send a shutdown frame to a peer that may have stopped reading.
        for proc in self._workers:
            if proc.is_alive():
                proc.terminate()
        for conn in self._connections:
            conn.close()
        for proc in self._workers:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.kill()
                proc.join()
        self._workers = []
        self._connections = []

    def __enter__(self):
        self._start()
        return self

    def __exit__(self, *args):
        self.close()

    def step(self, state, pairs, counts=None, crash_rank=None):
        registry = Registry()
        for p in pairs:
            registry.add(p)
        if len(registry) != len(pairs):
            raise ValueError('deduplicate retransmission before scheduling')
        counts = balanced(len(pairs), self.world) if counts is None else counts
        if len(counts) != self.world:
            raise ValueError('one count per worker')
        pieces = shard(pairs, counts)
        if not pairs:
            return state, {'loss': 0., 'worker_pids': [], 'skipped': True}
        if not self._workers:
            self._start()
        self._counter += 1
        session = Session(self._connections, self._counter, self.timeout)
        start = time.perf_counter()
        try:
            for rank, part in enumerate(pieces):
                session.send(rank, 'start', (part, state.params, state.log_scale,
                                             rank == crash_rank))
            features = session.receive('features')
            a = np.concatenate([x[0] for x in features])
            b = np.concatenate([x[1] for x in features])
            ix = []
            offset = 0
            for rank, n in enumerate(counts):
                local = np.arange(offset, offset + n)
                ix.append(local)
                offset += n
                session.send(rank, 'global', (a, b, local))
            contributions = session.receive('contribution')
            loss, ga, gb, scale_gradient = merge_feature_contributions(
                contributions, len(pairs), a.shape[1])
            # Feature contributions are fully merged; drop the per-shard pairs
            # and the redistributed full feature matrices before the tower
            # gradients arrive, so these full-length arrays do not stack.
            del contributions, a, b
            for rank, local in enumerate(ix):
                session.send(rank, 'owned_gradient',
                             (owned(ga, local), owned(gb, local)))
            del ga, gb
            completed = session.receive('parameter_gradient')
            peaks = session.receive('allocation_peak')
            gradients = parameter_sum_hi(completed, state.params)
            # Per-shard gradient pieces are no longer needed once merged.
            del completed
            # No state is published until every shard's gradient is present.
            updated = commit_streaming(state, gradients, scale_gradient)
            return updated, {
                'loss': loss,
                'gradients': gradients,
                'scale_gradient': scale_gradient,
                'worker_pids': [x[2] for x in features],
                'worker_traced_peak_bytes': peaks,
                'wire_bytes_sent': session.bytes_sent,
                'seconds': time.perf_counter() - start,
                'counts': list(counts),
            }
        except BaseException:
            # A mid-step failure tears the whole group down; the input State is
            # untouched and the next call rebuilds workers and retries the
            # identical logical batch.
            self.close()
            raise


def reference(state, pairs):
    """Full-batch reference through the same deterministic streaming primitives.

    This is the single-process full batch; numerically equivalent training is
    exposed by :func:`reference_sharded`, which reproduces the exact shard
    layout a distributed run uses so the two agree to the bit.
    """
    if not pairs:
        return state, {'loss': 0.}
    total = len(pairs)
    left = np.asarray([p.left for p in pairs], dtype=np.float64)
    right = np.asarray([p.right for p in pairs], dtype=np.float64)
    enc_l = StreamEncoder(left, state.params, 'left')
    enc_r = StreamEncoder(right, state.params, 'right')
    contribution = shard_contribution(
        enc_l.y, enc_r.y, np.arange(total), state.log_scale, total)
    loss, ga, gb, gs = merge_feature_contributions(
        [contribution], total, enc_l.y.shape[1])
    pg = enc_l.pullback(ga)
    pg.update(enc_r.pullback(gb))
    return commit_streaming(state, pg, gs), {
        'loss': loss, 'gradients': pg, 'scale_gradient': gs}


def reference_sharded(state, pairs, counts):
    """Reference replayed over the exact shard layout of a distributed step.

    Every per-shard computation (objective contribution and tower pullback
    high term) uses the identical primitives as the workers, and all joins use
    the same rank-order double-double merges, so the returned loss, gradients
    and optimizer state are bit-identical to :meth:`Trainer.step` for these
    ``counts``. Empty shards contribute nothing but are kept in rank order.
    """
    if not pairs:
        return state, {'loss': 0.}
    total = len(pairs)
    left = np.asarray([p.left for p in pairs], dtype=np.float64)
    right = np.asarray([p.right for p in pairs], dtype=np.float64)
    full_l = StreamEncoder(left, state.params, 'left')
    full_r = StreamEncoder(right, state.params, 'right')
    a, b = full_l.y, full_r.y
    zero_a = (np.zeros_like(a), np.zeros_like(a))
    zero_b = (np.zeros_like(b), np.zeros_like(b))

    contributions = []
    param_pieces = []
    offset = 0
    for n in counts:
        if n:
            ix = np.arange(offset, offset + n)
            contributions.append(
                shard_contribution(a, b, ix, state.log_scale, total))
            enc_l = StreamEncoder(left[offset:offset + n], state.params, 'left')
            enc_r = StreamEncoder(right[offset:offset + n], state.params, 'right')
            # Feature gradients for this shard's owned rows are produced below
            # after the global merge; recompute the global gradient first.
            param_pieces.append((offset, n, enc_l, enc_r))
        else:
            contributions.append((0.0, zero_a, zero_b, 0.0))
        offset += n

    loss, ga, gb, gs = merge_feature_contributions(
        contributions, total, a.shape[1])
    pieces = []
    for offset, n, enc_l, enc_r in param_pieces:
        piece = enc_l.pullback(ga[offset:offset + n])
        piece.update(enc_r.pullback(gb[offset:offset + n]))
        pieces.append(piece)
    gradients = parameter_sum_hi(pieces, state.params)
    return commit_streaming(state, gradients, gs), {
        'loss': loss, 'gradients': gradients, 'scale_gradient': gs}
