"""Two-tower encoders with a streaming, shard-independent pullback.

The public model is unchanged: affine + tanh, linear projection, normalization
by sqrt(sum(z^2)+1e-12), float64 parameters. Two things keep the working set
and the rounding under control:

* Only inputs, normalized features and norms are retained. Hidden activations
  are regenerated in row tiles during the backward pass, so the full
  rows x hidden activation never lives in long-term storage.
* Every contraction over the row axis is accumulated as a double-double
  (Knuth TwoSum) sum of per-row rank-1 products. That representation is
  associative, so contiguous shards re-joined in rank order reproduce the
  full-batch accumulation bit for bit, including saturated/zero towers whose
  normalized gradient is amplified through the 1e-12 norm floor.
"""
import numpy as np
from .numerics import gemm, dd_gemm, DDExactAccumulator, ScratchWorkspace, RTILE

NORM_FLOOR = 1e-12


def initialize(left_dim, right_dim, hidden, output, seed=21):
    if min(left_dim, right_dim, hidden, output) < 1:
        raise ValueError('positive model dimensions required')
    rng = np.random.default_rng(seed)
    p = {}
    for side, d in (('left', left_dim), ('right', right_dim)):
        p[side + '_w1'] = rng.normal(size=(d, hidden)) / np.sqrt(d)
        p[side + '_b1'] = np.zeros(hidden)
        p[side + '_w2'] = rng.normal(size=(hidden, output)) / np.sqrt(hidden)
    return p


def _finite(a):
    return np.isfinite(a).all()


def encode(x, params, side):
    """Reference forward pass; returns features and the full local cache."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != params[side + '_w1'].shape[0] or not _finite(x):
        raise ValueError('encoder input dimension or finiteness')
    h = np.tanh(gemm(x, params[side + '_w1']) + params[side + '_b1'])
    z = gemm(h, params[side + '_w2'])
    norm = np.sqrt(np.sum(z * z, axis=1, keepdims=True) + NORM_FLOOR)
    y = z / norm
    if not _finite(y):
        raise ValueError('nonfinite encoder output')
    return y, (x, h, y, norm)


def pullback(grad, cache, params, side):
    """Reference pullback over a fully retained cache (ordinary float64)."""
    x, h, y, norm = cache
    dz = (grad - y * np.sum(grad * y, axis=1, keepdims=True)) / norm
    dh = gemm(dz, params[side + '_w2'].T) * (1 - h * h)
    result = {
        side + '_w2': gemm(h.T, dz),
        side + '_w1': gemm(x.T, dh),
        side + '_b1': dh.sum(axis=0),
    }
    if not all(_finite(g) for g in result.values()):
        raise ValueError('nonfinite tower gradient')
    return result


class StreamEncoder:
    """Forward pass retaining only inputs, normalized features and norms."""

    def __init__(self, x, params, side):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != params[side + '_w1'].shape[0] or not _finite(x):
            raise ValueError('encoder input dimension or finiteness')
        self.x = x
        self.params = params
        self.side = side
        rows = x.shape[0]
        emb = params[side + '_w2'].shape[1]
        self.y = np.empty((rows, emb), dtype=np.float64)
        self.norm = np.empty((rows, 1), dtype=np.float64)
        self._forward()

    def _hidden(self, x_tile):
        return np.tanh(dd_gemm(x_tile, self.params[self.side + '_w1'])
                       + self.params[self.side + '_b1'])

    def _forward(self):
        w2 = self.params[self.side + '_w2']
        for r0 in range(0, self.x.shape[0], RTILE):
            r1 = min(r0 + RTILE, self.x.shape[0])
            h = self._hidden(self.x[r0:r1])
            # dd_gemm reduces the hidden axis in one fixed element order, so a
            # row's projection is identical regardless of the shard row count.
            z = dd_gemm(h, w2)
            n = np.sqrt(np.sum(z * z, axis=1, keepdims=True) + NORM_FLOOR)
            self.norm[r0:r1] = n
            self.y[r0:r1] = z / n
        if not _finite(self.y):
            raise ValueError('nonfinite encoder output')

    def _tile_derivatives(self, r0, r1, grad):
        """Recompute the hidden tile and its back-propagated dh/dz for rows."""
        x_tile = self.x[r0:r1]
        y_tile = self.y[r0:r1]
        n_tile = self.norm[r0:r1]
        g_tile = grad[r0:r1]
        h = self._hidden(x_tile)
        dz = (g_tile - y_tile * np.sum(g_tile * y_tile, axis=1, keepdims=True)) / n_tile
        # dd_gemm keeps a fixed contraction order, avoiding gemv/gemm path
        # differences for single-row shards.
        dh = dd_gemm(dz, self.params[self.side + '_w2'].T) * (1 - h * h)
        return x_tile, h, dz, dh

    def pullback(self, grad):
        """Row-axis accumulation with recomputed hidden tiles.

        The row contraction is a double-double sum of exact per-row terms; only
        the float64 high term is returned. Each shard high term is an exact
        float64 quantity, so the parent folds shard high terms in rank order
        with the same deterministic double-double merge the full-batch
        reference uses when replayed over the identical shard layout. Scans
        export a high term before creating the next accumulator.
        """
        if grad.shape != self.y.shape or not _finite(grad):
            raise ValueError('invalid encoder gradient')
        side = self.side
        w1 = self.params[side + '_w1']
        w2 = self.params[side + '_w2']
        rows = self.x.shape[0]
        # One shared scratch workspace: accumulators borrow TwoSum buffers by
        # shape, so coexisting w1/bias accumulators do not each carry scratch.
        ws = ScratchWorkspace()

        # Scan 1: second-layer weight gradient (h outer dz).
        acc_w2 = DDExactAccumulator(w2.shape, ws)
        for r0 in range(0, rows, RTILE):
            r1 = min(r0 + RTILE, rows)
            _, h, dz, _ = self._tile_derivatives(r0, r1, grad)
            for r in range(r1 - r0):
                acc_w2.add_outer(h[r], dz[r])
        w2_hi = acc_w2.hi.copy()
        del acc_w2

        # Scan 2: first-layer weight and bias gradients (x outer dh; dh sum).
        acc_w1 = DDExactAccumulator(w1.shape, ws)
        acc_b1 = DDExactAccumulator(w1.shape[1], ws)
        for r0 in range(0, rows, RTILE):
            r1 = min(r0 + RTILE, rows)
            x_tile, _, _, dh = self._tile_derivatives(r0, r1, grad)
            for r in range(r1 - r0):
                acc_w1.add_outer(x_tile[r], dh[r])
                acc_b1.add(dh[r])
        result = {
            side + '_w2': w2_hi,
            side + '_w1': acc_w1.hi.copy(),
            side + '_b1': acc_b1.hi.copy(),
        }
        if not all(_finite(g).all() for g in result.values()):
            raise ValueError('nonfinite tower gradient')
        return result
