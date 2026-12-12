"""Occurrence-diagonal symmetric contrastive objective.

The logical batch keeps every occurrence as a negative for every anchor, but
the N x N score/intermediate matrices are never materialized: keys are scanned
in fixed-size global tiles with an online softmax, then scanned a second time
for gradients. Tile boundaries are global positions, so a worker holding any
contiguous anchor shard accumulates its rows in exactly the same order as the
full-batch reference.
"""
import numpy as np
from .numerics import (gemm, dd_gemm, dd_merge_pairs, DDExactAccumulator,
                       ScratchWorkspace, RTILE)

# Fixed global key tile for the streamed softmax. Bounds the score/probability
# comparison intermediates to a few rows times this many keys regardless of the
# logical batch size. The full-batch reference and every shard scan the same
# global key positions, so this only bounds memory, never the math.
KEY_TILE = 16
INV2 = 0.5


def _validate(left, right, indices, log_scale):
    n = len(left)
    ix = np.asarray(indices, dtype=np.int64)
    if n != len(right) or n < 1 or len(np.unique(ix)) != len(ix) \
            or np.any(ix < 0) or np.any(ix >= n):
        raise ValueError('paired nonempty global feature set and unique local anchors required')
    if not np.isfinite(log_scale) or not -12 <= log_scale <= 12:
        raise ValueError('log scale outside supported range')
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('nonfinite features')
    return n, ix


def anchor_loss(left, right, indices, log_scale):
    """Reference dense implementation retained for unit-level checks.

    Returned full feature derivatives include both remote-key contributions.
    log_scale is the trainable log inverse temperature.
    """
    n, ix = _validate(left, right, indices, log_scale)
    scale = np.exp(log_scale)
    loss = 0.
    ga = np.zeros_like(left)
    gb = np.zeros_like(right)
    gs = 0.
    for a, b, reverse in ((left, right, False), (right, left, True)):
        dots = gemm(a[ix], b.T)
        s = dots * scale
        peak = s.max(axis=1, keepdims=True)
        expv = np.exp(s - peak)
        den = expv.sum(axis=1, keepdims=True)
        prob = expv / den
        rows = np.arange(len(ix))
        loss += float((np.log(den[:, 0]) + peak[:, 0] - s[rows, ix]).sum()) / (2 * n)
        prob[rows, ix] -= 1
        ds = prob / (2 * n)
        gs += float((ds * s).sum())
        anchor = gemm(ds, b) * scale
        keys = gemm(ds.T, a[ix]) * scale
        if reverse:
            gb[ix] += anchor
            ga += keys
        else:
            ga[ix] += anchor
            gb += keys
    return loss, ga, gb, gs


def _scalar_tiled(per_row):
    """Sum a per-row vector; scalar totals from contiguous shards are joined
    by the parent in rank order, the same order used by the full reference."""
    total = 0.0
    for r0 in range(0, len(per_row), RTILE):
        total += float(per_row[r0:r0 + RTILE].sum())
    return total


def _direction(a, b, ix, scale, n):
    """One CE direction streamed over fixed global key tiles.

    Returns per-anchor loss rows, anchor gradients (rows ix of the anchor
    feature), full key-feature gradients and the log-scale partial.
    """
    m = len(ix)
    emb = b.shape[1]
    anchors = a[ix]
    row_index = np.arange(m)
    neg_inf = -np.inf
    running_max = np.full(m, neg_inf, dtype=np.float64)
    running_den = np.zeros(m, dtype=np.float64)
    diag_s = np.zeros(m, dtype=np.float64)
    # Pass 1: online softmax statistics plus the diagonal score values.
    for t0 in range(0, n, KEY_TILE):
        t1 = min(t0 + KEY_TILE, n)
        s_t = dd_gemm(anchors, b[t0:t1].T) * scale
        tile_max = s_t.max(axis=1)
        new_max = np.maximum(running_max, tile_max)
        running_den = running_den * np.exp(running_max - new_max) \
            + np.exp(s_t - new_max[:, None]).sum(axis=1)
        running_max = new_max
        local = ix - t0
        hit = (local >= 0) & (local < (t1 - t0))
        if hit.any():
            diag_s[hit] = s_t[row_index[hit], local[hit]]
    log_den = np.log(running_den) + running_max
    loss_rows = (log_den - diag_s) / (2 * n)

    # Anchor gradients accumulate across key tiles; key gradients accumulate
    # across the (sharded) anchor axis. Both use the exact-term double-double
    # invariant so rank-order regrouping is bit-identical to the full batch.
    ws = ScratchWorkspace()
    g_anchor = DDExactAccumulator((m, emb), ws)
    # Key gradient output is full-length; its scratch is a single key-tile
    # sized accumulator reused for every tile, so no full-length temporaries.
    g_keys_hi = np.zeros((n, emb), dtype=np.float64)
    gs_rows = np.zeros(m, dtype=np.float64)
    # Pass 2: recompute tile scores, turn them into gradients immediately.
    for t0 in range(0, n, KEY_TILE):
        t1 = min(t0 + KEY_TILE, n)
        width = t1 - t0
        s_t = dd_gemm(anchors, b[t0:t1].T) * scale
        prob_t = np.exp(s_t - running_max[:, None]) / running_den[:, None]
        ds_t = prob_t / (2 * n)
        local = ix - t0
        hit = (local >= 0) & (local < width)
        if hit.any():
            ds_t[row_index[hit], local[hit]] -= 1.0 / (2 * n)
        # Anchor gradient: one exact term per key tile, fixed element order.
        g_anchor.add(dd_gemm(ds_t, b[t0:t1]) * scale)
        # Key gradient for this key tile: exact per-anchor rank-1 terms in
        # global anchor order, accumulated in a small tile-sized DD buffer,
        # then stored into the full-length output and the buffer released.
        tile_acc = DDExactAccumulator((width, emb), ws)
        for q in range(m):
            tile_acc.add((ds_t[q, :, None] * anchors[q, None, :]) * scale)
        g_keys_hi[t0:t1] = tile_acc.hi
        del tile_acc
        gs_rows += (ds_t * s_t).sum(axis=1)
    return (loss_rows, (g_anchor.hi, g_anchor.lo),
            (g_keys_hi, np.zeros_like(g_keys_hi)), _scalar_tiled(gs_rows))


def stream_anchor_loss(left, right, indices, log_scale):
    """Streaming counterpart of :func:`anchor_loss` with a bounded working set.

    Numerical results differ from the dense routine only by floating-point
    reordering; the routine is deterministic in the global key order, hence
    independent of the anchor shard shape.
    """
    n, ix = _validate(left, right, indices, log_scale)
    scale = np.exp(log_scale)
    loss_rows_a, anchor_a_dd, keys_b_dd, gs0 = _direction(left, right, ix, scale, n)
    loss_rows_b, anchor_b_dd, keys_a_dd, gs1 = _direction(right, left, ix, scale, n)
    ga = np.zeros_like(left)
    gb = np.zeros_like(right)
    # Anchor rows ix are unique to this call; place the DD high terms.
    ga[ix] = anchor_a_dd[0]
    gb[ix] = anchor_b_dd[0]
    ga += keys_a_dd[0]
    gb += keys_b_dd[0]
    loss = _scalar_tiled(loss_rows_a) + _scalar_tiled(loss_rows_b)
    if not (np.isfinite(ga).all() and np.isfinite(gb).all()):
        raise ValueError('nonfinite objective output')
    return loss, ga, gb, gs0 + gs1


def shard_contribution(left, right, indices, log_scale, n):
    """Objective output for one anchor shard, keeping DD gradient pairs.

    Returns ``(loss, ga_dd, gb_dd, gs)`` where each feature gradient is a
    double-double pair over all global rows (zeros on rows this shard does not
    touch). :func:`merge_feature_contributions` joins these in rank order.
    """
    ix = np.asarray(indices, dtype=np.int64)
    scale = np.exp(log_scale)
    loss_rows_a, anchor_a_dd, keys_b_dd, gs0 = _direction(left, right, ix, scale, n)
    loss_rows_b, anchor_b_dd, keys_a_dd, gs1 = _direction(right, left, ix, scale, n)

    # ga = forward anchor rows (on ix) + reverse key gradient (all rows).
    ga_hi = keys_a_dd[0].copy()
    ga_lo = keys_a_dd[1].copy()
    ga_anchor = np.zeros_like(left)
    ga_anchor[ix] = anchor_a_dd[0]
    ga_hi, ga_lo = dd_merge_pairs([(ga_hi, ga_lo),
                                   (ga_anchor, np.zeros_like(ga_anchor))])

    # gb = forward key gradient (all rows) + reverse anchor rows (on ix).
    gb_hi = keys_b_dd[0].copy()
    gb_lo = keys_b_dd[1].copy()
    gb_anchor = np.zeros_like(right)
    gb_anchor[ix] = anchor_b_dd[0]
    gb_hi, gb_lo = dd_merge_pairs([(gb_hi, gb_lo),
                                   (gb_anchor, np.zeros_like(gb_anchor))])

    loss = _scalar_tiled(loss_rows_a) + _scalar_tiled(loss_rows_b)
    if not (np.isfinite(ga_hi).all() and np.isfinite(gb_hi).all()):
        raise ValueError('nonfinite objective output')
    return loss, (ga_hi, ga_lo), (gb_hi, gb_lo), gs0 + gs1


def merge_feature_contributions(pieces, total, emb):
    """Join per-shard :func:`shard_contribution` outputs into global grads.

    Both feature gradients contract the sharded anchor axis, so every piece
    carries a double-double pair and the join is associative in rank order.
    """
    ga_hi = np.zeros((total, emb), dtype=np.float64)
    ga_lo = np.zeros_like(ga_hi)
    gb_hi = np.zeros((total, emb), dtype=np.float64)
    gb_lo = np.zeros_like(gb_hi)
    loss = 0.0
    gs = 0.0
    for loss_i, ga_dd_i, gb_dd_i, gs_i in pieces:
        loss += loss_i
        gs += gs_i
        ga_hi, ga_lo = dd_merge_pairs([(ga_hi, ga_lo), ga_dd_i])
        gb_hi, gb_lo = dd_merge_pairs([(gb_hi, gb_lo), gb_dd_i])
    if not (np.isfinite(ga_hi).all() and np.isfinite(gb_hi).all()):
        raise ValueError('nonfinite merged feature gradient')
    return loss, ga_hi, gb_hi, gs
