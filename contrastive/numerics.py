"""Shape-independent, shard-reproducible reduction primitives.

Two distinct problems are solved here.

1. A plain GEMM's reduction order depends on the operands' shapes (the row
   count M in particular). The same logical contraction split across
   differently sized shards can therefore return different rounded values.
   :func:`dd_gemm` evaluates the contraction axis one element at a time in a
   fixed order inside a double-double accumulator, so an output entry depends
   only on the input rows/columns it logically contains, never on how many
   surrounding rows the shard happens to hold (this also removes gemv/gemm
   path differences for single-row shards).

2. Reductions along the sharded (row/anchor) axis must be split across
   processes and re-joined in rank order. :class:`DDExactAccumulator` ingests
   only *exact* float64 terms, each paired with a zero low term; the resulting
   double-double accumulation is associative for contiguous regroupings. A
   :class:`ScratchWorkspace` lends reusable TwoSum scratch arrays so that many
   accumulators sharing a shape do not each carry their own scratch.
"""
import numpy as np

# Fixed row tile for streaming activations and scalar reductions. Kept small so
# a tile's GEMM/activation scratch and the per-tile comparison intermediates
# stay inside the small-batch working set; the same constant is used by the
# full-batch reference and every shard, so reduction order stays identical.
RTILE = 16


def gemm(a, b, out=None):
    """Plain deterministic ``a @ b`` with fixed contraction-axis tiles."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError('gemm requires compatible 2-D operands')
    m, k = a.shape
    n = b.shape[1]
    if out is None:
        out = np.zeros((m, n), dtype=np.float64)
    else:
        if out.shape != (m, n):
            raise ValueError('gemm output shape mismatch')
        out.fill(0.0)
    tile = 64
    for k0 in range(0, k, tile):
        k1 = min(k0 + tile, k)
        out += a[:, k0:k1] @ b[k0:k1, :]
    return out


# --- Double-double compensated arithmetic (Knuth TwoSum) ------------------

def two_sum(a, b):
    """Vectorized Knuth TwoSum; returns (sum, rounding error) arrays."""
    s = a + b
    b_virt = s - a
    a_virt = s - b_virt
    err = (a - a_virt) + (b - b_virt)
    return s, err


def dd_add(hi1, lo1, hi2, lo2):
    """Add two double-double numbers (array-wide)."""
    s, err = two_sum(hi1, hi2)
    low = lo1 + lo2 + err
    return two_sum(s, low)


def dd_merge_pairs(pairs):
    """Join per-shard double-double pairs in the given (rank) order."""
    if not pairs:
        raise ValueError('missing dd contributors')
    hi = np.zeros_like(pairs[0][0])
    lo = np.zeros_like(hi)
    for h, l in pairs:
        hi, lo = dd_add(hi, lo, h, l)
    return hi, lo


def _dd_gemm_core(a, b, hi, lo, val, s, x, y):
    k = a.shape[1]
    hi.fill(0.0)
    lo.fill(0.0)
    for t in range(k):
        np.multiply(a[:, t, None], b[None, t, :], out=val)
        # First Knuth TwoSum(hi, val); x/y carry the virtual operands and the
        # rounding error, then y is reused as the staged lo+err term.
        np.add(hi, val, out=s)
        np.subtract(s, hi, out=x)                 # x = b virtual
        np.subtract(s, x, out=y)                  # y = a virtual
        np.subtract(hi, y, out=val)               # val = hi - a virtual
        np.subtract(
            np.multiply(a[:, t, None], b[None, t, :]), x, out=y)  # y = value - b virtual
        np.add(val, y, out=val)                   # val = first rounding error
        np.add(lo, val, out=y)                    # y = lo + error (staged)
        # Second Knuth TwoSum(s, y); write results back into hi/lo directly.
        new_hi = s + y
        np.subtract(new_hi, s, out=x)             # x = b virtual 2
        b_virt2 = x
        np.subtract(new_hi, b_virt2, out=val)     # val = a virtual 2
        a_virt2 = val
        np.subtract(s, a_virt2, out=val)          # val = s - a virtual 2
        np.subtract(y, b_virt2, out=x)            # x = y - b virtual 2
        np.add(val, x, out=lo)
        hi = new_hi
    return hi


def dd_gemm(a, b):
    """Shape-independent matrix product via fixed-order double-double sum.

    The contraction axis is summed one element at a time in a fixed order, so
    an output entry is identical for any outer-dimension (shard) shape that
    contains the same logical operands. Only six arrays are used (the two
    persistent hi/lo accumulators and four reused scratch arrays), all in place,
    so a tiled product keeps a small, flat working set.
    """
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError('dd_gemm requires compatible 2-D operands')
    m, k = a.shape
    n = b.shape[1]
    hi = np.zeros((m, n), dtype=np.float64)
    lo = np.zeros_like(hi)
    val = np.empty((m, n), dtype=np.float64)
    s = np.empty((m, n), dtype=np.float64)
    x = np.empty((m, n), dtype=np.float64)
    y = np.empty((m, n), dtype=np.float64)
    return _dd_gemm_core(a, b, hi, lo, val, s, x, y).copy()


class ScratchWorkspace:
    """Reusable TwoSum scratch arrays keyed by array shape.

    Accumulators borrow scratch one at a time (their reductions are serialized
    by construction), so a whole tower's pullback keeps a single set of scratch
    arrays per distinct shape instead of one set per accumulator.
    """

    def __init__(self):
        self._by_shape = {}

    def get(self, shape):
        key = tuple(shape)
        buf = self._by_shape.get(key)
        if buf is None:
            buf = {name: np.empty(shape, dtype=np.float64) for name in
                   ('s', 'bv', 'av', 'err', 'tmp', 'lo2', 'value')}
            self._by_shape[key] = buf
        return buf


class DDExactAccumulator:
    """Double-double sum that only ingests exact ``(value, 0)`` terms.

    Only the two result arrays (hi, lo) are owned; TwoSum scratch is borrowed
    from a shared :class:`ScratchWorkspace`, so coexisting accumulators do not
    multiply scratch memory. The exact-term invariant makes contiguous
    regroupings bit-identical.
    """

    def __init__(self, shape, workspace):
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.hi = np.zeros(shape, dtype=np.float64)
        self.lo = np.zeros(shape, dtype=np.float64)
        self._ws = workspace
        self._shape = shape

    def _bufs(self):
        return self._ws.get(self._shape)

    def add(self, value):
        b = self._bufs()
        np.copyto(b['value'], value)
        np.add(self.hi, b['value'], out=b['s'])
        np.subtract(b['s'], self.hi, out=b['bv'])
        np.subtract(b['s'], b['bv'], out=b['av'])
        np.subtract(self.hi, b['av'], out=b['err'])
        np.subtract(b['value'], b['bv'], out=b['tmp'])
        np.add(b['err'], b['tmp'], out=b['err'])
        np.add(self.lo, b['err'], out=b['lo2'])
        np.add(b['s'], b['lo2'], out=b['bv'])       # bv holds new_hi
        np.subtract(b['bv'], b['s'], out=b['err'])  # err holds bv2
        np.subtract(b['bv'], b['err'], out=b['av'])  # av holds av2
        np.subtract(b['s'], b['av'], out=b['err'])
        np.subtract(b['lo2'], b['err'], out=b['tmp'])
        np.add(b['err'], b['tmp'], out=self.lo)
        self.hi = b['bv']

    def add_outer(self, col, row, scale=1.0):
        b = self._bufs()
        np.multiply(col[:, None], row[None, :], out=b['value'])
        np.multiply(b['value'], scale, out=b['value'])
        self.add(b['value'])
