"""Streaming mask histograms and superset transform for paper event studies."""
import numpy as np

N = 12
SIZE = 1 << N


def superset_sum(values):
    """Output[s] = sum(values[m] for m containing every bit of s)."""
    out = np.array(values, copy=True)
    if out.shape[-1] != SIZE:
        raise ValueError('last axis must contain 4096 masks')
    for bit in range(N):
        width = 1 << bit
        blocks = out.reshape(*out.shape[:-1], -1, 2, width)
        blocks[..., 0, :] += blocks[..., 1, :]
    return out


class MaskAudit:
    """One side, horizon, cost/size scenario and chronological partition.

    Inputs: causal supporting-signal masks, executable gross returns and total
    costs in basis points. NaN means missing; zero is not missing. No positions
    or compounding are modeled. Feed chunks, never the entire dataset at once.
    """
    def __init__(self):
        self.count = np.zeros(SIZE, dtype=np.int64)
        self.labeled = self.count.copy()
        self.wins = self.count.copy()
        self.net = np.zeros(SIZE, dtype=np.float64)
        self.cost = self.net.copy()

    def add(self, mask, gross_bps, cost_bps):
        m = np.asarray(mask)
        g = np.asarray(gross_bps, dtype=np.float64)
        c = np.broadcast_to(np.asarray(cost_bps, dtype=np.float64), g.shape)
        if m.ndim != 1 or g.shape != m.shape or m.dtype.kind not in 'iu':
            raise ValueError('expected aligned 1D integer masks and returns')
        if np.any(m >= SIZE) or np.any(m < 0):
            raise ValueError('mask outside 12 bits')
        if np.any(np.isinf(g)) or np.any(np.isinf(c)):
            raise ValueError('use NaN for missing values')
        m = m.astype(np.int64, copy=False)
        self.count += np.bincount(m, minlength=SIZE)
        ok = np.isfinite(g) & np.isfinite(c)
        m, g, c = m[ok], g[ok], c[ok]
        net = g - c
        self.labeled += np.bincount(m, minlength=SIZE)
        self.wins += np.bincount(m[net > 0], minlength=SIZE)
        self.net += np.bincount(m, weights=net, minlength=SIZE)
        self.cost += np.bincount(m, weights=c, minlength=SIZE)

    def report(self, inclusive=True):
        fn = superset_sum if inclusive else np.copy
        count, labeled, wins, net, cost = map(fn, (self.count, self.labeled, self.wins, self.net, self.cost))
        def mean(a):
            return np.divide(a, labeled, out=np.full(SIZE, np.nan), where=labeled > 0)
        return dict(count=count, labeled=labeled, wins=wins, net_sum_bps=net,
                    mean_net_bps=mean(net), mean_cost_bps=mean(cost), win_rate=mean(wins))
