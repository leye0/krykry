"""Paper-only descriptive consensus event study; not a portfolio simulator."""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

SIGNALS = tuple(f"M{i:02d}" for i in range(1, 13))
FAMILIES = ("propagation", "propagation", "microstructure", "shock",
            "microstructure", "context", "propagation", "shock",
            "regime", "regime", "propagation", "regime")


@dataclass(frozen=True)
class Observation:
    # Votes are causal and direction-specific: -1, 0, +1, or None (unavailable).
    votes: tuple[int | None, ...]
    # Forward net executable return in basis points, independently for each side.
    long_net_bps: float | None
    short_net_bps: float | None


def consensus(votes):
    if len(votes) != len(SIGNALS) or any(v not in (-1, 0, 1, None) for v in votes):
        raise ValueError("expected 12 signed votes or None")
    up = sum(v == 1 for v in votes)
    down = sum(v == -1 for v in votes)
    direction = (up > down) - (down > up)
    supporting = [i for i, v in enumerate(votes) if direction and v == direction]
    return {
        "direction": direction, "up": up, "down": down,
        "available": sum(v is not None for v in votes),
        "support": len(supporting),
        "opposition": min(up, down),
        "mask": sum(1 << i for i in supporting),
        "families": len({FAMILIES[i] for i in supporting}),
    }


def _add(store, key, result):
    cell = store[key]
    cell["count"] += 1
    if result is not None:
        cell["labeled"] += 1
        cell["sum_net_bps"] += result
        cell["wins"] += result > 0


def _finish(store):
    return {k: dict(v, mean_net_bps=(v["sum_net_bps"] / v["labeled"]
                    if v["labeled"] else None),
                    win_rate=(v["wins"] / v["labeled"] if v["labeled"] else None))
            for k, v in store.items()}


def audit(observations):
    """Summarize exact and cumulative quorum outcomes; no fitting or trade sizing.

    Call separately for each predeclared horizon/venue/chronological partition.
    Counts include missing outcomes; averages exclude them explicitly.
    Overlapping observations are descriptive, not independent realized trades.
    """
    def cells():
        return defaultdict(lambda: dict(count=0, labeled=0, sum_net_bps=0., wins=0))
    exact, quorum, masks, diversity, individuals = (cells() for _ in range(5))
    coverage = defaultdict(int)
    abstentions = 0
    for k in range(1, 13):
        exact[k]
        quorum[k]
    for obs in observations:
        c = consensus(obs.votes)
        for outcome in (obs.long_net_bps, obs.short_net_bps):
            if outcome is not None and not isfinite(outcome):
                raise ValueError("non-finite outcome; use None for missing")
        coverage[c["available"]] += 1
        for signal, vote in zip(SIGNALS, obs.votes):
            if vote in (-1, 1):
                _add(individuals, (signal, vote),
                     obs.long_net_bps if vote == 1 else obs.short_net_bps)
        if not c["direction"]:
            abstentions += 1
            continue
        outcome = obs.long_net_bps if c["direction"] == 1 else obs.short_net_bps
        _add(exact, c["support"], outcome)
        for threshold in range(1, c["support"] + 1):
            _add(quorum, threshold, outcome)
        _add(masks, (c["direction"], c["mask"]), outcome)
        _add(diversity, (c["support"], c["families"], c["opposition"]), outcome)
    return dict(exact=_finish(exact), quorum=_finish(quorum),
                masks=_finish(masks), diversity=_finish(diversity),
                individuals=_finish(individuals), coverage=dict(coverage),
                abstentions=abstentions)
