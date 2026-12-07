"""Stage 3 beat harmony on canonical voice grids."""

from .encode import STOI
from .labels import QUAL_NAMES, QUALS


def chord_pcs(code, tonic):
    quality, root = divmod(int(code) - 2, 12)
    if 0 <= quality < len(QUAL_NAMES):
        return {(tonic + root + iv) % 12 for iv in QUALS[QUAL_NAMES[quality]]}
    return None


def resolves_down(grid, sounding, s, end, v, pcs):
    """A tie must actually resolve by step into the chord within this beat."""
    if grid[s, v] != STOI["HOLD"] or sounding[s, v] < 0:
        return False
    for t in range(s + 1, end):
        if grid[t, v] != STOI["HOLD"]:
            pitch = int(sounding[t, v])
            return pitch >= 0 and sounding[s, v] - pitch in (1, 2) and pitch % 12 in pcs
    return False


def beat_harmony_cost(grid, sounding, s, end, pcs, key, fixed=None, pedal=False):
    """Cost of an observed beat, including forced pitches in vertical intervals."""
    row = sounding[s]
    live = [int(m) for m in row if m >= 0]
    tonic, minor = key
    classes = {m % 12 for m in live}
    harsh = any(abs(m - n) % 12 in (1, 11) for i, m in enumerate(live) for n in live[:i])
    clash = minor and {(tonic + 3) % 12, (tonic + 11) % 12} <= classes
    cost = 12 * (int(harsh) + int(clash))
    if not pcs:
        return cost
    free_misses = 0
    bass = len(row) - 1
    for v, m in enumerate(row):
        if m < 0 or m % 12 in pcs or (v == bass and pedal):
            continue
        if resolves_down(grid, sounding, s, end, v, pcs):
            continue
        if v == bass:
            cost += 25
        if fixed is None or not fixed[s, v]:
            free_misses += 1
    return cost + (12 if free_misses >= 2 else 0)
