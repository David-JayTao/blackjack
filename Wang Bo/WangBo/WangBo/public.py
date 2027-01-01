"""Final-hand first-decision inputs built only from public callbacks."""
import numpy as np

from .base import face, starting


ACTION = {'Stand': 9, 'Hit': 10, 'Double': 11, 'Surrender': 12}
_FINISH = {'Stand': 1, 'Burst': 2, 'Surrender': 3}


def opening(n, pos, cash, obs):
    """Snapshot actual opening stakes and card faces, before any doubles.

    A present player with stake zero still occupies its own block.
    An absent player has a completely empty block. A dealer natural skips
    first_act entirely in the official engine, so this draft never gets used.
    """
    frame = np.zeros((1, 100), np.float32)
    if pos not in obs or cash <= 0:
        return frame
    stake = int(obs[f'bet_{pos}'])
    points, soft = starting(obs[pos])
    if stake <= 0 or points == 21:
        return frame
    frame[0, :10] = (1, 0, points, soft, stake, 2*stake <= cash,
                     face(obs['dealer']), pos, n, 1)
    # 10:20 are intentionally zero. No shoe data is consumed.
    rows = frame[0, 20:].reshape(8, 10)
    for q in range(n):
        if q in obs:
            a, b = obs[q]
            total, soft = starting((a, b))
            rows[q, :7] = (1, face(a), face(b), total, soft, total == 21,
                            int(obs[f'bet_{q}']))
    return frame


def complete(draft, history, original):
    """Fill in only earlier absolute seats and the original first action."""
    frame = draft.copy()
    if frame[0, 0]:
        frame[0, 1] = ACTION[original]
        rows = frame[0, 20:].reshape(8, 10)
        for q in range(int(frame[0, 7])):
            if rows[q, 0] and history.get(q):
                moves = history[q]
                result, points = moves[-1]
                rows[q, 7:] = (_FINISH[result], int(points), moves[0][0] == 'Double')
    return frame
