"""Check the final-hand JSON scorer against saved scikit-learn predictions."""
from pathlib import Path
from .agents.flex.player import _rules, _leaf
import numpy as np
x=np.load(Path('round3/results/endbet_check.npz'),allow_pickle=False)
bias,trees=_rules()['final']
def score(row):
    s=bias
    for t in trees:s+=_leaf(t,row)
    return s
actual=np.asarray([score(row) for row in x['x'].tolist()])
assert np.max(abs(actual-x['y']))<1e-10
print('PASS',len(actual),'sklearn predictions, max absolute error',np.abs(actual-x['y']).max())
