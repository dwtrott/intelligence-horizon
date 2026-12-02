"""Outcome-free diagnostic of candidate derivative windows, not exact fitted windows."""
import argparse
import collections
import hashlib
import json
import pathlib
import numpy as np

U = 1572864000
H = 3 * U
METRICS = {"arc", "piqa", "openbookqa", "winogrande"}

def weights(times):
    x = (np.array(times, dtype=float) - times[-1]) / H
    X = np.column_stack((np.ones(len(x)), x, x*x))
    W = np.linalg.pinv(X)
    a, b = W[1], 2*W[2]
    assert np.allclose(a @ X, [0, 1, 0], atol=1e-9)
    assert np.allclose(b @ X, [0, 0, 2], atol=1e-9)
    return np.linalg.norm(a), np.linalg.norm(b), (a @ b)/(np.linalg.norm(a)*np.linalg.norm(b))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('input', type=pathlib.Path)
    p.add_argument('output', type=pathlib.Path)
    args = p.parse_args()
    raw = args.input.read_bytes()
    data = json.loads(raw)
    assert data['outcome_values_exported'] is False
    reg = weights([i*U for i in range(5)])
    assert np.allclose(reg, [np.sqrt(783/70), np.sqrt(162/7), 4*np.sqrt(435)/87])
    result = {'input_sha256': hashlib.sha256(raw).hexdigest(), 'horizon_tokens': H,
              'units': ['horizon velocity SD / checkpoint SD', 'horizon-squared acceleration SD / checkpoint SD', 'noise correlation'],
              'regular_grid': list(reg), 'datasets': {}}
    for name in ('attention_evals.csv', 'lr_evals.csv'):
        arr = []
        spacings = collections.Counter()
        for g in data['files'][name]['coordinate_groups']:
            if g['metric'] not in METRICS:
                continue
            ts = g['tokens']
            assert ts == sorted(set(ts))
            for i in range(4, len(ts)):
                t = ts[i-4:i+1]
                arr.append(weights(t))
                spacings[tuple(int(x) for x in np.diff(t))] += 1
        result['datasets'][name] = {'candidate_windows': len(arr), 'regular_windows': spacings[(U,)*4],
            'quantiles': {str(q): list(np.quantile(arr, q, axis=0)) for q in [0,.25,.5,.75,1]},
            'spacing_patterns': [{'gaps_tokens': list(k), 'count': v, 'geometry': list(weights(np.cumsum([0,*k]).tolist()))} for k,v in sorted(spacings.items())]}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')

if __name__ == '__main__':
    main()
