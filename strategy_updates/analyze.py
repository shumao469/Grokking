"""Recompute factorial contrasts from the bundled paired rollout metrics."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_rows(name):
    with gzip.open(HERE / 'data' / (name + '.json.gz'), 'rt', encoding='utf8') as f:
        return json.load(f)


def analyze(name, draws):
    rows = load_rows(name)
    arms = ['base', 'physics', 'lr', 'both']
    seeds = sorted({r['seed'] for r in rows})
    scenes = sorted({r['scene'] for r in rows})
    domains = sorted({r['domain'] for r in rows})
    delays = sorted({r['delay_ms'] for r in rows})
    index = {(r['domain'], r['delay_ms'], r['scene'], r['seed'], r['arm']): r for r in rows}
    assert len(index) == len(rows) == len(domains)*len(delays)*len(scenes)*len(seeds)*4
    rng = np.random.default_rng(211630)
    si = rng.integers(len(scenes), size=(draws, len(scenes)))
    zi = rng.integers(len(seeds), size=(draws, len(seeds)))
    out = []
    for domain in domains:
        for delay in delays:
            for metric in ('tracking_rmse', 'control_integral', 'failure'):
                vals = [np.array([[index[domain,delay,s,z,a][metric] for z in seeds] for s in scenes], dtype=float) for a in arms]
                a,b,c,d = vals
                for effect, delta in [('physics', ((b-a)+(d-c))/2), ('lr', ((c-a)+(d-b))/2)]:
                    # Shared scene and seed draws preserve pairing across arms.
                    boot = np.concatenate([delta[si[i:i+256,:,None], zi[i:i+256,None,:]].mean(axis=(1,2)) for i in range(0,draws,256)])
                    out.append(dict(task=name, domain=domain, delay_ms=delay, metric=metric, effect=effect,
                        difference=float(delta.mean()), base=float(a.mean()),
                        relative=float(delta.mean()/a.mean()) if a.mean() else None,
                        ci95=np.quantile(boot,[.025,.975]).tolist(), per_seed=delta.mean(axis=0).tolist()))
    return out


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--out', type=Path, default=Path('strategy_effects.json'))
    args=parser.parse_args()
    if args.draws < 1: parser.error('draws must be positive')
    results=[row for task in ('cartpole','reacher') for row in analyze(task,args.draws)]
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False),encoding='utf8')
    print(f'Wrote {len(results)} contrasts to {args.out}')
