"""Recompute component-bootstrap summaries and contrasts from the supplied per-assay results."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

def bootstrap(values, groups, seed=20261202, draws=4000):
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    sums = np.array([values[groups == g].sum() for g in unique])
    counts = np.array([(groups == g).sum() for g in unique])
    picked = rng.integers(0, len(unique), (draws, len(unique)))
    estimates = sums[picked].sum(1) / counts[picked].sum(1)
    return float(values.mean()), *np.quantile(estimates, [.025, .975]).tolist()

def summarize(source, destination, clean=False):
    paths = list(source.glob('assays-*.csv'))
    data = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    prefix = 'family-filtered-' if clean else ''
    if clean:
        excluded = json.loads((Path(__file__).resolve().parent/'excluded-assays.json').read_text())
        data = data[~data.assay.isin(excluded)]
    data.to_csv(destination / f'{prefix}per-assay-metrics.csv', index=False)
    metrics = ['auc', 'spearman'] + [f'{metric}_{k}' for k in (24,48,96,384)
                for metric in ('precision','hits','uplift','enrichment')]
    summary, contrasts = [], []
    for name, block in data.groupby('configuration'):
        for endpoint in ['all'] + sorted(block.endpoint.unique().tolist()):
            sub = block if endpoint == 'all' else block[block.endpoint == endpoint]
            for metric in metrics:
                usable = sub.dropna(subset=[metric])
                if usable.empty:
                    continue
                mean, low, high = bootstrap(usable[metric].to_numpy(), usable.component.to_numpy())
                summary.append(dict(configuration=name,endpoint=endpoint,metric=metric,assays=len(usable),
                                    components=usable.component.nunique(),mean=mean,lower95=low,upper95=high))
    pairs = [('sequence_structure','sequence_only'),('sequence_evolution','sequence_only'),
             ('sequence_structure_evolution','sequence_structure'),('sequence_structure_evolution','sequence_evolution'),
             ('matched_complete_assisted','sequence_structure_evolution'),('reconstructed_v11','recovered_core'),
             ('esm_only','sequence_only')]
    for candidate, reference in pairs:
        a = data[data.configuration == candidate]
        b = data[data.configuration == reference]
        if a.empty or b.empty:
            continue
        paired = a.merge(b, on=['assay','endpoint','component'],suffixes=('_a','_b'),validate='one_to_one')
        for endpoint in ['all'] + sorted(paired.endpoint.unique().tolist()):
            sub = paired if endpoint == 'all' else paired[paired.endpoint == endpoint]
            for metric in metrics:
                usable = sub.dropna(subset=[metric+'_a',metric+'_b'])
                if usable.empty:
                    continue
                delta = (usable[metric+'_a'] - usable[metric+'_b']).to_numpy()
                mean, low, high = bootstrap(delta, usable.component.to_numpy())
                contrasts.append(dict(candidate=candidate,reference=reference,endpoint=endpoint,metric=metric,
                                      assays=len(usable),components=usable.component.nunique(),difference=mean,
                                      lower95=low,upper95=high,wins=int((delta>0).sum()),ties=int((delta==0).sum()),
                                      losses=int((delta<0).sum())))
    pd.DataFrame(summary).to_csv(destination / f'{prefix}summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(destination / f'{prefix}paired-contrasts.csv',index=False)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path(__file__).resolve().parent/'results')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    summarize(a.results, a.output, False)
    summarize(a.results, a.output, True)
