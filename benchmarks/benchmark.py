"""Matched ablations and paired component bootstrap from recovered public-data caches."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import gc
import platform
import ctypes
from ctypes import wintypes
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from joblib import parallel_backend
parallel_backend('sequential').__enter__()

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent
sys.path[:0] = [str(SOURCE / 'src'), str(SOURCE / 'scripts')]
from train_evolution_ensemble_0_23 import _matrices

def memory_bytes():
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
            (key, ctypes.c_size_t) for key in ('peak', 'working', 'quota_peak', 'quota', 'nonpaged_peak', 'nonpaged', 'pagefile', 'peak_pagefile')]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    function=ctypes.windll.psapi.GetProcessMemoryInfo
    function.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    function.restype=wintypes.BOOL
    ok=function(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(counters),counters.cb)
    return int(counters.peak) if ok else None

def evaluate(frame, scores, name, components):
    result = []
    for assay, sub in frame.groupby('assay', sort=True):
        idx = sub.index.to_numpy()
        y = sub.label.to_numpy()
        target = sub.raw_dms_score.to_numpy()
        score = scores[idx]
        order = np.lexsort((sub.mutation.to_numpy(), -score))
        row = dict(configuration=name, assay=assay, endpoint=sub.endpoint.iloc[0],
                   component=components[assay], rows=len(idx), prevalence=float(y.mean()),
                   auc=float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else np.nan,
                   spearman=float(spearmanr(target, score).statistic))
        for k in (24, 48, 96, 384):
            precision = np.nan
            if len(y) >= k:
                boundary = np.partition(score,-k)[-k]
                above = score > boundary
                tied = score == boundary
                expected_hits = y[above].sum() + (k-int(above.sum()))*y[tied].mean()
                precision = float(expected_hits/k)
            row[f'precision_{k}'] = precision
            row[f'hit_rate_{k}'] = precision
            row[f'hits_{k}'] = precision * k
            row[f'uplift_{k}'] = precision - y.mean()
            row[f'enrichment_{k}'] = precision / y.mean() if y.mean() else np.nan
        result.append(row)
    return result

def bootstrap(values, groups, seed=20261202, draws=4000):
    groups = np.asarray(groups)
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    sums = np.array([values[groups == g].sum() for g in unique])
    counts = np.array([(groups == g).sum() for g in unique])
    picked = rng.integers(0, len(unique), (draws, len(unique)))
    estimates = sums[picked].sum(1) / counts[picked].sum(1)
    return float(values.mean()), *np.quantile(estimates, [.025, .975]).tolist()

def summarize(clean=False):
    paths = list((ROOT / 'results').glob('assays-*.csv'))
    data = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    prefix = 'family-filtered-' if clean else ''
    if clean:
        excluded = json.loads((ROOT/'excluded-assays.json').read_text())
        data = data[~data.assay.isin(excluded)]
    data.to_csv(ROOT / f'results/{prefix}per-assay-metrics.csv', index=False)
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
    pd.DataFrame(summary).to_csv(ROOT / f'results/{prefix}summary.csv',index=False)
    pd.DataFrame(contrasts).to_csv(ROOT / f'results/{prefix}paired-contrasts.csv',index=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--clean', action='store_true')
    args = parser.parse_args()
    (ROOT / 'results').mkdir(exist_ok=True)
    if args.summarize:
        summarize(args.clean)
        return
    cache_path=Path(os.environ.get('PROTEIN_AUDIT_FEATURE_CACHE',str(SOURCE/'validation/major-upgrade-0.23/evolution/feature-cache.npz')))
    cache = np.load(cache_path,allow_pickle=False)
    frame = pd.read_csv(SOURCE / 'validation/major-upgrade-0.23/evolution/test-predictions.csv.gz')
    assert len(frame) == len(cache['label_test'])
    for column, key in [('assay','assay_test'),('mutation','mutation_test'),('endpoint','endpoint_test'),('label','label_test')]:
        assert np.array_equal(frame[column].to_numpy(),cache[key]), f'Row mismatch {column}'
    assert np.allclose(frame.raw_dms_score,cache['target_test'],rtol=1e-5,atol=1e-6)
    manifest = json.loads((SOURCE / 'validation/major-upgrade-0.23/baseline/split-manifest.json').read_text())
    components = {x['assay']:x['component'] for x in manifest['assignments']}
    base = pd.read_csv(SOURCE / 'validation/major-upgrade-0.23/baseline/test-predictions.csv.gz')
    assert frame[['assay','mutation','label']].equals(base[['assay','mutation','label']])
    scores = {'recovered_core':frame.global_rank_score.to_numpy(),
              'recovered_sequence':base.sequence_global_score.to_numpy(),
              'recovered_structure':base.structure_global_score.to_numpy()}
    report = {'python':sys.version,'platform':platform.platform(),'threads':os.environ['OMP_NUM_THREADS'],
              'matching':'exact assay, mutation, endpoint, labels and numeric targets',
              'status':'newly refitted models on historical development partitions; test repeatedly examined historically',
              'tie_break':'expected uniform selection at tied score boundary','configurations':{}}
    for name, score in scores.items():
        pd.DataFrame(evaluate(frame,score,name,components)).to_csv(ROOT / f'results/assays-{name}.csv',index=False)
    def matrix(name, split):
        if name == 'esm_only':
            return np.load(ROOT / f'external-inputs/esm2_features_{split}.npy',allow_pickle=False)
        blocks = []
        combined = None
        if 'sequence' in name or 'structure' in name or name == 'matched_complete_assisted':
            combined = cache[f'combined_{split}']
            if name == 'matched_complete_assisted' or ('sequence' in name and 'structure' in name):
                blocks.append(combined)
            elif 'sequence' in name:
                blocks.append(combined[:,:154])
            else:
                blocks.append(combined[:,154:])
        if 'evolution' in name or name == 'matched_complete_assisted':
            blocks.append(cache[f'evolution_{split}'])
        if name == 'matched_complete_assisted':
            blocks.append(np.load(ROOT / f'external-inputs/esm2_features_{split}.npy',allow_pickle=False))
        return np.concatenate(blocks,axis=1)
    names = ['sequence_only','structure_only','evolution_only','sequence_structure','sequence_evolution',
             'structure_evolution','sequence_structure_evolution','esm_only','matched_complete_assisted']
    for name in names:
        prediction_path = ROOT / f'results/scores-{name}.npy'
        start = time.perf_counter()
        if prediction_path.exists():
            score = np.load(prediction_path)
            print(name,'using completed fit',flush=True)
        else:
            estimator = HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=30,
                          l2_regularization=5,learning_rate=.06,random_state=42,class_weight='balanced')
            train_matrix = matrix(name,'train')
            features = train_matrix.shape[1]
            estimator.fit(train_matrix,cache['label_train'])
            fit_seconds = time.perf_counter()-start
            del train_matrix
            gc.collect()
            test_matrix = matrix(name,'test')
            inference_start = time.perf_counter()
            score = estimator.predict_proba(test_matrix)[:,1]
            inference_seconds = time.perf_counter()-inference_start
            np.save(prediction_path,score)
            report['configurations'][name] = dict(fit_seconds=fit_seconds,inference_seconds=inference_seconds,
                  peak_process_ram_bytes=memory_bytes(),features=features,pooled_auc=float(roc_auc_score(frame.label,score)))
            del estimator, test_matrix
            gc.collect()
            (ROOT/'results/resources-and-fits.json').write_text(json.dumps(report,indent=2))
            print(name,report['configurations'][name],flush=True)
        pd.DataFrame(evaluate(frame,score,name,components)).to_csv(ROOT / f'results/assays-{name}.csv',index=False)
    v11 = SOURCE / 'validation/head-iteration-0.24/v11/scores_test.npy'
    if v11.exists() and v11.stat().st_size:
        pd.DataFrame(evaluate(frame,np.load(v11),'reconstructed_v11',components)).to_csv(ROOT / 'results/assays-reconstructed_v11.csv',index=False)
    summarize()

if __name__ == '__main__':
    main()
