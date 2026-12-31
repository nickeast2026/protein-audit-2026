"""Score precomputed native and ESM-2 features with the reconstructed v11 fit."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse
import csv
import json
import pickle
import sys
import numpy as np
from joblib import parallel_backend
parallel_backend('sequential').__enter__()

def predict(native,esm,assays,endpoints,model_dir,recipe):
    if native.ndim!=2 or native.shape[1]!=213 or esm.shape!=(len(native),6):
        raise ValueError('Expected native_features (n,213) and esm_features (n,6)')
    if len(assays)!=len(native) or len(endpoints)!=len(native):
        raise ValueError('Assay and endpoint arrays must match feature rows')
    if not np.isfinite(native).all() or not np.isfinite(esm).all():
        raise ValueError('Features must be finite')
    built=recipe._rank_within_assay(np.concatenate((recipe._rsalor_interactions(native),esm),axis=1),assays)
    manifest=json.loads((model_dir/'model-manifest.json').read_text())
    import sklearn
    if manifest['sklearn_version']!=sklearn.__version__:
        raise RuntimeError('Install the scikit-learn version recorded in model-manifest.json')
    with (model_dir/'global.pkl').open('rb') as stream:
        scores=pickle.load(stream).predict(built)
    for endpoint in recipe.ENDPOINTS:
        path=model_dir/(endpoint+'.pkl')
        idx=np.flatnonzero(endpoints==endpoint)
        if not path.exists() or not len(idx):
            continue
        with path.open('rb') as stream:
            local=pickle.load(stream).predict(built[idx])
        scores[idx]=.5*scores[idx]+.5*local
    return scores

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--models',type=Path,default=Path(__file__).resolve().parent/'models')
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
    import iterate_mutation_head_0_24 as recipe
    data=np.load(args.features,allow_pickle=False)
    scores=predict(data['native_features'],data['esm_features'],data['assay'],data['endpoint'],args.models,recipe)
    with args.output.open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['identifier','assay','endpoint','assisted_score'])
        writer.writerows(zip(data['identifier'],data['assay'],data['endpoint'],scores,strict=True))

if __name__=='__main__':
    main()
