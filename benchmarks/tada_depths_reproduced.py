"""Frozen sequence-only head evaluation; outputs aggregate metrics only.
Training-only modal reference; no parameter fitting or candidate recommendations.
Exploratory single-scaffold transfer, not the full structure/profile ensemble.
"""
import argparse,csv,collections,json,hashlib,sys,math,time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score

started=time.perf_counter()
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('data',type=Path);a=p.parse_args()
sys.path.insert(0,str(a.root/'src'))
from protein_audit.mutation_fitness import _load_model,_head_prediction,mutation_fitness_dense_features,_BLOSUM62,AMINO_ACIDS

def load(s):
 return list(csv.DictReader(next(a.data.glob(f'all.AA.{s}-*.csv')).open()))
train=load('train');val=load('val');test=load('test');seqsets=[{r['Sequence'] for r in z} for z in (train,val,test)];assert all(len(s)==len(z) for s,z in zip(seqsets,(train,val,test)));assert not any(seqsets[i]&seqsets[j] for i,j in [(0,1),(0,2),(1,2)])
ref=''.join(min(AMINO_ACIDS,key=lambda aa:(-c[aa],aa)) for c in map(collections.Counter,zip(*(r['Sequence'] for r in train))))
m=_load_model();head=m['heads']['global'];seq=[r['Sequence'] for r in test];length=len(ref);assert all(len(s)==length and set(s)<=set(AMINO_ACIDS) for s in seq)
counts=np.array([sum(x!=y for x,y in zip(ref,s)) for s in seq]);valid=(counts>0)&(counts<=m['applicability']['observed_maximum_mutations']);valididx=np.flatnonzero(valid);print('valid',valid.sum(),flush=True)
X=np.asarray([mutation_fitness_dense_features(ref,seq[i]) for i in valididx],dtype=np.float32);assert X.shape==(len(valididx),m['feature_count']);print('features done',X.shape,flush=True)
raw=np.full(len(X),float(head['baseline']));ix=np.arange(len(X));
for t in head['trees']:
 nodes=np.zeros(len(X),dtype=int);leaf=np.array(t['leaf'],bool);features=np.array(t['feature'],int);threshold=np.array(t['threshold']);left=np.array(t['left'],int);right=np.array(t['right'],int)
 while True:
  active=~leaf[nodes]
  if not active.any():break
  n=nodes[active];nodes[active]=np.where(X[ix[active],features[n]]<=threshold[n],left[n],right[n])
 raw+=np.array(t['value'])[nodes]
prob=1/(1+np.exp(-np.clip(raw,-40,40)));quantiles=np.asarray(head['training_prediction_quantiles']);rank=np.round(np.searchsorted(quantiles,prob,side='right')/len(quantiles),6)
low=np.asarray(head['feature_central_98pct_low']);high=np.asarray(head['feature_central_98pct_high']);gate=((X>=low)&(X<=high)).mean(axis=1)>=.95;gate &= bool(head['release_gate_passed'])
for i in np.linspace(0,len(X)-1,40,dtype=int):
 native=_head_prediction(X[i].tolist(),head);assert abs(native['rank_score_0_to_1']-rank[i])<1e-6 and native['ranking_eligible']==gate[i]
print('rankable',gate.sum(),'of',len(test),'native checks 40',flush=True)
# Label access only after frozen scores are computed. Scope is exact common eligible rows.
y_all=np.array([float(r['Value']) for r in test]);idx=valididx[gate];y=y_all[idx];scores=rank[gate];bl=np.array([sum(_BLOSUM62[x,z]-_BLOSUM62[x,x] for x,z in zip(ref,seq[i]) if x!=z) for i in idx]);
# Empirical top-5% threshold on common scope, handle ties exactly; fixed budgets from benchmark.
threshold=np.sort(y)[-math.ceil(.05*len(y))];hits=y>=threshold;prev=float(hits.mean());
def expected_top(score,labels,k):
 cut=np.sort(score)[-k];gt=score>cut;eq=score==cut;return float((labels[gt].sum()+(k-gt.sum())*labels[eq].mean())/k)
res={}
# Unlabelled training-library frequency, not a natural evolutionary profile. No fitted weights.
counts_by_pos=[collections.Counter(x) for x in zip(*(r['Sequence'] for r in train))]
logodds=[{aa:math.log((c[aa]+0.5)/(c[ref[j]]+0.5)) for aa in AMINO_ACIDS} for j,c in enumerate(counts_by_pos)]
profile=np.array([sum(logodds[j][a] for j,a in enumerate(seq[i]) if a!=ref[j]) for i in idx])
blend=(rankdata(scores)+rankdata(profile))/(2*len(idx))
for name,s in [('frozen_global_head',scores),('blosum62_delta',bl),('training_library_frequency',profile),('frozen_head_plus_library_frequency',blend)]:
 res[name]={'spearman':float(spearmanr(s,y).statistic),'auc_top_5pct':float(roc_auc_score(hits,s)),'expected_hit_rate':{str(k):expected_top(s,hits,k) for k in (24,48,96,384)}}
record={'scope':'single-scaffold exploratory fixed-split transfer; no full ensemble or independent homology clearance; no candidates exported','split_sizes':[len(train),len(val),len(test)],'exact_overlap':0,'common_rankable_test_n':len(idx),'rankable_fraction':len(idx)/len(test),'eligible_mutation_count_n':int(valid.sum()),'native_head_checks':40,'reference':'training-only per-position modal canonical residue, deterministic alphabetical ties; not asserted WT','reference_sha256':hashlib.sha256(ref.encode()).hexdigest(),'model_id':m['model_id'],'model_sha256':hashlib.sha256((a.root/'src/protein_audit/model_data/mutation_fitness_v2.json.gz').read_bytes()).hexdigest(),'top_5pct_cutoff':float(threshold),'random_prevalence':prev,'methods':res,'uncertainty':'one scaffold, correlated sequences; descriptive results only; no row-wise CI'}
record['resource_measurement']={'wall_seconds':time.perf_counter()-started,'peak_ram_bytes':None,'scope':'whole analysis including CSV load and feature generation; not separately timed model inference'}
record['library_frequency_note']='Counts from unlabelled engineered training library, not natural MSA; exploratory rank blend, not shipped ensemble.'
(Path.cwd()/'tada_depths.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2),flush=True)
