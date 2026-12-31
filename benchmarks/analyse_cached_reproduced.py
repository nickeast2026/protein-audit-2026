"""Public-data component attribution: cached ProteinGym, exact-key S669, and archived FireProtDB paired contrasts.
No retuning; external score blends are diagnostic proxies, not released Protein Audit configurations.
Usage: python analyse_cached.py ROOT DDMBC_ZIP ORACLE_CSV OUT_DIR
"""
import csv,sys,json,zipfile,math,hashlib,io,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata,spearmanr
from sklearn.metrics import roc_auc_score
root,zipname,oracle,out=map(Path,sys.argv[1:]); out.mkdir(exist_ok=True,parents=True)
start=time.perf_counter(); files={}
def load(rel):
 p=root/rel; files[rel]=hashlib.sha256(p.read_bytes()).hexdigest(); return json.loads(p.read_text())
iterations=load('validation/head-iteration-0.24/iterations.json'); factor=load('validation/supervised-vs-rule-0.26/supervised-vs-rule.json'); costs=load('validation/size-vs-score-0.26/size-vs-score.json'); esm=load('validation/esm2-worth-it-0.26/esm2-worth-it.json')
fire=load('validation/campaign-retrospective-0.27/campaign-retrospective.json'); scope=fire['endpoints']['delta_delta_g']['held_min10']
# Paired reanalysis of the existing 2x2 model/rule × ESM grid, per-assay means.
pa=factor['per_assay_spearman']; names=list(pa); assays=sorted(pa[names[0]]); assert len(assays)==38 and all(set(pa[n])==set(assays) for n in names)
a=np.array([pa['rule stdlib'][k] for k in assays]); b=np.array([pa['rule + ESM-2'][k] for k in assays]); c=np.array([pa['supervised stdlib (released)'][k] for k in assays]); d=np.array([pa['supervised + ESM-2'][k] for k in assays]);
def boot(x):
 x=np.asarray(x,dtype=float); draws=np.random.default_rng(20261201).integers(0,len(x),size=(4000,len(x))); q=np.quantile(x[draws].mean(axis=1),[.025,.975]);return {'n':len(x),'mean':float(x.mean()),'ci95':q.tolist(),'median':float(np.median(x)),'positive':int((x>0).sum())}
contrasts={k:boot(v) for k,v in {'training_without_esm':c-a,'training_with_esm':d-b,'esm_without_training':b-a,'esm_with_training':d-c,'interaction':(d-c)-(b-a)}.items()}
# Exact joins. All scores higher=better; published S669 convention positive=stabilizing.
base=load('validation/s669-replication-0.28/s669-scores.json')['scores']; modern=load('validation/modern-comparators-0.30/modern-comparator-scores.json')['scores']; assert set(base)==set(modern)
for k,v in base.items():
 assert abs(v['measured_ddg']-modern[k]['measured_ddg'])<1e-8; v['PROSTATA']=modern[k]['prostata']
files['ddMBC-master.zip']=hashlib.sha256(zipname.read_bytes()).hexdigest(); files['oracle_normalized.csv']=hashlib.sha256(oracle.read_bytes()).hexdigest();
for row in csv.DictReader(oracle.open()):
 k=row['chain'].upper()+'|'+row['mutation'].upper();v=base[k]; assert abs(v['measured_ddg']-float(row['measured_ddg']))<=.005;v['Stability Oracle']=float(row['score'])
coverage={}; z=zipfile.ZipFile(zipname)
def attach(path, keyf, labelf, cols):
 counts=defaultdict(int); seen=set();
 for row in csv.DictReader(io.TextIOWrapper(z.open('ddMBC-master/'+path),encoding='utf-8-sig')):
  k=keyf(row); assert k not in seen, (path,k); seen.add(k)
  if k not in base: counts['unmatched']+=1;continue
  v=base[k]
  if abs(float(labelf(row))-v['measured_ddg'])>.005:counts['label_mismatch']+=1;continue
  counts['matched']+=1
  for name,col in cols.items():
   try: s=float(row[col]); assert math.isfinite(s)
   except (ValueError,AssertionError):continue
   v[name]=s;counts[name]+=1
 coverage[path]=dict(counts)
attach('FoldX/Data_s669_with_predictions.csv',lambda r:r['Protein'].upper()+'|'+r['PDB_Mut'].upper(),lambda r:r['DDG_checked_dir'],{'Published DDGun':'DDGun_dir','Published DDGun3D':'DDGun3D_dir','FoldX':'FoldX_dir'})
for name,path in [('ESM-IF experimental','ESM-IF/esmif_s669_fixed.csv'),('ESM-IF AlphaFold','ESM-IF/esmif_s669_af.csv')]:
 attach(path,lambda r:r['pdb_code'].upper()+r['chain'].upper()+'|'+r['from_aa'].upper()+str(int(float(r['position'])))+r['to_aa'].upper(),lambda r:r['ddg'],{name:'delta'})
groups=defaultdict(list)
for v in base.values():
 if v['leakage']=='clean':groups[v['chain']].append(v)
groups={k:v for k,v in sorted(groups.items()) if len(v)>=10 and 0<sum(x['measured_ddg']>.5 for x in v)<len(v)}; assert len(groups)==7 and sum(map(len,groups.values()))==254
arms=['mutation_fitness','mutation_stability','ddgun_seq','PROSTATA','Stability Oracle','Published DDGun','Published DDGun3D','FoldX','ESM-IF experimental','ESM-IF AlphaFold']
def expected(s,y,k):
 cut=np.sort(s)[-k];gt=s>cut;eq=s==cut;return float((y[gt].sum()+(k-gt.sum())*y[eq].mean())/k)
def metrics(s,y,cont):
 x={'auc':float(roc_auc_score(y,s)), 'spearman':float(spearmanr(s,cont).statistic)}
 for f in (.1,.25,.5):
  k=max(1,round(len(y)*f));x[f'enrich_{f}']=expected(s,y,k)-float(y.mean())
 for k in (24,48,96,384):
  if k<=len(y):x[f'hit_{k}']=expected(s,y,k)
 return x
# Complete campaigns primary; paired differences only on shared complete campaigns.
res={a:{} for a in arms};
for chain,vs in groups.items():
 cont=np.array([v['measured_ddg'] for v in vs]); y=cont>.5
 for a in arms:
  if all(v.get(a) is not None for v in vs):res[a][chain]=metrics(np.array([v[a] for v in vs]),y,cont)
# Explicitly labelled score-level proxy ladder on common rows, no parameters fit; use same-source DDGun3D as structure replacement.
proxy_arms=['mutation_fitness','Published DDGun','Published DDGun3D','ESM-IF experimental']
proxy={n:{} for n in ['Sequence head','Sequence + DDGun','Sequence + DDGun3D','Sequence + ESM-IF','Sequence + DDGun3D + ESM-IF','DDGun3D alone','ESM-IF alone']}; proxy_n={}
for chain,vs0 in groups.items():
 vs=[v for v in vs0 if all(v.get(a) is not None for a in proxy_arms)];cont=np.array([v['measured_ddg'] for v in vs]);y=cont>.5
 if len(vs)<10 or not 0<y.sum()<len(y):continue
 proxy_n[chain]=len(vs);s,p,t,l=[rankdata([v[a] for v in vs])/len(vs) for a in proxy_arms]
 for n,score in zip(proxy,[s,(s+p)/2,(s+t)/2,(s+l)/2,(s+t+l)/3,t,l]):proxy[n][chain]=metrics(score,y,cont)
def summarize(res):
 return {a:{m:boot([x[m] for x in g.values() if m in x]) for m in sorted({m for x in g.values() for m in x})} for a,g in res.items() if g}
def pair(res,b,a):
 common=sorted(set(res[b])&set(res[a]));return {m:boot([res[b][c][m]-res[a][c][m] for c in common if m in res[b][c] and m in res[a][c]]) for m in ('auc','spearman','enrich_0.1','enrich_0.25','enrich_0.5') if common}
result={'status':'exploratory; archived ProteinGym and FireProtDB summaries; new S669 score-level comparisons; no model retuning or raw structure inference','hashes':files,'protein_gym':{'iterations':{k:iterations[k] for k in ('v0','v5','v8','v9','v10','v11','v16')},'factorial_contrasts':contrasts,'artifact_sizes':costs,'fit96':factor['mean_fit_class_uplift_at_96'],'esm_depths':esm},'fireprotdb_structure':scope['structure_versus_sequence'],'s669':{'coverage':coverage,'campaign_sizes':{k:len(v) for k,v in groups.items()},'absolute':summarize(res),'paired':{'DDGun3D_minus_DDGun':pair(res,'Published DDGun3D','Published DDGun'),'ESM_IF_AF_minus_experimental':pair(res,'ESM-IF AlphaFold','ESM-IF experimental')},'per_campaign':res,'proxy_scope':proxy_n,'proxy':summarize(proxy),'proxy_per_campaign':proxy,'proxy_paired':{n:pair(proxy,n,'Sequence head') for n in proxy if n!='Sequence head'},'proxy_incremental':{'structure_replacing_profile':pair(proxy,'Sequence + DDGun3D','Sequence + DDGun'),'inverse_folding_added':pair(proxy,'Sequence + DDGun3D + ESM-IF','Sequence + DDGun3D'),'full_proxy_minus_DDGun3D':pair(proxy,'Sequence + DDGun3D + ESM-IF','DDGun3D alone'),'full_proxy_minus_ESM_IF':pair(proxy,'Sequence + DDGun3D + ESM-IF','ESM-IF alone')}},'runtime':{'wall_seconds':time.perf_counter()-start,'peak_ram_bytes':None,'note':'postprocessing only, not original model inference'}}
(out/'component_results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'contrasts':contrasts,'coverage':coverage,'scope':result['s669']['campaign_sizes'],'arms':{a:{k:round(v['mean'],4) for k,v in m.items() if k in ('auc','enrich_0.25','spearman')} for a,m in result['s669']['absolute'].items()},'paired':result['s669']['paired'],'proxy':{a:{k:round(v['mean'],4) for k,v in m.items() if k in ('auc','enrich_0.25','spearman')} for a,m in result['s669']['proxy'].items()}},indent=2))
