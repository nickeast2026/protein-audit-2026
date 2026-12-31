"""Re-run public RP3Net benchmark from the two original distribution files.
Usage: python reproduce_expression.py ROOT FASTA XLSX OUTPUT_DIR
ROOT is the repository root containing src, scripts and validation.
"""
import sys, pathlib, hashlib, collections, json, random, statistics, math
from openpyxl import load_workbook
root, fasta, xlsx, out = map(pathlib.Path, sys.argv[1:]); out.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(root/'src'),str(root/'scripts')]
import rp3net_gap_0_27 as old
from protein_audit.developability import predict_developability
seqs=old._read_fasta(fasta)
wb=load_workbook(xlsx,read_only=True,data_only=True); rows0=list(wb.active.values); data=[dict(zip(rows0[0],r)) for r in rows0[1:]]
ids=[str(r['id']) for r in data]; assert len(ids)==len(set(ids))==len(seqs)==97 and set(ids)==set(seqs)
assert all(set(s)<=set('ACDEFGHIKLMNPQRSTVWY') for s in seqs.values())
if not old.LEAKAGE.is_file():
    raise SystemExit(
        "The historical 93-construct analysis requires the separately authorized "
        f"local mapping at {old.LEAKAGE}. See DATA_SOURCES.md."
    )
leak = json.loads(old.LEAKAGE.read_text(encoding="utf-8"))
excluded = set(leak["related_constructs"])
if len(excluded) != 4 or not excluded <= set(ids):
    raise SystemExit("The local mapping does not match the historical RP3Net cohort.")
rows=[]
for r in data:
 ident=r['id']; heads=predict_developability(seqs[ident])['heads']; ps=[heads[h]['training_percentile_0_to_1'] for h in old.PRODUCTION]; assert all(math.isfinite(v) for v in ps)
 rows.append(dict(id=ident,clean=ident not in excluded,a=str(r['experiment_1']),b=str(r['experiment_2']),package=statistics.fmean(ps),rp3net=float(r['rp3_score'])))
def prec(scores, labels, fraction):
 k=max(1,round(len(labels)*fraction)); cutoff=sorted(scores,reverse=True)[k-1]; above=[i for i,s in enumerate(scores) if s>cutoff]; tie=[i for i,s in enumerate(scores) if s==cutoff]; return (sum(labels[i] for i in above)+(k-len(above))*statistics.fmean(labels[i] for i in tie))/k

def compare(subset, lab, seed):
 labels=[int(lab(r)) for r in subset]; p=[r['package'] for r in subset]; q=[r['rp3net'] for r in subset]; blend=[(a+b)/2 for a,b in zip(old._normalised_ranks(p),old._normalised_ranks(q))]; arms={'package':p,'rp3net':q,'blend':blend}; rng=random.Random(seed)
 diff=[]
 for _ in range(4000):
  i=[rng.randrange(len(labels)) for _ in labels]; y=[labels[j] for j in i]; diff.append(prec([p[j] for j in i],y,.25)-prec([q[j] for j in i],y,.25))
 diff.sort()
 return {'n':len(labels),'positives':sum(labels),'auc':{k:old._auc(v,labels) for k,v in arms.items()},'precision':{str(f):{k:prec(v,labels,f) for k,v in arms.items()} for f in (.25,.5)},'package_minus_rp3net_quartile_bootstrap_95':[diff[100],diff[3899]]}
label_rules={'both_exact_passed':lambda r:r['a']=='Passed' and r['b']=='Passed','first_exact_passed':lambda r:r['a']=='Passed','either_exact_passed':lambda r:r['a']=='Passed' or r['b']=='Passed'}
result={'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [fasta,xlsx]},'construct_ids_match':True,'unique_sequences':len(set(seqs.values())),'archived_exclusion_count':len(excluded),'label_counts':{'experiment_1':dict(collections.Counter(r['a'] for r in rows)),'experiment_2':dict(collections.Counter(r['b'] for r in rows))},'scopes':{name:{rule:compare(sub,lab,20261202) for rule,lab in label_rules.items()} for name,sub in [('all_97',rows),('archived_exclusion_93',[r for r in rows if r['clean']])]},'caveat':'Exploratory row bootstrap, not independent cluster bootstrap; selected constructs and shared families may be correlated. The historical MMseqs clustering is reused, not rerun. Sensitivity rules are not outcome-selected replacements.'}
(out/'expression_sensitivity.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
