#!/usr/bin/env python3
"""Normalize the external ddMBC StabilityOracle/S669.csv to the local convention.
Use a manually verified, pinned source commit and retain the original file SHA.
Does not establish model-training independence or licensing by itself.
"""
import argparse,csv,json,math,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
base=json.loads((a.root/'validation/s669-replication-0.28/s669-scores.json').read_text())['scores']; rows=[]; seen=set()
with a.source.open(newline='') as f:
 for row in csv.DictReader(f):
  chain=(row['pdb_id']+row['chain_id']).upper();mut=row['mutation'].upper();key=chain+'|'+mut
  if key in seen:raise ValueError('Duplicate key '+key)
  seen.add(key)
  if key not in base:raise ValueError('Unmatched exact key '+key)
  # Source labels are destabilizing-positive; compare every label to S669.
  measured=-float(row['ddg']);score=-float(row['ddg_pred'])
  if not math.isfinite(score) or abs(measured-base[key]['measured_ddg'])>0.005:raise ValueError('Score/measurement mismatch '+key)
  rows.append(dict(chain=chain,mutation=mut,measured_ddg=measured,score=score))
with a.output.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['chain','mutation','measured_ddg','score']);w.writeheader();w.writerows(rows)
print('Source SHA256:',hashlib.sha256(a.source.read_bytes()).hexdigest());print('Matched',len(rows),'/',len(base),'missing',len(set(base)-seen));print('Train-set overlap and rights NOT established by this script.')
