"""Run after installing Protein Audit in the active Python environment."""
import json, pathlib, subprocess, sys, tempfile, hashlib
base = pathlib.Path(__file__).resolve().parent
out = pathlib.Path(tempfile.mkdtemp(prefix='protein_audit_test_',dir=base))
for name in ('first','repeat'):
    subprocess.run([sys.executable,'-m','protein_audit','analyze',str(base/'candidates.fasta'),'--reference',str(base/'reference.fasta'),'--output',str(out/name),'--panel-size','12'],check=True)
files=['report.html','selection.json','results.json','summary.csv','findings.csv','annotations.csv','metrics.csv']
checks={f:(out/'first'/f).read_bytes()==(out/'repeat'/f).read_bytes() for f in files}
selection=json.loads((out/'first'/'selection.json').read_text()); expected=json.loads((base/'expected_selection.json').read_text())
result={'same_outputs':checks,'selected_count':len(selection['selected_ids']),'matches_expected_ids':selection['selected_ids']==expected['selected_ids'],'python':sys.version,'outputs':str(out)}
(out/'test_result.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); assert all(checks.values()) and result['matches_expected_ids'] and result['selected_count']==12
