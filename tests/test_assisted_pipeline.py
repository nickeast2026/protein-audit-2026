import hashlib
from importlib.util import find_spec
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
    from protein_audit.assisted import evaluate, predict, render_result, write_results
    from protein_audit.esm2 import FEATURE_NAMES, RESIDUES, score_variants
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'assisted' / 'models'
if not MODELS.is_dir():
    MODELS = ROOT.parent / 'assisted-candidate'
PARENT = 'ACDEFGHIKLMNPQRSTVWY'
NAMES = ['ALA','CYS','ASP','GLU','PHE','GLY','HIS','ILE','LYS','LEU','MET','ASN','PRO','GLN','ARG','SER','THR','VAL','TRP','TYR']
STRUCTURE = '\n'.join(f'ATOM  {i:5d}  CA  {name:>3s} A{i:4d}    {i*3.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00 90.00           C'
                      for i,name in enumerate(NAMES,1))+'\nEND\n'
ALIGNMENT = '>query\n'+PARENT+'\n>homologue\n'+PARENT+'\n'
CANDIDATES = '>one\nVCDEFGHIKLMNPQRSTVWY\n>two\nACDEYGHIKLMNPQRSTVWY\n'


def cache():
    scorer = lambda parent: {i+1:[-math.log(20)]*20 for i in range(len(parent))}
    values = score_variants(PARENT,['A1V','F5Y'],scorer)
    return {'model':'facebook/esm2_t33_650M_UR50D','parent_sha256':hashlib.sha256(PARENT.encode()).hexdigest(), 'feature_names':list(FEATURE_NAMES),
            'features':[{'mutation':label,'features':value} for label,value in zip(['A1V','F5Y'],values)]}


@unittest.skipUnless(
    np is not None and find_spec('sklearn') is not None and MODELS.is_dir(),
    'Assisted tests require the estimator bundle and optional dependencies',
)
class AssistedPipelineTests(unittest.TestCase):
    def run_cohort(self,candidates=CANDIDATES,esm=None):
        return evaluate(candidates,'>parent\n'+PARENT,STRUCTURE,ALIGNMENT,MODELS,esm_cache=cache() if esm is None else esm)

    def test_fasta_structure_alignment_cache_and_reports(self):
        result=self.run_cohort()
        self.assertEqual(result['scored_count'],2)
        self.assertFalse(result['external_network'])
        self.assertTrue(all(math.isfinite(row['score']) for row in result['rows']))
        with tempfile.TemporaryDirectory() as folder:
            write_results(result,Path(folder))
            self.assertEqual(json.loads((Path(folder)/'assisted-results.json').read_text()),result)
            self.assertIn('one', (Path(folder)/'assisted-report.html').read_text())

    def test_candidate_permutation_preserves_identifier_scores(self):
        first=self.run_cohort()
        second=self.run_cohort('>two\nACDEYGHIKLMNPQRSTVWY\n>one\nVCDEFGHIKLMNPQRSTVWY\n')
        self.assertEqual({r['identifier']:r['score'] for r in first['rows']},
                         {r['identifier']:r['score'] for r in second['rows']})

    def test_wrong_parent_cache_is_rejected(self):
        wrong=cache()
        wrong['parent_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'parent SHA-256'):
            self.run_cohort(esm=wrong)

    def test_different_esm_checkpoint_is_rejected(self):
        wrong=cache()
        wrong['model']='facebook/esm2_t6_8M_UR50D'
        with self.assertRaisesRegex(ValueError,'650M checkpoint'):
            self.run_cohort(esm=wrong)

    def test_missing_esm_row_and_indel_are_retained_with_reasons(self):
        partial=cache()
        partial['features']=partial['features'][:1]
        result=self.run_cohort(CANDIDATES+'>indel\nACDEFGHIKLMNPQRSTVWYAA\n',partial)
        self.assertEqual(result['candidate_count'],3)
        self.assertEqual(result['scored_count'],1)
        self.assertEqual([r['status'] for r in result['rows']],['scored','withheld','withheld'])
        self.assertTrue(all(r['reason'] for r in result['rows']))

    def test_local_weight_branch_is_wired_to_existing_adapter(self):
        with patch('protein_audit.assisted.esm2_variant_features',return_value=cache()) as adapter:
            result=evaluate(CANDIDATES,'>parent\n'+PARENT,STRUCTURE,ALIGNMENT,MODELS,esm_model_dir=Path('synthetic-weights'))
        self.assertEqual(result['scored_count'],2)
        adapter.assert_called_once_with(PARENT,['A1V','F5Y'],Path('synthetic-weights'))

    def test_model_hash_failure_prevents_deserialization(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            manifest=json.loads((MODELS/'model-manifest.json').read_text())
            (path/'model-manifest.json').write_text(json.dumps(manifest))
            (path/'global.pkl').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'integrity'):
                predict(np.zeros((1,213),np.float32),np.zeros((1,6),np.float32),np.array(['cohort']),np.array(['activity']),path)

    def test_alignment_query_identity_is_checked(self):
        with self.assertRaisesRegex(ValueError,'alignment query'):
            evaluate(CANDIDATES,'>parent\n'+PARENT,STRUCTURE,ALIGNMENT.replace(PARENT,'VCDEFGHIKLMNPQRSTVWY'),MODELS,esm_cache=cache())

    def test_duplicate_identifiers_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'duplicate FASTA identifier'):
            self.run_cohort(CANDIDATES.replace('>two','>one'))

    def test_cli_normal_entry_point_writes_scored_outputs(self):
        from protein_audit.cli import main
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            values={'candidates.fasta':CANDIDATES,'parent.fasta':'>parent\n'+PARENT,
                    'parent.pdb':STRUCTURE,'alignment.a2m':ALIGNMENT,'esm.json':json.dumps(cache())}
            for name,value in values.items():
                (root/name).write_text(value)
            arguments=['assisted',str(root/'candidates.fasta'),'--reference',str(root/'parent.fasta'),
                       '--structure',str(root/'parent.pdb'),'--alignment',str(root/'alignment.a2m'),
                       '--models',str(MODELS),'--esm-cache',str(root/'esm.json'),'--output',str(root/'output')]
            self.assertEqual(main(arguments),0)
            result=json.loads((root/'output/assisted-results.json').read_text())
            self.assertEqual(result['scored_count'],2)

    def test_http_form_upload_and_error_paths(self):
        from http.server import HTTPServer
        import threading
        import urllib.parse
        import urllib.request
        import urllib.error
        from protein_audit.web import make_handler
        server=HTTPServer(('127.0.0.1',0),make_handler(assisted_model_path=str(MODELS)))
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        url=f'http://127.0.0.1:{server.server_port}/assisted'
        try:
            with urllib.request.urlopen(url) as response:
                self.assertEqual(response.status,200)
                self.assertIn('action="/assisted"',response.read().decode())
            fields={'assisted_candidates':CANDIDATES,'assisted_parent':'>parent\n'+PARENT,
                    'assisted_structure':STRUCTURE,'assisted_alignment':ALIGNMENT,
                    'assisted_esm_cache':json.dumps(cache()),'assisted_endpoint':'activity'}
            boundary='ProteinAuditSyntheticTest'
            parts=[]
            for name,value in fields.items():
                parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="fixture.txt"\r\nContent-Type: text/plain\r\n\r\n'+value+'\r\n').encode())
            body=b''.join(parts)+f'--{boundary}--\r\n'.encode()
            request=urllib.request.Request(url,body,headers={'Content-Type':f'multipart/form-data; boundary={boundary}'})
            with urllib.request.urlopen(request) as response:
                page=response.read().decode()
                self.assertIn('one',page)
                self.assertIn('scored',page)
            fields['assisted_esm_cache']='{}'
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(url,urllib.parse.urlencode(fields).encode())
            self.assertEqual(error.exception.code,400)
            self.assertIn('parent SHA-256',error.exception.read().decode())
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


class AssistedFormTests(unittest.TestCase):
    def test_server_command_forwards_optional_assisted_paths(self):
        from protein_audit.cli import main
        with patch('protein_audit.web.serve') as serve:
            self.assertEqual(main(['serve','--assisted-model-dir','models','--esm2-model-dir','weights']),0)
        self.assertEqual(serve.call_args.kwargs['assisted_model_path'],'models')
        self.assertEqual(serve.call_args.kwargs['esm2_model_path'],'weights')

    def test_core_form_links_to_local_assisted_route(self):
        from protein_audit.web import render_home,render_assisted_form
        self.assertIn('href="/assisted"',render_home())
        form=render_assisted_form(True)
        self.assertIn('action="/assisted"',form)
        self.assertIn('assisted_esm_cache',form)
        self.assertNotIn('https://',form)

    def test_error_message_is_escaped(self):
        from protein_audit.web import render_assisted_form
        self.assertNotIn('<script>',render_assisted_form(True,'<script>'))
