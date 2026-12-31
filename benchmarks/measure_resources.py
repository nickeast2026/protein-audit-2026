from pathlib import Path
import ctypes
from ctypes import wintypes
import gzip
import json
import os
import platform
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent
sys.path[:0]=[str(SOURCE/'scripts'),str(SOURCE/'src')]
from export_evolution_predictions_0_23 import _score
from benchmark_compact_inference_0_23 import Counters

def peak_ram():
    counters=Counters()
    counters.cb=ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype=wintypes.HANDLE
    function=ctypes.windll.psapi.GetProcessMemoryInfo
    function.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    function.restype=wintypes.BOOL
    if not function(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
        raise OSError('Process memory measurement failed')
    return int(counters.PeakWorkingSetSize)

cache=np.load(SOURCE/'validation/major-upgrade-0.23/evolution/feature-cache.npz',allow_pickle=False)
started=time.perf_counter()
matrix=np.concatenate((cache['combined_test'],cache['evolution_test']),axis=1)
load_seconds=time.perf_counter()-started
model_path=SOURCE/'src/protein_audit/model_data/evolution_structure_mutation_fitness_v1.json.gz'
model=json.loads(gzip.decompress(model_path.read_bytes()))
rows=[]
for n in (24,48,96,384,1000):
    timings=[]
    for repeat in range(3):
        start=time.perf_counter()
        score=_score(matrix[:n],model['heads']['global'])
        timings.append(time.perf_counter()-start)
    rows.append(dict(rows=n,inference_seconds=timings,median_seconds=float(np.median(timings)),
                     peak_process_ram_bytes=peak_ram()))
wheel=next((ROOT/'release-candidates').glob('*.whl'))
import zipfile
with zipfile.ZipFile(wheel) as z:
    unpacked=sum(x.file_size for x in z.infolist())
    bundled_models=sum(x.file_size for x in z.infolist() if '/model_data/' in x.filename)
record=dict(hardware=platform.platform(),processor=platform.processor(),python=sys.version,
            wheel_bytes=wheel.stat().st_size,unpacked_wheel_bytes=unpacked,bundled_model_bytes=bundled_models,
            cache_load_seconds=load_seconds,measurements=rows,
            scope='Cached-feature inference. Whole-process peak includes NumPy and cached test matrix. Upstream structure generation, database searches, alignments excluded.',
            esm_weights='Original OneDrive file located but byte read failed. Live ESM-2 GPU inference unmeasured.',
            gpu_memory_bytes=None)
(ROOT/'results/measured-resources.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
