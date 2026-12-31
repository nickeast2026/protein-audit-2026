# ESM-2-assisted scoring (v11)

The fitted v11 estimators combine precomputed native and ESM-2 features. The scorer normalizes ranks within each assay cohort and uses endpoint-specific estimators.

Install Core and the versions listed in `requirements-inference.txt`. From this directory, run the synthetic example.

```sh
python assisted_score.py synthetic_features.npz example-output.csv
```

Supply a NumPy NPZ file with these arrays for your own inputs.

| Array | Shape or contents |
| --- | --- |
| `native_features` | `n × 213`, in the original cache order (154 sequence, 41 structure, 18 profile) |
| `esm_features` | `n × 6` |
| `assay`, `endpoint`, `identifier` | One entry per row in the feature arrays |

The estimators are pickle files. Load trusted copies using the scikit-learn version in [`models/model-manifest.json`](models/model-manifest.json). The scorer requires features you have already computed. Obtain the original model weights and caches separately if you need to reproduce feature generation.

Training used the historical ProteinGym development partition. Interpret outputs as rank scores within the input cohort. The validation covers precomputed-feature inference on the studied partitions. The model manifest records file sizes and numerical reproduction tolerance.
