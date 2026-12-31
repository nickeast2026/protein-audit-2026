# Data sources and reproduction

## Study data

| Dataset | Source and use |
| --- | --- |
| ProteinGym v1.3 | Notin et al., *NeurIPS* 2023. Substitution assays, binary labels, parent structures, and homolog alignments. [ProteinGym](https://proteingym.org/) |
| FireProtDB 2.0 / ProTherm | Musil et al. ProTherm source records for stability campaigns. [DOI](https://doi.org/10.1093/nar/gkaf1211) |
| S669 | Pancotti et al. Substitutions grouped by experimental structure. [DOI](https://doi.org/10.1093/bib/bbab555) |
| Published stability scores | Rossi et al. Forward-mutation predictions. [DOI](https://doi.org/10.1002/pro.70134) |
| TadA-Bench | Gao et al., *PMLR* 306 (2026). Official amino-acid training, validation, and test tables. [Paper and data](https://proceedings.mlr.press/v306/gao26ao.html) |
| RP3Net | Tankhilevich et al. Experimental workbook and FASTA. [Paper](https://doi.org/10.1093/bioinformatics/btag003), [source files](https://ftp.ebi.ac.uk/pub/software/RP3Net/publication/experimental_validation/) |
| eSOL | Niwa et al. Protein expression and solubility. [DOI](https://doi.org/10.1073/pnas.0811922106) |

Obtain external inputs from their original sources under the applicable terms. The study methods and Supporting Information give the comparator settings, selection rules, seeds, and uncertainty calculations.

## Regenerate the ProteinGym summary tables

From the repository root, run this command with NumPy and pandas installed.

```sh
python benchmarks/summarize_metrics.py --output reproduced-summary
```

The script reads `benchmarks/results/assays-*.csv` and applies the recorded exclusions and 4,000-draw component bootstrap. It writes the all-assay and family-filtered versions of `summary.csv` and `paired-contrasts.csv`, along with the per-assay tables.

The `scores-*.npy` files follow the original test-cache row order. Variant-level interpretation requires the matching labels and row metadata.

## RP3Net results

`benchmarks/results/expression_sensitivity.json` reports the all-97 and filtered 93-construct results. `validation/cluster-disjoint-retrain-0.24/developability/prospective-97-leakage-summary.json` records the exclusion and cluster counts.

To rerun the historical exclusion analysis, use the source FASTA, workbook, and a separately authorized local copy of the construct mapping. The script expects that mapping as `prospective-97-leakage.json` beside the aggregate summary. Git ignores the mapping file.

## Inputs for other reruns

- **Core inference** uses the included wheel or source and local sequence, structure, and profile inputs. See the [Assisted guide](assisted/README.md) for the fitted estimators' input format.
- **Matched ProteinGym fits** require the original native and ESM-2 feature matrices, labelled prediction table, row metadata, and profiles. The scripts read the ESM-2 matrices from `external-inputs/esm2_features_{split}.npy`. The historical split manifest is under `validation/major-upgrade-0.23/baseline/`.
- **TadA-Bench** uses the three official amino-acid split tables, converted to CSV with pandas and PyArrow, and the fitted Core sequence head. Results are in `benchmarks/results/tada_depths.json`.
- **External stability and expression comparisons** require the upstream predictions, structures, or spreadsheets cited above. S669 component results are in `benchmarks/results/s669-extended/component_results.json`.

The release includes per-assay estimates, selected historical partitions, and derived numerical results. Full benchmark reruns require external raw data, predictions, feature caches, and ESM-2 weights. Some historical scripts were run on Windows, and timing measurements apply to the recorded environment.

The archived wheel and fitted parameters retain their original numerical contents. The source release uses the wheel's modules and model files with a reconstructed packaging file.
