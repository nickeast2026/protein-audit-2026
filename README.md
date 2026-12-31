# Protein Audit

Protein Audit scores protein variants and selects a panel for experimental testing. It uses sequence features and can also use structural and evolutionary information. It removes duplicates and records why variants were selected or excluded.

## Install

Use Python 3.11 or newer. From the repository root, install the bundled wheel in your Python environment.

```sh
python -m pip install --no-index --no-deps release/protein_audit-0.29.1-py3-none-any.whl
protein-audit --help
```

Core runs offline with the Python standard library. To install from source, run `python -m pip install .`. Building from source requires setuptools 77 or newer.

## Run the example

```sh
protein-audit analyze examples/candidates.fasta --reference examples/reference.fasta --output example-output --panel-size 12
```

This scores a synthetic library, selects 12 candidates, and writes a report and machine-readable results. Run `protein-audit analyze --help` for structure, profile, and selection options. See [the web interface guide](WEB_INTERFACE.md) for the local browser interface.

## Study files

The accompanying study, *What earns its weight? Evaluating evolutionary, structural and language-model information in protein variant prioritization*, compares feature sets on retrospective benchmarks and at fixed experimental budgets. The historical ProteinGym test partition was used during development.

- `benchmarks/`, `validation/`, and `scripts/` contain the retained results, split records, and analysis code.
- `study/` contains the Supporting Information and Excel figure workbook.
- [Data sources and reproduction](DATA_SOURCES.md) gives the command for regenerating the summary tables and lists the external inputs for full reruns.
- [Assisted scoring](assisted/README.md) describes the optional v11 estimators, which use precomputed native and ESM-2 features.

The source tree uses the same Python modules and six fitted Core model files as the archived wheel.

## Tests and license

Run `python -m unittest discover -s tests` after installation. See [Testing](TESTING.md) for optional dependencies.

Protein Audit is distributed under [GPL-3.0-or-later](COPYING). See the [third-party notices](THIRD_PARTY_NOTICES.md) for bundled components and external resources.
