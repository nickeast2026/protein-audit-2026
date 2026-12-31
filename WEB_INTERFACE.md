# Local web interface

From an installed package, start the server and open `http://127.0.0.1:8765`.

```sh
protein-audit serve
```

Use `--port` to change the port. You can also run the server with `python -m protein_audit serve` after installing the package, or with `python protein-audit.pyz serve` after building a zipapp with `python scripts/build_zipapp.py`.

The interface uses Python's standard-library `ThreadingHTTPServer`. This is a development server for local use and accepts loopback addresses.

| Route | Method | Purpose |
| --- | --- | --- |
| `/` | GET | Open the analysis, validation, and benchmark forms |
| `/instructions` | GET | Read input requirements and guidance on the results |
| `/health` | GET | Check server status and offline configuration |
| `/analyze` | POST | Score candidates and select a panel. Use `output=bundle` for a ZIP. |
| `/validate` | POST | Compare a selected panel with experimental outcomes |
| `/benchmark-function` | POST | Score function calls against labelled sequences |
| `/assisted` | GET, POST | Open the Assisted form or score a cohort when the optional models are configured |

For analysis, upload a candidate FASTA and add a reference FASTA, structure, or function annotations when available. Validation takes a candidate file and an outcomes CSV. The function benchmark takes labelled sequences and a Function Pack.

For larger libraries, use the disk-backed command line workflow.

```sh
protein-audit screen candidates.fasta --output run --plate-size 96
```

Core processes form submissions locally and returns the results in the response. See the [project README](README.md) and [data guide](DATA_SOURCES.md) for the evaluation scope.
