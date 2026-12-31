# Tests

Use Python 3.11 or newer and run the tests from the repository root.

```sh
python -m pip install .
python -m unittest discover -s tests
```

For the Assisted tests, install the optional dependencies. Some historical checks also need pandas and PyArrow.

```sh
python -m pip install ".[assisted]" pandas pyarrow
python -m unittest discover -s tests
```

Tests that require an authoring checkout, Git metadata, or external fixtures report a skip when the prerequisites are absent. The [data guide](DATA_SOURCES.md) lists the external benchmark inputs. Keep local copies of the RP3Net mapping, raw datasets, and feature caches out of the public repository.
