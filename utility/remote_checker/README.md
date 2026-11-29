# Remote Checker

Run from the project root or a copied result folder:

```bash
python -m unittest -v utility.remote_checker.test_core
OPENBLAS_NUM_THREADS=1 python -m utility.remote_checker.check_memory
```

The tests cover shared retrieval, dates, datasets and packing. The memory diagnostic uses a synthetic database under a Linux 2 GiB address-space cap. `bundle.relocated_bundle` provides a disposable relocated copy and offline environment for model-specific integration checks.
