# Storage for training runs

The catalog, [S04 scoring example](../README.md#score-a-prediction) and [offline tests](../scripts/README.md#offline-checks) run directly from a checkout. Full experiment runs use a separate data volume. The paths below are relative to the root in [shared_storage.json](../configs/shared_storage.json), which defaults to `persistent/biowm-share/payload/`.

| Location | Contents |
|---|---|
| `data/raw/<source>/` | Original archives subject to each source's data terms |
| `data/processed/` | Preprocessed inputs and frozen partitions |
| `data/manifests/` | Data checksums, sample identities and split records |
| `models/pretrained/` | Pretrained weights for the appropriate method |
| `models/checkpoints/` | Saved training states |
| `runs/` | Per-fold outputs, replay evidence and the shared experiment index |

## Original cluster environment

[RUN_BIOWM.sh](../RUN_BIOWM.sh) restores a pre-existing cluster environment from the local runtime archive. That archive and the training volumes are excluded from Git. On a provisioned machine, the following commands check the environment and read the registry.

```bash
bash RUN_BIOWM.sh --prepare-only
bash RUN_BIOWM.sh -- -m biowm validate
bash RUN_BIOWM.sh -- -m biowm storage
```

See [method runtimes](../configs/method_runtimes.json), [source-specific commands](development-history.zh-CN.md#运行和复跑) and the [H100 queue](acp4-h100.md) for the original run configuration. Keep local checkpoints and job logs on the data volume. Use the [archived tables](../reports/README.md) to check scores independently.
