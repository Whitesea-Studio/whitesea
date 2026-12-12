# Migration

`whitesea_v1_to_v2.py` turns a version 1 `.whitesea` file into a version 2 file, which is what the engine reads. Nothing
is downloaded or re-quantized: every model section is copied byte for byte, the expert profile is dropped (the engine
ships its own, [data/profiles](../../data/profiles)), and the 8-bit hyper-connection table (`hc8`) is computed from the
file's own matrices, bit for bit what a version 1 start computed.

```sh
python3 tools/migrations/whitesea_v1_to_v2.py Qwen3.8-FN-NVFP4.whitesea Qwen3.8-FN-NVFP4.v2.whitesea
```

It needs Python 3.12+ with numpy, and free disk space for a second copy of the file. The old file is only read; delete
it once the new one runs. What changed between the versions: [the file format changelog](../../docs/whitesea-file-changelog.md).

`config_v1_to_v2.py` turns a single-model server config (`"server"` naming the model, `"engine"` its flags) into the v2
shape with `"models"`, which is what the server reads ([configuration](../../docs/configuration/models.md)). The old file
is only read: it prints the new one, or writes it to a new file with `-o`.

```sh
python3 tools/migrations/config_v1_to_v2.py whitesea_config.json -o whitesea_config.v2.json
```
