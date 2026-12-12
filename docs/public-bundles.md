# Models from Hugging Face

Every model in `ygaraty models` resolves to a Hugging Face GGUF repository.
Ygaraty caches the download and prepares the selected weights for your workers.

```sh
ygaraty models
ygaraty models info qwen3.5-0.8b
ygaraty launch --model qwen3.5-0.8b --num-workers 1 --open-chat
```

Choose the worker count at launch. Layer splits are prepared locally, and
memory requirements are calculated from the selected weights and context.

You can also provide a repository or a local checkpoint.

```sh
ygaraty pull unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M
ygaraty launch --model unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M --num-workers 2
ygaraty ls
```

Use `--quant` to choose another supported quantization.
For registered GGUF repositories that require `config.json` and
`tokenizer.json`, preparation first checks the checkpoint folder. It caches
missing files from the publisher’s base model in Ygaraty’s Hugging Face
cache. Local checkpoints outside the catalog must supply their own files.
Downloaded models remain in the cache between launches and software updates.
Existing session workspaces and locally prepared bundles can still be opened
with `--bundle`. Model aliases download from Hugging Face.

See [advanced launch options](advanced.md) for placement and network settings
and [model preparation](model-bundles.md) for custom checkpoints.
