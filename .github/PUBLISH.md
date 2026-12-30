# Packaging the MLX checkpoint

Use the Python environment described in [README.md](../README.md). The source and weights are published separately.

- [GitHub source](https://github.com/flyfishxu/llada3-live-mlx)
- [Hugging Face model](https://huggingface.co/mlx-community/LLaDA3.0-Live-8bit)

After conversion, refresh the model card. Keep the inference code in GitHub. Check the recorded file sizes and evaluation results whenever the weights change.

```sh
model=models/LLaDA3.0-Live-MLX-8bit
python scripts/prepare_hf.py "$model"
python -m unittest discover -s tests
```

Before uploading, confirm the destination and applicable redistribution terms for the weights, tokenizer and voice. The source licenses are separate from the model terms. Upload only the prepared directory to a repository you can write to.

```sh
hf auth login
hf upload OWNER/LLaDA3.0-Live-8bit "$model" . --repo-type model \
  --include README.md --include LEGAL.md --include config.json \
  --include 'router/*.json' --include 'thinker/*.json' --include 'talker/*.json' \
  --include '*/model.safetensors'
```
