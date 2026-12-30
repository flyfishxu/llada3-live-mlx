"""Add the Hugging Face model card to a converted checkpoint."""
import argparse
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("directory", nargs="?", type=Path, default=root / "models/LLaDA3.0-Live-MLX-8bit")
out = parser.parse_args().directory.resolve()
for part in ("talker", "thinker"):
    if not (out / part / "model.safetensors").is_file():
        parser.error(f"Missing {part} checkpoint")
if not (out / "router/mapping.json").is_file() or "llada3_live_mlx" not in (out / "config.json").read_text():
    parser.error("Expected a converted MLX checkpoint")

shutil.copyfile(root / ".github/MODEL_CARD.md", out / "README.md")
print(f"Updated {out / 'README.md'}")
