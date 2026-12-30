"""Add the source runtime and integrity manifest to a converted checkpoint."""
import argparse
import hashlib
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

runtime = out / "runtime"
(runtime / "llada_live_mlx").mkdir(exist_ok=True, parents=True)
for item in ["pyproject.toml", "NOTICE", "LICENSE", "LICENSE-APACHE-2.0", "LEGAL.md", "README.md"]:
    shutil.copyfile(root / item, runtime / item)
for path in (root / "llada_live_mlx").iterdir():
    if path.suffix in {".py", ".html"}:
        shutil.copyfile(path, runtime / "llada_live_mlx" / path.name)
shutil.copyfile(root / "MODEL_CARD.md", out / "README.md")
shutil.copyfile(root / "NOTICE", out / "NOTICE")
checksums = []
for path in sorted(out.rglob("*")):
    rel = path.relative_to(out)
    if not path.is_file() or rel.name == "SHA256SUMS" or any(x.startswith(".") for x in rel.parts):
        continue
    with path.open("rb") as f:
        checksums.append(f"{hashlib.file_digest(f, 'sha256').hexdigest()}  {rel}")
(out / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
print(f"Prepared {len(checksums)} files in {out}")
