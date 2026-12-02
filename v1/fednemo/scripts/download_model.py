"""Download nvidia/Nemotron-Mini-4B-Instruct safetensors checkpoint from Hugging Face.

    python -m fednemo.scripts.download_model
    python -m fednemo.scripts.download_model --dest v1/models/Nemotron-Mini-4B-Instruct

Downloads only model.safetensors + tokenizer/config files (~8.4 GB) by default,
skipping legacy pytorch_model.bin and .nemo archives.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..config import V1_DIR

DEFAULT_REPO_ID = "nvidia/Nemotron-Mini-4B-Instruct"
DEFAULT_DEST = V1_DIR / "models" / "Nemotron-Mini-4B-Instruct"


def download_checkpoint(
    repo_id: str = DEFAULT_REPO_ID,
    dest: Path = DEFAULT_DEST,
    revision: str | None = None,
    include_bin: bool = False,
) -> Path:
    """Download the Nemotron-Mini-4B-Instruct checkpoint from Hugging Face Hub."""
    from huggingface_hub import snapshot_download

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    ignore = [] if include_bin else ["*.bin", "nemo/*"]
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        revision=revision,
        ignore_patterns=ignore,
    )
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Nemotron-Mini-4B-Instruct from Hugging Face")
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--include-bin", action="store_true", help="also download pytorch_model.bin and nemo/")
    args = ap.parse_args()

    print(f"Downloading {args.repo_id} -> {args.dest} ...")
    out = download_checkpoint(
        repo_id=args.repo_id,
        dest=args.dest,
        revision=args.revision,
        include_bin=args.include_bin,
    )
    print(f"Ready: {out}")


if __name__ == "__main__":
    main()

