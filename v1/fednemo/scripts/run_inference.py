"""CLI: run inference on a scanned medical report image or raw symptom text.

    set NVIDIA_API_KEY=nvapi-...
    python -m fednemo.scripts.run_inference --image report.png --tag final
    python -m fednemo.scripts.run_inference --text "High fever, chills, sweating..." --tag final

Image mode makes one external call (nemotron-parse); --text mode is 100% local.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from ..inference.infer import run_inference, run_text_inference


def main() -> None:
    ap = argparse.ArgumentParser(description="FedNeMo inference on a report image or text")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--image", help="path to a scanned report image")
    grp.add_argument("--text", help="direct clinical symptom text (100% local, no API call)")
    ap.add_argument("--question", default="", help="doctor's question (optional)")
    ap.add_argument("--schema", choices=["symptom2disease", "uci", "ptbxl"],
                    default="symptom2disease",
                    help="prompt serialization schema (default: symptom2disease)")
    ap.add_argument("--tag", default="final", help="adapter artifact tag (default: final)")
    ap.add_argument("--adapter", type=Path, default=None, help="explicit path to .pt adapter")
    ap.add_argument("--api-key", default=None, help="override NVIDIA_API_KEY env var")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S", stream=sys.stdout,
    )

    if args.text:
        result = run_text_inference(
            symptom_text=args.text, question=args.question,
            source_schema=args.schema, adapter_path=args.adapter, tag=args.tag,
        )
    else:
        result = run_inference(
            image_path=args.image, question=args.question,
            source_schema=args.schema, api_key=args.api_key,
            adapter_path=args.adapter, tag=args.tag,
        )

    print("\n=== INFERENCE RESULT ===")
    if result.parse_status != "ok":
        print(f"Document parsing failed: {result.parse_error}")
        return
    if result.mapped_fields:
        print(f"Mapped fields: {result.mapped_fields}")
    print(f"Predicted label: {result.predicted_label}")
    print("\nModel answer:\n" + result.answer)


if __name__ == "__main__":
    main()
