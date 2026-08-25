#!/usr/bin/env python3
"""Validate a CMSR pretrain checkpoint before formal reuse."""

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline_cmsr import _load_checkpoint, validate_pretrain_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--feats", type=int, default=2)
    parser.add_argument("--pretrain_epochs", type=int, default=50)
    args = parser.parse_args()
    checkpoint = _load_checkpoint(args.checkpoint)
    validate_pretrain_manifest(
        checkpoint, args.task, args.seed,
        feats=args.feats, pretrain_epochs=args.pretrain_epochs,
    )
    print("CMSR_PRETRAIN_MANIFEST_PASS")


if __name__ == "__main__":
    main()
