#!/usr/bin/env python
"""
Dataset preparation script.

Downloads and preprocesses datasets into a canonical PNG + metadata.csv
layout that DataManager loads automatically on first use.

Supported datasets:
    mnist | cifar10 | stl10 | flowers102 | food101 | celeba_hq | afhq

Examples:
    python datasetup.py --dataset cifar10 --data_dir ./data
    python datasetup.py --dataset mnist   --data_dir ./data --resize 32
    python datasetup.py --dataset afhq    --data_dir ./data --resize 64
    python datasetup.py --dataset all     --data_dir ./data
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from src.utils.datasetup import setup_dataset, SUPPORTED_DATASETS


def parse_args():
    p = argparse.ArgumentParser(description="Download and prepare datasets")
    p.add_argument("--dataset",     required=True,
                   help=f"Dataset name or 'all'. Choices: {SUPPORTED_DATASETS}")
    p.add_argument("--data_dir",    default="./data", help="Root data directory")
    p.add_argument("--resize",      type=int, default=None,
                   help="Resize images to this square size (optional)")
    p.add_argument("--num_workers", type=int, default=4,
                   help="Parallel workers for image saving")
    p.add_argument("--keep_archive", action="store_true",
                   help="Keep downloaded archive after extraction")
    return p.parse_args()


def main():
    args = parse_args()

    targets = SUPPORTED_DATASETS if args.dataset == "all" else [args.dataset]

    for ds in targets:
        print(f"\n{'='*50}")
        print(f"Setting up: {ds}")
        print(f"{'='*50}")
        try:
            setup_dataset(
                ds,
                data_dir=args.data_dir,
                resize=args.resize,
                delete_archive=not args.keep_archive,
                num_workers=args.num_workers,
            )
        except Exception as e:
            import traceback
            print(f"Error setting up {ds}: {e}")
            traceback.print_exc()

    print("\nAll done.")


if __name__ == "__main__":
    main()
