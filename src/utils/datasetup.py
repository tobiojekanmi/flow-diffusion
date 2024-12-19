"""
Dataset setup utility: downloads and preprocesses datasets into a canonical
layout for use by DataManager.

Output layout::

    {data_dir}/{dataset_name}/
        images/           PNG files, named {idx:08d}.png
        metadata.csv      columns: image_path, label, split
                          label=-1 for unlabeled samples

Supported datasets:
    mnist | cifar10 | stl10 | flowers102 | food101 | celeba_hq | afhq

Resolution strategy:
    mnist       28×28 native  → stored at 32×32   (pad to match patch models)
    cifar10     32×32 native  → stored at 32×32   (no resize)
    stl10       96×96 native  → stored at 64×64   (medium resolution)
    flowers102  ~500px native → stored at 64×64   (medium resolution)
    food101     variable      → stored at 64×64   (medium resolution)
    celeba_hq   256–1024px    → stored at 256×256 (encode to 32 with SD-VAE)
    afhq        512px native  → stored at 256×256 (encode to 32 with SD-VAE)

Usage::

    from src.utils.datasetup import setup_dataset
    setup_dataset("cifar10", "./data")
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import shutil
import urllib.request
from typing import List, Optional, Tuple
from urllib.parse import urlparse

import torchvision.datasets as tv_datasets
from PIL import Image
from tqdm import tqdm


SUPPORTED_DATASETS = [
    "mnist", "cifar10", "stl10", "flowers102", "food101", "celeba_hq", "afhq"
]

_DATASET_URLS = {
    "celeba_hq": "https://www.dropbox.com/s/f7pvjij2xlpff59/celeba_hq.zip?dl=1",
    "afhq":      "https://www.dropbox.com/s/vkzjokiwof5h8w6/afhq_v2.zip?dl=1",
}


# ---------------------------------------------------------------------------
# Parallel image-saving worker
# ---------------------------------------------------------------------------

def _save_image_worker(args: Tuple) -> Tuple[str, int, str]:
    """Save a single image.  Returns (rel_path, label, split)."""
    idx, img, label, split, out_dir, resize = args
    if resize is not None:
        img = img.resize((resize, resize), Image.LANCZOS)
    fname = f"{idx:08d}.png"
    img.save(os.path.join(out_dir, fname), format="PNG")
    return f"images/{fname}", label, split


# ---------------------------------------------------------------------------
# Core torchvision helper
# ---------------------------------------------------------------------------

def _process_torchvision(
    dset_class,
    split_configs: List[Tuple[str, dict]],
    out_root: str,
    label_offset: int = 0,
    resize: Optional[int] = None,
    num_workers: int = 4,
) -> None:
    """Download a torchvision dataset and write metadata.csv."""
    images_dir = os.path.join(out_root, "images")
    os.makedirs(images_dir, exist_ok=True)

    save_args = []
    global_idx = 0

    for split_name, kwargs in split_configs:
        dset = dset_class(root=out_root, download=True, transform=None, **kwargs)
        is_unlabeled = (split_name == "unlabeled")

        for sample in tqdm(dset, desc=f"Processing {split_name}"):
            if is_unlabeled:
                img   = sample if isinstance(sample, Image.Image) else sample[0]
                label = -1
            else:
                img, label = sample
                label = int(label) - label_offset if label_offset else int(label)

            save_args.append((global_idx, img, label, split_name, images_dir, resize))
            global_idx += 1

    with mp.Pool(num_workers) as pool:
        results = list(
            tqdm(pool.imap(_save_image_worker, save_args),
                 total=len(save_args), desc="Saving images")
        )

    _write_metadata(out_root, results)


def _write_metadata(out_root: str, rows: List[Tuple[str, int, str]]) -> None:
    """Write metadata.csv with columns: image_path, label, split."""
    csv_path = os.path.join(out_root, "metadata.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "label", "split"])
        writer.writerows(rows)
    print(f"Metadata written → {csv_path}  ({len(rows)} images)")


# ---------------------------------------------------------------------------
# URL download helper (handles ?dl=1 and similar query strings)
# ---------------------------------------------------------------------------

def _download_url_to_file(url: str, dest_dir: str) -> str:
    """Download url to dest_dir, using a clean filename (no query params).

    Returns the path to the downloaded file.
    """
    os.makedirs(dest_dir, exist_ok=True)
    # Strip query string from URL to derive a clean filename
    parsed   = urlparse(url)
    basename = os.path.basename(parsed.path)   # e.g. "celeba_hq.zip"
    dest     = os.path.join(dest_dir, basename)
    if os.path.isfile(dest):
        print(f"[datasetup] Archive already downloaded: {dest}")
        return dest
    print(f"[datasetup] Downloading {url} → {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def _extract_archive(archive_path: str, dest_dir: str) -> None:
    """Extract a .zip or .tar.gz archive."""
    import zipfile, tarfile
    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    elif archive_path.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path) as tf:
            tf.extractall(dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")


# ---------------------------------------------------------------------------
# Per-dataset setup functions
# ---------------------------------------------------------------------------

def setup_mnist(data_dir: str, resize: Optional[int] = 32, num_workers: int = 4) -> None:
    """MNIST: 60k train + 10k test, 28×28 grayscale, 10 classes.
    Resized to 32×32 by default for compatibility with patch-based models."""
    out = os.path.join(data_dir, "mnist")
    if _already_done(out):
        return
    _process_torchvision(
        tv_datasets.MNIST,
        [("train", {"train": True}), ("test", {"train": False})],
        out_root=out,
        resize=resize,
        num_workers=num_workers,
    )


def setup_cifar10(data_dir: str, resize: Optional[int] = None, num_workers: int = 4) -> None:
    """CIFAR-10: 50k train + 10k test, 32×32 RGB, 10 classes."""
    out = os.path.join(data_dir, "cifar10")
    if _already_done(out):
        return
    _process_torchvision(
        tv_datasets.CIFAR10,
        [("train", {"train": True}), ("test", {"train": False})],
        out_root=out,
        resize=resize,
        num_workers=num_workers,
    )


def setup_stl10(data_dir: str, resize: Optional[int] = 64, num_workers: int = 4) -> None:
    """STL-10: 5k train + 8k test + 100k unlabeled, 96×96 RGB, 10 classes.
    Resized to 64×64 by default. Unlabeled samples have label=-1."""
    out = os.path.join(data_dir, "stl10")
    if _already_done(out):
        return
    _process_torchvision(
        tv_datasets.STL10,
        [
            ("train",     {"split": "train"}),
            ("test",      {"split": "test"}),
            ("unlabeled", {"split": "unlabeled"}),
        ],
        out_root=out,
        resize=resize,
        num_workers=num_workers,
    )


def setup_flowers102(data_dir: str, resize: Optional[int] = 64, num_workers: int = 4) -> None:
    """Oxford 102 Flowers: ~9k images, ~500px native, 102 classes.
    Torchvision labels are 1-indexed; we offset to 0-indexed.
    Resized to 64×64 by default."""
    out = os.path.join(data_dir, "flowers102")
    if _already_done(out):
        return
    _process_torchvision(
        tv_datasets.Flowers102,
        [
            ("train", {"split": "train"}),
            ("val",   {"split": "val"}),
            ("test",  {"split": "test"}),
        ],
        out_root=out,
        label_offset=1,   # torchvision returns 1-indexed labels
        resize=resize,
        num_workers=num_workers,
    )


def setup_food101(data_dir: str, resize: Optional[int] = 64, num_workers: int = 4) -> None:
    """Food-101: 75k train + 25k test, variable size, 101 classes.
    Resized to 64×64 by default."""
    out = os.path.join(data_dir, "food101")
    if _already_done(out):
        return
    _process_torchvision(
        tv_datasets.Food101,
        [
            ("train", {"split": "train"}),
            ("test",  {"split": "test"}),
        ],
        out_root=out,
        resize=resize,
        num_workers=num_workers,
    )


def setup_celeba_hq(
    data_dir: str,
    resize: Optional[int] = 256,
    delete_archive: bool = True,
    num_workers: int = 4,
) -> None:
    """CelebA-HQ: ~30k face images, 256–1024px native, no class labels.
    Downloaded from Dropbox. Stored at 256×256 by default for SD-VAE encoding."""
    out = os.path.join(data_dir, "celeba_hq")
    if _already_done(out):
        return

    images_dir = os.path.join(out, "images")
    os.makedirs(out, exist_ok=True)

    if not os.path.isdir(images_dir):
        archive = _download_url_to_file(_DATASET_URLS["celeba_hq"], out)
        _extract_archive(archive, out)
        if delete_archive:
            os.remove(archive)

        # Archive typically extracts to out/celeba_hq/ — rename to images/
        extracted = os.path.join(out, "celeba_hq")
        if os.path.isdir(extracted):
            os.rename(extracted, images_dir)
        else:
            os.makedirs(images_dir, exist_ok=True)
            for fname in os.listdir(out):
                fpath = os.path.join(out, fname)
                if os.path.isfile(fpath) and fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    shutil.move(fpath, os.path.join(images_dir, fname))

    if not os.path.isdir(images_dir):
        raise RuntimeError(f"Images directory not found after extraction: {images_dir}")

    image_files = sorted(
        f for f in os.listdir(images_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    save_args = [
        (idx, Image.open(os.path.join(images_dir, fname)).convert("RGB"),
         0, "train", images_dir, resize)
        for idx, fname in enumerate(image_files)
    ]

    with mp.Pool(num_workers) as pool:
        results = list(
            tqdm(pool.imap(_save_image_worker, save_args),
                 total=len(save_args), desc="Processing CelebA-HQ")
        )

    _write_metadata(out, results)


def setup_afhq(
    data_dir: str,
    resize: Optional[int] = 256,
    delete_archive: bool = True,
    num_workers: int = 4,
) -> None:
    """AFHQ v2: ~15k images of cats/dogs/wild, 512px native, 3 classes.
    Downloaded from Dropbox. Stored at 256×256 by default for SD-VAE encoding.

    Class mapping: cat=0, dog=1, wild=2
    """
    out = os.path.join(data_dir, "afhq")
    if _already_done(out):
        return

    images_dir = os.path.join(out, "images")
    os.makedirs(out, exist_ok=True)

    if not os.path.isdir(images_dir):
        archive = _download_url_to_file(_DATASET_URLS["afhq"], out)
        _extract_archive(archive, out)
        if delete_archive:
            os.remove(archive)

        os.makedirs(images_dir, exist_ok=True)
        class_to_label  = {"cat": 0, "dog": 1, "wild": 2}
        extracted_root  = os.path.join(out, "afhq_v2")

        if not os.path.isdir(extracted_root):
            raise RuntimeError(
                f"Expected extracted directory {extracted_root!r} not found. "
                "Check the archive contents."
            )

        for split in ("train", "val"):
            split_path = os.path.join(extracted_root, split)
            if not os.path.isdir(split_path):
                continue
            for cls in class_to_label:
                cls_path = os.path.join(split_path, cls)
                if not os.path.isdir(cls_path):
                    continue
                for fname in os.listdir(cls_path):
                    src = os.path.join(cls_path, fname)
                    dst = os.path.join(images_dir, f"{split}_{cls}_{fname}")
                    shutil.move(src, dst)

        shutil.rmtree(extracted_root)

    if not os.path.isdir(images_dir):
        raise RuntimeError(f"Images directory not found after extraction: {images_dir}")

    class_to_label = {"cat": 0, "dog": 1, "wild": 2}
    image_files    = sorted(
        f for f in os.listdir(images_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    save_args = []
    for idx, fname in enumerate(image_files):
        parts = fname.split("_")   # e.g. train_cat_000123.jpg
        split = parts[0]
        cls   = parts[1]
        label = class_to_label.get(cls, -1)
        save_args.append(
            (idx, Image.open(os.path.join(images_dir, fname)).convert("RGB"),
             label, split, images_dir, resize)
        )

    with mp.Pool(num_workers) as pool:
        results = list(
            tqdm(pool.imap(_save_image_worker, save_args),
                 total=len(save_args), desc="Processing AFHQ")
        )

    _write_metadata(out, results)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _already_done(out_root: str) -> bool:
    """Return True if the dataset has already been preprocessed."""
    done = (
        os.path.isdir(os.path.join(out_root, "images"))
        and os.path.isfile(os.path.join(out_root, "metadata.csv"))
    )
    if done:
        print(f"[datasetup] Dataset already preprocessed at {out_root} — skipping.")
    return done


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def setup_dataset(
    dataset_name: str,
    data_dir: str,
    resize: Optional[int] = None,
    delete_archive: bool = True,
    num_workers: int = 4,
) -> None:
    """Download and preprocess a dataset.

    Args:
        dataset_name:   One of the SUPPORTED_DATASETS.
        data_dir:       Root directory; dataset will be placed in
                        {data_dir}/{dataset_name}/.
        resize:         Optional square resize applied to every image.
                        If None, dataset-specific defaults are used.
        delete_archive: Remove downloaded archives after extraction.
        num_workers:    Parallel image-saving workers.
    """
    dataset_name = dataset_name.lower()
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset {dataset_name!r}. "
            f"Choose from: {SUPPORTED_DATASETS}"
        )

    print(f"[datasetup] Setting up '{dataset_name}' in {data_dir} ...")

    kw = dict(data_dir=data_dir, num_workers=num_workers)
    if resize is not None:
        kw["resize"] = resize

    if dataset_name == "mnist":
        setup_mnist(**kw)
    elif dataset_name == "cifar10":
        setup_cifar10(**kw)
    elif dataset_name == "stl10":
        setup_stl10(**kw)
    elif dataset_name == "flowers102":
        setup_flowers102(**kw)
    elif dataset_name == "food101":
        setup_food101(**kw)
    elif dataset_name == "celeba_hq":
        setup_celeba_hq(delete_archive=delete_archive, **kw)
    elif dataset_name == "afhq":
        setup_afhq(delete_archive=delete_archive, **kw)

    print(f"[datasetup] Done: {dataset_name}")
