"""Prepare byte-identical GraphSAGE caches from trusted local materializations."""

import argparse
import gzip
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from measure_post_snapshots import ROOT, digest as sha256


def prepare_cache(source_dir, output_dir, expected_hashes):
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"Cache output directory already exists: {output_dir}")
    with TemporaryDirectory(prefix=".graphsage-cache-", dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "cache"
        staged.mkdir()
        for filename, digest in expected_hashes.items():
            source = source_dir / filename
            destination = staged / filename
            if sha256(source) == digest:
                shutil.copyfile(source, destination)
            else:
                # Torch stores the writer filename stem as its ZIP member prefix.
                # The frozen postHistory cache retains the trainer's staging stem.
                writer = staged / "postHistory.pt.tmp" if filename == "postHistory.pt" else destination
                torch.save(torch.load(source, mmap=True, map_location="cpu", weights_only=False), writer)
                if writer != destination:
                    writer.rename(destination)
            if sha256(destination) != digest:
                raise ValueError(f"Cache did not reproduce the archived SHA-256: {filename}")
        staged.rename(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Trusted local trainer cache")
    parser.add_argument("--out-cache-dir", type=Path, required=True, help="A fresh output directory")
    args = parser.parse_args()
    with gzip.open(ROOT / "final" / "paired.json.gz", "rb") as stream:
        expected = json.load(stream)["feature_cache_sha256"]
    prepare_cache(args.cache_dir, args.out_cache_dir, expected)


if __name__ == "__main__":
    main()
