"""Download FSD50K's metadata and its candidate clips into fsd50k_dir of config.toml.

NVS-38K is not downloaded here: extract.py reads a local copy from nvs38k_dir.

    python download.py
"""
import argparse

from nvv import fsd50k
from nvv.config import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.toml")
    args = ap.parse_args()
    fsd50k.download(load_config(args.config).paths.fsd50k_dir)


if __name__ == "__main__":
    main()
