#!/usr/bin/env python3
"""Write the placeholder parquet files the trainer's data loader expects (no download needed).

The ALFWorld games are driven by the environment itself (ALFWORLD_DATA): every row of these
files is the same empty user prompt, and the number of rows only sets how many tasks the
data loader yields per batch (train: tasks per update; test: validation episodes). This
replaces the base trainer's examples/data_preprocess/prepare.py, which downloads an unrelated
dataset (hiyouga/geometry3k) only to obtain a row count; the resulting files have the same
columns and Arrow types, and the trainer never reads the dataset's answer field.

  python scripts/alfworld/make_placeholder_data.py --local_dir runtime/data/agent \
      --train_data_size 16 --val_data_size 32       # writes <local_dir>/text/{train,test}.parquet
"""
import argparse
import os

import datasets


def build(split: str, n: int) -> datasets.Dataset:
    return datasets.Dataset.from_dict({
        "answer": [""] * n,
        "data_source": ["text"] * n,
        "prompt": [[{"content": "", "role": "user"}] for _ in range(n)],
        "ability": ["agent"] * n,
        "extra_info": [{"index": i, "split": split} for i in range(n)],
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local_dir", required=True)
    ap.add_argument("--train_data_size", type=int, default=16)
    ap.add_argument("--val_data_size", type=int, default=32)
    a = ap.parse_args()
    out = os.path.join(a.local_dir, "text")
    os.makedirs(out, exist_ok=True)
    build("train", a.train_data_size).to_parquet(os.path.join(out, "train.parquet"))
    build("test", a.val_data_size).to_parquet(os.path.join(out, "test.parquet"))
    print(f"wrote {out}/train.parquet ({a.train_data_size} rows) and test.parquet ({a.val_data_size} rows)")


if __name__ == "__main__":
    main()
