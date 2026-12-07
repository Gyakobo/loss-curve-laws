"""
Second dataset: a slice of FineWeb-Edu (HuggingFaceFW/fineweb-edu, "sample-10BT"), tokenized with
the same GPT-2 BPE as TinyStories.

Streams documents in the dataset's own order; the first ~5M tokens go to validation, the next
~300M to training (one 24k-step run uses 24000 x 32 x 256 = 197M tokens). Writes
data/fwe/train.bin and data/fwe/val.bin, uint16, end-of-text token between documents.

    python data/prepare_fwe.py            # ~1-2 h, mostly download; ~600 MB on disk
"""
import os

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fwe")
VAL_TOKENS = 5_000_000
TRAIN_TOKENS = 300_000_000


def write(path, chunks, total):
    arr = np.memmap(path, dtype=np.uint16, mode="w+", shape=(total,))
    i = 0
    for c in chunks:
        arr[i:i + len(c)] = c
        i += len(c)
    arr.flush()
    print(f"{path}: {total:,} tokens")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train",
                      streaming=True)
    val, train, n_val, n_train = [], [], 0, 0
    bar = tqdm(total=VAL_TOKENS + TRAIN_TOKENS, unit="tok", unit_scale=True)
    for doc in ds:
        ids = enc.encode_ordinary(doc["text"])
        ids.append(enc.eot_token)
        a = np.array(ids, dtype=np.uint16)
        if n_val < VAL_TOKENS:
            val.append(a)
            n_val += len(a)
        else:
            train.append(a)
            n_train += len(a)
        bar.update(len(a))
        if n_train >= TRAIN_TOKENS:
            break
    bar.close()
    write(os.path.join(OUT_DIR, "val.bin"), val, n_val)
    write(os.path.join(OUT_DIR, "train.bin"), train, n_train)


if __name__ == "__main__":
    main()
