# extract_word_features.py
# Step 1 of the FULL word-sign model: reads EVERY video of the Microsoft Citizen dataset with
# MediaPipe Hands and saves one small feature file per video in data\word_cache\.
# Uses several CPU cores. Safe to stop (close the window) and run again: videos that
# are already done are skipped, so it continues where it stopped.
#
#   python extract_word_features.py "C:\path\to\Citizen_dataset"  [--workers 4] [--every 2]

import argparse
import os
import sys
import time
from multiprocessing import Pool, cpu_count

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from app.pick_folder import ask_dataset_folder  # noqa: E402

from train_word_model import cache_name, find_files, read_split, video_frames  # noqa: E402

_EVERY = 2


def _init(every):
    global _EVERY
    _EVERY = every


def _work(src):
    try:
        return video_frames(src, _EVERY) is not None
    except Exception:  # noqa: BLE001  (unreadable video)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default=None)
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    ap.add_argument("--every", type=int, default=2, help="use every Nth frame")
    args = ap.parse_args()
    args.dataset = ask_dataset_folder(args.dataset)
    if not os.path.isdir(args.dataset):
        sys.exit(f"Folder not found: {args.dataset}")

    print("Looking for the CSV files and videos (can take a minute)...")
    csvs, videos = find_files(args.dataset)
    rows = []
    for name in ("train.csv", "val.csv", "test.csv"):
        if name in csvs:
            rows += read_split(csvs[name])
    if not rows:
        sys.exit("No train/val/test CSV files found in that folder.")
    jobs, missing = [], 0
    seen = set()
    for v, _, _ in rows:
        key = os.path.basename(v).lower()
        if key in seen:
            continue
        seen.add(key)
        src = videos.get(key)
        if not src:
            missing += 1
            continue
        if not os.path.exists(cache_name(src)):
            jobs.append(src)
    total = len(seen) - missing
    print(f"Videos listed: {len(seen):,}   found on disk: {total:,}   not found: {missing:,}")
    print(f"Already done: {total - len(jobs):,}   still to read: {len(jobs):,}   using {args.workers} CPU cores")
    if not jobs:
        print("All videos are done. Next: run train_full_word_model.bat")
        return

    t0, done, hands = time.time(), 0, 0
    with Pool(args.workers, initializer=_init, initargs=(args.every,)) as pool:
        for ok in pool.imap_unordered(_work, jobs, chunksize=4):
            done += 1
            hands += ok
            if done % 50 == 0 or done == len(jobs):
                rate = done / max(1e-6, time.time() - t0)
                left = (len(jobs) - done) / max(rate, 1e-6)
                print(f"  {done:,}/{len(jobs):,} videos  ({rate:.1f}/s, about {left / 3600:.1f} h left, "
                      f"hands found in {hands / done * 100:.0f}%)", flush=True)
    print("Finished reading videos. Next: run train_full_word_model.bat")


if __name__ == "__main__":
    main()
