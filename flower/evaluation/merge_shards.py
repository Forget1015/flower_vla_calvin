"""Merge sharded eval result JSON files and print CALVIN chain metrics."""
import argparse
import json
from collections import Counter


def count_success(results, max_i=5):
    count = Counter(results)
    step_success = []
    for i in range(1, max_i + 1):
        n = sum(count[j] for j in range(i, max_i + 1))
        step_success.append(n / len(results))
    return step_success


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+", help="shard json files")
    args = ap.parse_args()

    merged = {}
    for path in args.shards:
        with open(path) as f:
            d = json.load(f)
        for idx, r in zip(range(d["seq_start"], d["seq_end"]), d["results"]):
            merged[idx] = r

    indices = sorted(merged)
    results = [merged[i] for i in indices]
    n = len(results)
    print(f"Merged {n} sequences (indices {indices[0]}..{indices[-1]})")

    max_i = max(results) if results else 5
    max_i = max(max_i, 1)
    sr = count_success(results, max_i=max_i)
    avg = sum(results) / n
    print(f"Average successful sequence length: {avg:.4f}")
    print("Success rates for i instructions in a row:")
    for i, s in enumerate(sr, 1):
        print(f"  {i}: {s * 100:.1f}%")


if __name__ == "__main__":
    main()
