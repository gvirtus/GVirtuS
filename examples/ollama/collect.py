#!/usr/bin/env python3
"""From the JSON records of bench.py in data/raw to data/runs.csv, one line for each request or parallel round.

Then it prints the tables of the README, as medians, and says which texts differ from those of the native execution on
the same GPU, with the same settings. Only the sequential requests are compared: after a parallel round two native
runs can differ too.
"""
import csv
import glob
import json
import os
from statistics import median

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "data", "runs.csv")
FIELDS = ["client", "gpu", "path", "variant", "model", "date", "load_average", "vram_mib", "load_s", "workload", "round", "prompt",
          "tokens", "tokens_per_s", "first_token_ms", "gap_ms_median", "gap_ms_p99", "sha256"]
VARIANTS = {"": "plain", "gs": "gpu sampling", "gs-nc": "gpu sampling, no prompt cache"}


def rows(record, first):
    """FIRST is the number written in the prompt of the first round: it differs in each pass."""
    path, _, variant = record["label"].partition("-")
    common = {"client": record["system"], "gpu": record["gpu"], "path": path, "variant": VARIANTS[variant],
              "model": record["model"], "date": record["date"], "load_s": "%.2f" % record["load"][0],
              "load_average": "%.1f" % record["load_average"] if "load_average" in record else "",
              "vram_mib": record["size_vram"] >> 20}
    for workload in ("chat", "document"):
        for i, r in enumerate(record[workload], 1):
            yield dict(common, workload=workload, round=i, prompt=first + i - 1, tokens=r["tokens"], sha256=r["sha256"][:16],
                       tokens_per_s="%.1f" % (r["tokens"] / r["eval_s"]),
                       first_token_ms="%.1f" % (1e3 * r["first_token_s"]),
                       gap_ms_median="%.2f" % r["gap_ms_median"], gap_ms_p99="%.2f" % r["gap_ms_p99"])
    for i, r in enumerate(record["parallel"], 1):
        yield dict(common, workload="parallel", round=i, prompt=first + i - 1,
                   tokens=r["tokens"], tokens_per_s="%.1f" % (r["tokens"] / r["wall_s"]))


def collect():
    records = []
    for name in sorted(glob.glob(os.path.join(HERE, "data", "raw", "*", "*.json"))):
        with open(name) as f:
            records.append((json.load(f), 5 * int(name.split(".")[-2]) - 4))  # as the scripts call bench.py
    if not records:
        return
    with open(RUNS, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        for r in records:
            w.writerows(rows(*r))


def read():
    with open(RUNS) as f:
        return list(csv.DictReader(f))


def value(runs, client, gpu, path, model, workload, field="tokens_per_s", variant="plain", first=1):
    """The median of the rounds from the given one, or of the only one; None if it was not measured."""
    found = [r for r in runs if (r["client"], r["gpu"], r["path"], r["model"], r["workload"], r["variant"]) == (
        client, gpu, path, model, workload, variant)]
    found = [r for r in found if int(r["round"]) >= first] or found
    return median(float(r[field]) for r in found) if found else None


def main():
    collect()
    runs = read()
    keys = []
    for r in runs:
        k = (r["model"], r["client"], r["gpu"], r["path"], r["variant"])
        if k not in keys:
            keys.append(k)
    print("| Model | Client | GPU | Path | Variant | Load, s | Chat, tok/s | min-max | First token, ms | Document, first token, ms "
          "| Four chats, tok/s |\n|" + " --- |" * 11)
    for model, client, gpu, path, variant in sorted(keys, key=lambda k: (float(k[0].split(":")[1][:-1]), k[2], k[1], k[3], k[4])):
        v = lambda *a, **b: value(runs, client, gpu, path, model, *a, variant=variant, **b)
        chat = [float(r["tokens_per_s"]) for r in runs if r["workload"] == "chat" and (
            r["model"], r["client"], r["gpu"], r["path"], r["variant"]) == (model, client, gpu, path, variant)]
        # The first chat after the start has no conversation to save: the others do.
        print("| %s | %s | %s | %s | %s | %.1f | %.1f | %.1f-%.1f | %.0f | %.0f | %.0f |" % (
            model, client, gpu, path, variant, v("chat", "load_s"), v("chat"), min(chat), max(chat),
            v("chat", "first_token_ms", first=2), v("document", "first_token_ms"), v("parallel")))

    native, seen = {}, {}
    for r in runs:
        if r["workload"] != "parallel" and r["path"] in ("native", "local", "ib", "eth", "lan", "remote"):
            k = (r["gpu"], r["model"], r["variant"], r["workload"], r["prompt"])
            (native if r["path"] == "native" else seen).setdefault(k, []).append((r["path"], r["client"], r["sha256"]))
    same = different = 0
    for k, found in sorted(seen.items()):
        known = {n[2] for n in native.get(k, [])}
        for f in found:
            same, different = same + (f[2] in known), different + (f[2] not in known)
            if f[2] not in known:
                print("differs from native:", k, f)
    print("texts equal to a native one: %d of %d" % (same, same + different))


if __name__ == "__main__":
    main()
