#!/usr/bin/env python3
r"""layer_summary.py - turn the engine's layer_times.csv (written by --layer-times) into per-shape-class tables.

    python tools\layer_summary.py out\m\dev_direct\layer_times.csv

Prints two markdown tables: the convolution shape classes (time, share of the pass, FLOP share, GFLOP/s) and the
non-convolution ops. Times are CUDA-event milliseconds summed over every batch of one pass of the set.
"""
import csv
import sys
from collections import OrderedDict


def main(path):
    rows = list(csv.DictReader(open(path)))
    images = int(rows[0]["images"])
    batch = int(rows[0]["batch"])
    total_ms = sum(float(r["ms"]) for r in rows)

    classes = OrderedDict()
    others = []
    for r in rows:
        ms = float(r["ms"])
        if r["type"] == "conv":
            k, s, cin, cout, oh, ow = (int(r[x]) for x in ("k", "stride", "cin", "cout", "out_h", "out_w"))
            label = f"{k}x{k} s{s}, {cin} to {cout} ({oh}x{ow} out)"
            flop = 2.0 * images * oh * ow * cout * k * k * cin
            c = classes.setdefault(label, dict(n=0, ms=0.0, flop=0.0, names=[]))
            c["n"] += 1
            c["ms"] += ms
            c["flop"] += flop
            c["names"].append(r["name"])
        else:
            others.append((r["name"], r["type"], ms))

    conv_flop = sum(c["flop"] for c in classes.values())
    conv_ms = sum(c["ms"] for c in classes.values())
    print(f"Pass: {images} images, batch {batch}, total {total_ms:.2f} ms ({images / (total_ms / 1000):.1f} images/s with per-op events)\n")
    print("| Shape class | Count | Total ms | ms per conv | Share of pass | FLOP share (convs) | GFLOP/s |")
    print("| :---- | :---- | :---- | :---- | :---- | :---- | :---- |")
    for label, c in classes.items():
        print(f"| {label} | {c['n']} | {c['ms']:.2f} | {c['ms'] / c['n']:.2f} | {100 * c['ms'] / total_ms:.1f}% | "
              f"{100 * c['flop'] / conv_flop:.1f}% | {c['flop'] / c['ms'] / 1e6:.0f} |")
    print(f"| **All convolutions** | {sum(c['n'] for c in classes.values())} | {conv_ms:.2f} | | {100 * conv_ms / total_ms:.1f}% | 100% | "
          f"{conv_flop / conv_ms / 1e6:.0f} |\n")
    print("| Other op | Type | ms | Share of pass |")
    print("| :---- | :---- | :---- | :---- |")
    for name, typ, ms in others:
        print(f"| {name} | {typ} | {ms:.3f} | {100 * ms / total_ms:.2f}% |")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
