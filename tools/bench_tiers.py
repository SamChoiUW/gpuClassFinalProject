#!/usr/bin/env python3
"""bench_tiers.py - run every tier through the same gate and the same timing protocol, and write the tables.

    python tools\\bench_tiers.py --pack PACK --engine starter\\build\\Release\\engine.exe --out bench\\t4 [--engine-t1 EXE]
                                [--iters 5] [--warmup 2] [--skip-slow] [--ncu]

Needs only Python with numpy (check.py), the engine and the pack. Writes OUT/results.json and OUT/results.md.
  tiers     T0..T4 on the dev set: check.py gate on debug (per layer) and dev (end to end), images/s, SM clock
  ablation  what each part of Tier 4 adds
  sweeps    batch size, T4 tile configuration
  val       Tier 3 and Tier 4 on the full val set
  per op    ms per op (events around each launch), Tier 3 and Tier 4
  --ncu     Nsight Compute metrics for one batch of 64, Tier 3 and Tier 4
--engine-t1: an engine built from the tier1 branch; this branch only has the starter's untiled im2col GEMM.
"""
import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
GFLOP = 3.63

NCU = {
    "ms": "gpu__time_duration.sum", "regs": "launch__registers_per_thread", "smem_B": "launch__shared_memory_size" ,
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed", "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "warps_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "bank_conflicts": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "gld_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "gld_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct", "dram_B": "dram__bytes.sum",
}


class Clock:
    """Samples the SM clock and power with nvidia-smi while a run is in progress."""
    def __enter__(self):
        self.rows = []
        try:
            self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,utilization.gpu", "--format=csv,noheader,nounits", "-lms", "100"],
                                      stdout=subprocess.PIPE, text=True)
        except OSError:
            self.p = None
            return self
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()
        return self

    def _read(self):
        for line in self.p.stdout:
            try:
                self.rows.append([float(x) for x in line.split(",")])
            except ValueError:
                pass

    def __exit__(self, *a):
        if self.p:
            self.p.terminate()
            self.t.join(2)

    def busy(self):
        r = [x for x in self.rows if x[2] >= 50]
        return (round(sum(x[0] for x in r) / len(r)), round(sum(x[1] for x in r) / len(r), 1)) if r else (None, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--engine-t1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--skip-slow", action="store_true", help="leave out T0 (about 2 minutes on a T4)")
    ap.add_argument("--ncu", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {"tiers": [], "ablation": [], "batch": [], "tile": [], "val": [], "ops": {}, "ncu": {}}

    def engine(tag, args, set_="dev", batch=64, exe=None, iters=None, warmup=None):
        out = os.path.join(a.out, tag)
        cmd = [exe or a.engine, "--pack", a.pack, "--set", set_, "--out", out, "--batch", str(batch),
               "--iters", str(iters or (max(a.iters, 40) if "igemm_t4" in args and set_ == "dev" else a.iters)), "--warmup", str(a.warmup if warmup is None else warmup)] + args
        with Clock() as c:
            r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"{' '.join(cmd)}\n{r.stdout}{r.stderr}")
        t = json.load(open(os.path.join(out, "timing.json")))
        R["device"] = t["device"]
        mhz, watts = c.busy()
        return {"tag": tag, "args": " ".join(args), "set": set_, "batch": batch, "images_per_s": t["images_per_s"], "median_ms": t["median_ms"],
                "iter_ms": t["iter_ms"], "precision": t["precision"], "sm_mhz": mhz, "watts": watts, "out": out}

    def gate(row, set_, layers=False):
        rep = os.path.join(row["out"], "check.json")
        cmd = [sys.executable, os.path.join(HERE, "check.py"), "--pack", a.pack, "--out", row["out"], "--set", set_, "--precision", row["precision"],
               "--json", rep] + (["--layers"] if layers else [])
        subprocess.run(cmd, capture_output=True, text=True)
        return json.load(open(rep))

    def measured(tag, label, args, **kw):
        dbg = engine(tag + "_debug", args + ["--dump"], set_="debug", batch=8, iters=1, warmup=0, exe=kw.get("exe"))
        g1 = gate(dbg, "debug", layers=True)
        row = engine(tag, args, **kw)
        g2 = gate(row, row["set"])
        row.update(label=label, gate="PASS" if g1["pass"] and g2["pass"] else "FAIL", layer_fail=g1["layers"]["failed"],
                   worst_layer=max(r["rel_err"] for r in g1["layers"]["rows"] if "rel_err" in r),
                   logit_err=g2["end_to_end"]["mean_abs_logit_err"], top1=g2["end_to_end"]["top1_err_pct"], top5=g2["end_to_end"]["top5_err_pct"],
                   agree=g2["end_to_end"]["top1_agreement"])
        print(f"{label:<58} {row['images_per_s']:>9.1f} images/s  {row['gate']}  {row['sm_mhz']} MHz", flush=True)
        return row

    T3, T4 = ["--precision", "fp32", "--conv", "igemm_t3"], ["--precision", "fp16", "--conv", "igemm_t4"]
    old = ["--starter-ops"]
    if not a.skip_slow:
        R["tiers"].append(measured("t0", "T0 direct convolution (starter)", ["--conv", "direct"] + old, iters=1, warmup=1))
    if a.engine_t1:
        R["tiers"].append(measured("t1", "T1 im2col + shared-memory GEMM", ["--conv", "im2col"], exe=a.engine_t1))
    R["tiers"].append(measured("t2", "T2 implicit GEMM", ["--conv", "igemm_t2"] + old))
    R["tiers"].append(measured("t3", "T3 register tiling", T3 + old))
    R["tiers"].append(measured("t4", "T4 tensor cores (fp16)", T4))

    R["ablation"] = [
        measured("ab_t3_ops", "T3 fp32 + fast ops", T3),
        measured("ab_t3_fp16", "T3 kernel on fp16 data, no tensor cores, starter ops", ["--precision", "fp16", "--conv", "igemm_t3"] + old),
        measured("ab_conv", "T4 convolutions, stem on T3, starter ops", T4 + old + ["--no-fold-stem"]),
        measured("ab_ops", "  + fast normalize, max pool, fc, top-5", T4 + ["--no-fold-stem"]),
        measured("ab_stem", "  + tensor-core stem reading uint8 (= T4)", T4),
    ]
    for b in (8, 16, 32, 64, 128, 250):
        R["batch"].append(engine(f"b{b}", T4, batch=b))
        print(f"batch {b:<4} {R['batch'][-1]['images_per_s']:>9.1f} images/s", flush=True)
    for c in range(4):
        R["tile"].append(engine(f"cfg{c}", T4 + ["--t4cfg", str(c), "--profile-ops", "5"]))
        R["tile"][-1]["ops"] = json.load(open(os.path.join(a.out, f"cfg{c}", "layers.json")))["ms"]
        print(f"tile cfg {c} {R['tile'][-1]['images_per_s']:>9.1f} images/s", flush=True)
    for name, args in (("T3 as submitted", T3 + old), ("T3 + fast ops", T3), ("T4", T4)):
        R["val"].append(measured("val_" + re.sub(r"\W+", "_", name), name + ", val set", args, set_="val"))
    for name, args in (("T3", T3 + old), ("T4", T4)):
        engine("ops_" + name, args + ["--profile-ops", "5"])
        R["ops"][name] = json.load(open(os.path.join(a.out, "ops_" + name, "layers.json")))["ms"]

    def save():
        json.dump(R, open(os.path.join(a.out, "results.json"), "w"), indent=1)
        write_md(R, os.path.join(a.out, "results.md"))

    save()                                                     # before ncu, which may be missing
    if a.ncu:
        ops = list(R["ops"]["T4"])
        ncu = "ncu.bat" if os.name == "nt" else "ncu"
        for name, args, skip in (("T3", T3 + old, []), ("T4", T4, ["normalize"])):
            cmd = [ncu, "--metrics", ",".join(NCU.values()), "--csv", "--print-units", "base", "-c", str(len(ops) - len(skip)), a.engine, "--pack", a.pack,
                   "--set", "dev", "--out", os.path.join(a.out, "ncu_" + name), "--batch", "64", "--iters", "1"] + args
            try:
                r = subprocess.run(cmd, capture_output=True, text=True)
            except OSError:
                print("ncu is not on the PATH; skipped")
                break
            open(os.path.join(a.out, f"ncu_{name}.csv"), "w").write(r.stdout + r.stderr)
            start = r.stdout.find('"ID"')
            if start < 0:
                print(f"ncu {name}: no table in the output, see ncu_{name}.csv")
                continue
            rows = {}
            for d in csv.DictReader(io.StringIO(r.stdout[start:])):
                if d.get("Metric Name"):
                    rows.setdefault(int(d["ID"]), {"kernel": d["Kernel Name"].split("(")[0]})[d["Metric Name"]] = d["Metric Value"]
            names = [o for o in ops if o not in skip]
            R["ncu"][name] = []
            for i, row in sorted(rows.items()):
                e = {"op": names[i], "kernel": row["kernel"]}
                for k, metric in NCU.items():
                    try:
                        e[k] = float(row[metric].replace(",", ""))
                    except (KeyError, ValueError):
                        e[k] = None
                if e["ms"]:
                    e["ms"] /= 1e6                             # ns
                R["ncu"][name].append(e)

    save()
    print("wrote", os.path.join(a.out, "results.md"))


def write_md(R, path):
    L = [f"# Tier benchmarks on {R['device']}", "", "Compute only, median of the timed passes. Gate = per-layer check on debug and end-to-end check on the listed set.", ""]

    def table(title, rows, base=None):
        L.extend([f"## {title}", "", "| run | images/s | vs first | median ms | SM MHz | W | gate | worst layer err | mean logit err | top-1 / top-5 err % |",
                  "|---|---|---|---|---|---|---|---|---|---|"])
        for r in rows:
            L.append(f"| {r['label']} | {r['images_per_s']:,.1f} | {r['images_per_s'] / (base or rows[0]['images_per_s']):.2f}x | {r['median_ms']:.2f} | {r['sm_mhz']} | {r['watts']} "
                     f"| {r['gate']}{' (' + ', '.join(r['layer_fail']) + ')' if r['layer_fail'] else ''} | {r['worst_layer']:.2e} | {r['logit_err']:.2e} | {r['top1']:.2f} / {r['top5']:.2f} |")
        L.append("")
    table("Tiers, dev set, batch 64", R["tiers"])
    table("What each part adds, dev set, batch 64", R["ablation"])
    table("Full val set (3,925 images), batch 64", R["val"])
    L.extend(["## Batch size, T4, dev set", "", "| batch | images/s |", "|---|---|"] + [f"| {r['batch']} | {r['images_per_s']:,.1f} |" for r in R["batch"]] + [""])
    L.extend(["## T4 tile configuration, ms per op, dev set, batch 64", "", "Cfg = warp columns WN, channel groups per step G: 0 = (1,1), 1 = (1,2), 2 = (2,1), 3 = (2,2).", "",
              "| op | " + " | ".join(f"cfg {i}" for i in range(4)) + " |", "|---|---|---|---|---|",
              "| images/s | " + " | ".join(f"{r['images_per_s']:,.1f}" for r in R["tile"]) + " |"])
    L.extend([f"| {op} | " + " | ".join(f"{r['ops'][op]:.3f}" for r in R["tile"]) + " |" for op in R["tile"][0]["ops"]] + [""])
    t3, t4 = R["ops"]["T3"], R["ops"]["T4"]
    L.extend(["## Time per op, dev set (500 images), batch 64", "", "| op | T3 ms | T4 ms | speedup | share of T4 pass |", "|---|---|---|---|---|"])
    tot3, tot4 = sum(t3.values()), sum(t4.values())
    for op in t4:
        L.append(f"| {op} | {t3[op]:.3f} | {t4[op]:.3f} | {t3[op] / t4[op]:.1f}x | {100 * t4[op] / tot4:.1f}% |" if t4[op] > 0.02 or op != "normalize"
                 else f"| {op} | {t3[op]:.3f} | in the stem | | |")
    L.extend([f"| **total** | {tot3:.2f} | {tot4:.2f} | {tot3 / tot4:.1f}x | |", ""])
    for name, rows in R["ncu"].items():
        L.extend([f"## Nsight Compute, {name}, one batch of 64", "",
                  "| op | ms | regs | SM % | DRAM % | warps active % | bank conflicts | sectors / load | L2 hit % | DRAM MB |", "|---|---|---|---|---|---|---|---|---|---|"])
        f = lambda v, s: "-" if v is None else format(v, s)  # noqa: E731
        for r in rows:
            spr = r["gld_sectors"] / r["gld_requests"] if r["gld_requests"] else None
            L.append(f"| {r['op']} | {f(r['ms'], '.3f')} | {f(r['regs'], '.0f')} | {f(r['sm_pct'], '.1f')} | {f(r['dram_pct'], '.1f')} | {f(r['warps_pct'], '.1f')} "
                     f"| {f(r['bank_conflicts'], ',.0f')} | {f(spr, '.2f')} | {f(r['l2_hit_pct'], '.1f')} | {f(r['dram_B'] / 1e6 if r['dram_B'] is not None else None, '.1f')} |")
        L.append("")
    open(path, "w").write("\n".join(L))


if __name__ == "__main__":
    main()
