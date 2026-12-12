"""Check that the site's browser Pareto computation matches this repo's Python engine.

Usage:
    python data_prep/parity_check.py <site repo dir>

Loads the site's data files (data/hwnas-cifar10.js, data/urop-cifar10.js), builds several
subsets (random rows, constrained rows, rows with missing values, rows with many ties),
computes the Pareto set with analysis_engine.compute_pareto_frontier, then runs the same
cases through the site's DASH_CORE in node and compares index sets exactly.
Exit code 0 when every case matches.
"""
import json
import os
import random
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis_engine import compute_pareto_frontier  # noqa: E402


def load_js_global(path):
    txt = open(path, encoding="utf-8").read()
    start = txt.index("=", txt.index("window.")) + 1
    return json.loads(txt[start:].strip().rstrip(";"))


def py_pareto(idx, cols, xk, xb, yk, yb):
    df = pd.DataFrame({"i": idx, xk: [cols[xk][i] for i in idx], yk: [cols[yk][i] for i in idx]})
    d = {"max": "maximize", "min": "minimize"}
    out = compute_pareto_frontier(df, [xk, yk], [d[xb], d[yb]])
    return sorted(int(v) for v in out.loc[out["is_pareto"], "i"])


def main():
    site = sys.argv[1]
    hw = load_js_global(os.path.join(site, "data", "hwnas-cifar10.js"))
    ur = load_js_global(os.path.join(site, "data", "urop-cifar10.js"))
    cols = hw["cols"]
    n = len(hw["arch"])
    conn = [i for i in range(n) if hw["connected"][i]]
    rng = random.Random(20261212)

    cases = []
    cases.append(("random 600 connected, fpga vs acc", rng.sample(conn, 600), "fpga_latency", "min", "acc", "max"))
    cons = [i for i in conn if cols["fpga_latency"][i] <= 3.0 and cols["acc"][i] >= 85]
    cons = sorted(rng.sample(cons, min(600, len(cons))))
    cases.append((f"constrained fpga<=3 acc>=85 ({len(cons)} rows), edgegpu vs acc", cons, "edgegpu_latency", "min", "acc", "max"))
    cases.append(("random 600 all rows incl. missing, edgetpu vs acc", rng.sample(range(n), 600), "edgetpu_latency", "min", "acc", "max"))
    cases.append(("random 600 connected, eyeriss latency vs energy (ties)", rng.sample(conn, 600), "eyeriss_latency", "min", "eyeriss_energy", "min"))
    cases.append(("random 600 incl. disconnected, raspi4 vs acc", rng.sample(range(n), 600), "raspi4_latency", "min", "acc", "max"))
    cases.append((f"all {len(conn)} connected, fpga vs acc", conn, "fpga_latency", "min", "acc", "max"))

    ucols = {k: [r.get(k) for r in ur["rows"]] for k in ["acc", "slice_reduction", "pin_reduction"]}
    uidx = list(range(len(ur["rows"])))

    payload = []
    for name, idx, xk, xb, yk, yb in cases:
        payload.append({"name": name, "data": "hwnas", "idx": idx, "x": xk, "xb": xb, "y": yk, "yb": yb,
                        "expected": py_pareto(idx, cols, xk, xb, yk, yb)})
    payload.append({"name": "UROP 38, slice_reduction vs acc", "data": "urop", "idx": uidx,
                    "x": "slice_reduction", "xb": "max", "y": "acc", "yb": "max",
                    "expected": py_pareto(uidx, ucols, "slice_reduction", "max", "acc", "max"),
                    "cols": ucols})

    node_src = r"""
const fs = require('fs'), vm = require('vm');
const site = process.argv[1], cases = JSON.parse(fs.readFileSync(0, 'utf8'));
const ctx = {window: {}, console}; ctx.globalThis = ctx; vm.createContext(ctx);
for (const f of ['data/hwnas-cifar10.js', 'dashboard.js']) {
  try { vm.runInContext(fs.readFileSync(site + '/' + f, 'utf8'), ctx); } catch (e) { if (f === 'data/hwnas-cifar10.js') throw e; }
}
const core = ctx.window.DASH_CORE || ctx.DASH_CORE;
if (!core) { console.log(JSON.stringify({error: 'DASH_CORE not found'})); process.exit(2); }
const out = cases.map(c => {
  const cols = c.data === 'urop' ? c.cols : ctx.window.HWNAS_CIFAR10.cols;
  const got = Array.from(core.pareto(c.idx, cols, c.x, c.xb, c.y, c.yb)).map(Number).sort((a, b) => a - b);
  return {name: c.name, got};
});
console.log(JSON.stringify(out));
"""
    res = subprocess.run(["node", "-e", node_src, site], input=json.dumps(payload),
                         capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        print(res.stdout, res.stderr)
        sys.exit(2)
    got = {g["name"]: g["got"] for g in json.loads(res.stdout.strip().splitlines()[-1])}
    ok = True
    for c in payload:
        g = got.get(c["name"])
        same = g == c["expected"]
        ok &= same
        print(f"{'OK ' if same else 'DIFF'} {c['name']}: python {len(c['expected'])} / browser {len(g) if g is not None else None}")
        if not same:
            print("  only python:", sorted(set(c["expected"]) - set(g or []))[:10])
            print("  only browser:", sorted(set(g or []) - set(c["expected"]))[:10])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
