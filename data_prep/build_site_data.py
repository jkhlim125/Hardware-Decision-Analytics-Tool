"""Build compact dashboard data files from HW-NAS-Bench, NASLib NB201 accuracy, and UROP1100 runs.

Usage:
    python -I build_site_data.py <hw-nas-bench dir> <urop parsed json> <out dir>

Outputs (each also as a .js file that sets a window global, for docs/data/):
    hwnas_cifar10.json  columnar table for the 15,625 NAS-Bench-201 cells on CIFAR-10
    urop_cifar10.json   UROP1100 LUT-network sweep runs (completed runs only; incomplete listed in meta)
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safe_load import load  # noqa: E402

OPS = ["none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3"]
# edge order inside arch_str: (1<-0) | (2<-0) (2<-1) | (3<-0) (3<-1) (3<-2)
EDGES = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_arch(arch_str):
    """'|op~0|+|op~0|op~1|+|op~0|op~1|op~2|' -> list of 6 op names in EDGES order."""
    ops = []
    for node in arch_str.strip("|").split("|+|"):
        for tok in node.strip("|").split("|"):
            name, src = tok.split("~")
            ops.append(name)
    assert len(ops) == 6, arch_str
    return ops


def output_connected(ops):
    """True if the cell output (node 3) is reachable from the input (node 0) through non-'none' edges."""
    reach = {0}
    for (src, dst), op in zip(EDGES, ops):
        if op != "none" and src in reach:
            reach.add(dst)
    return 3 in reach


def r(x, nd):
    return None if x is None else round(float(x), nd)


METRICS_HW = [
    # key, label, unit, better, kind, source field, decimals
    ("acc", "CIFAR-10 test accuracy", "%", "max", "trained", "nb201 cifar10 eval_acc1es (200 epochs, single run in NASLib file)", 2),
    ("params", "Parameters", "M", "min", "computed", "nb201 cifar10 params", 4),
    ("flops", "FLOPs", "MFLOPs", "min", "computed", "nb201 cifar10 flop", 2),
    ("edgegpu_latency", "Edge GPU latency", "ms", "min", "measured", "HW-NAS-Bench edgegpu_latency (TensorRT)", 3),
    ("edgegpu_energy", "Edge GPU energy", "mJ", "min", "measured", "HW-NAS-Bench edgegpu_energy", 3),
    ("raspi4_latency", "Raspberry Pi 4 latency", "ms", "min", "measured", "HW-NAS-Bench raspi4_latency (TensorFlow Lite)", 3),
    ("edgetpu_latency", "Edge TPU latency", "ms", "min", "measured", "HW-NAS-Bench edgetpu_latency; -1 in source stored as null", 3),
    ("pixel3_latency", "Pixel 3 latency", "ms", "min", "measured", "HW-NAS-Bench pixel3_latency (TensorFlow Lite)", 3),
    ("eyeriss_latency", "ASIC (Eyeriss) latency", "ms", "min", "estimated", "HW-NAS-Bench eyeriss_latency (Accelergy+Timeloop / DNN-Chip Predictor mean)", 3),
    ("eyeriss_energy", "ASIC (Eyeriss) energy", "mJ", "min", "estimated", "HW-NAS-Bench eyeriss_energy", 3),
    ("fpga_latency", "FPGA (ZC706) latency", "ms", "min", "estimated", "HW-NAS-Bench fpga_latency (Vivado HLS)", 3),
    ("fpga_energy", "FPGA (ZC706) energy", "mJ", "min", "estimated", "HW-NAS-Bench fpga_energy", 3),
]

DEVICES = [
    {"key": "edgegpu", "label": "Edge GPU", "latency": "edgegpu_latency", "energy": "edgegpu_energy", "kind": "measured"},
    {"key": "raspi4", "label": "Raspberry Pi 4", "latency": "raspi4_latency", "energy": None, "kind": "measured"},
    {"key": "edgetpu", "label": "Edge TPU", "latency": "edgetpu_latency", "energy": None, "kind": "measured"},
    {"key": "pixel3", "label": "Pixel 3", "latency": "pixel3_latency", "energy": None, "kind": "measured"},
    {"key": "eyeriss", "label": "ASIC (Eyeriss)", "latency": "eyeriss_latency", "energy": "eyeriss_energy", "kind": "estimated"},
    {"key": "fpga", "label": "FPGA (ZC706)", "latency": "fpga_latency", "energy": "fpga_energy", "kind": "estimated"},
]


def build_hwnas(hw_dir):
    hw_path = os.path.join(hw_dir, "HW-NAS-Bench-v1_0.pickle")
    acc_path = os.path.join(hw_dir, "nb201_all.pickle")
    hw = load(hw_path)["nasbench201"]["cifar10"]
    nb = load(acc_path)
    cfg = hw["config"]
    n = len(cfg)
    assert n == 15625

    cols = {m[0]: [] for m in METRICS_HW}
    arch_codes, connected = [], []
    for i in range(n):
        a = cfg[i]["arch_str"]
        blk = nb[a]["cifar10"]  # join by arch string, never by position
        ops = parse_arch(a)
        arch_codes.append("".join(str(OPS.index(o)) for o in ops))
        connected.append(output_connected(ops))
        cols["acc"].append(r(blk["eval_acc1es"], 2))
        cols["params"].append(r(blk["params"], 4))
        cols["flops"].append(r(blk["flop"], 2))
        for key, *_rest in METRICS_HW[3:]:
            v = float(hw[key][i])
            if key == "edgetpu_latency" and v < 0:
                v = None
            cols[key].append(r(v, _rest[-1]))

    meta = {
        "dataset": "NAS-Bench-201 cells on CIFAR-10 with HW-NAS-Bench hardware cost",
        "n": n,
        "ops": OPS,
        "edges": EDGES,
        "arch_code": "6 digits, one op index per edge in 'edges' order",
        "metrics": [
            {"key": k, "label": lab, "unit": u, "better": b, "kind": kind, "source": src}
            for k, lab, u, b, kind, src, _ in METRICS_HW
        ],
        "devices": DEVICES,
        "flags": {
            "disconnected": "cell output unreachable from input through non-'none' edges; accuracy is at chance and edge-device latency is near zero",
            "edgetpu_missing": "edgetpu_latency was -1 in HW-NAS-Bench",
        },
        "sources": [
            {"file": "HW-NAS-Bench-v1_0.pickle", "sha256": sha256(hw_path),
             "url": "https://github.com/RICE-EIC/HW-NAS-Bench", "license": "MIT",
             "cite": "Li et al., HW-NAS-Bench: Hardware-Aware Neural Architecture Search Benchmark, ICLR 2021"},
            {"file": "nb201_all.pickle", "sha256": sha256(acc_path),
             "url": "https://github.com/automl/NASLib (naslib/data/nb201_all.pickle)", "license": "Apache-2.0 (NASLib); NAS-Bench-201 data MIT",
             "cite": "Dong & Yang, NAS-Bench-201: Extending the Scope of Reproducible NAS, ICLR 2020"},
        ],
    }
    return {"meta": meta, "arch": arch_codes, "connected": connected, "cols": cols}


def build_urop(path):
    d = json.load(open(path))
    rows, incomplete = [], []
    for e in d["experiments"]:
        cfg = e["configuration"]
        rec = {"source_log": e["source_log"], "lines": [e["start_line"], e["end_line"]],
               "pack_ratio": cfg["pack_ratio"], "global_sparsity": cfg["global_sparsity"]}
        mta = e.get("max_test_accuracy")
        if not mta:
            incomplete.append({**rec, "epochs_logged": len(e["epochs"])})
            continue
        s = e.get("final_summary_physics_aware") or {}
        rows.append({
            **rec,
            "acc": mta["max_test_accuracy_percent"],
            "slice_reduction": s.get("slice_reduction_percent"),
            "pin_reduction": s.get("pin_reduction_rate_percent"),
            "slices_used": s.get("total_slices_used"),
            "sub_luts": s.get("total_sub_luts"),
            "dead_rate": s.get("total_dead_rate_percent"),
            "avg_fanin": s.get("avg_fanin_per_lut"),
            "failed_packs": s.get("failed_packs_pairs"),
            "acc_curve": [r(x, 2) for x in e["test_accuracies_percent"]],
            "curve_epochs": e["test_accuracy_epochs"],
        })
    meta = {
        "dataset": "UROP1100 LUT-network sweep on CIFAR-10 (seed 1)",
        "n": len(rows),
        "metrics": [
            {"key": "acc", "label": "Best test accuracy", "unit": "%", "better": "max", "kind": "trained", "source": "max_test_accuracy_percent"},
            {"key": "slice_reduction", "label": "Slice reduction", "unit": "%", "better": "max", "kind": "model-computed", "source": "train_resv2.py packing model, not FPGA synthesis"},
            {"key": "pin_reduction", "label": "Pin reduction", "unit": "%", "better": "max", "kind": "model-computed", "source": "train_resv2.py, not FPGA synthesis"},
            {"key": "slices_used", "label": "Slices used", "unit": "", "better": "min", "kind": "model-computed", "source": "total_slices_used"},
            {"key": "dead_rate", "label": "Dead LUT rate", "unit": "%", "better": "min", "kind": "model-computed", "source": "total_dead_rate_percent"},
            {"key": "avg_fanin", "label": "Average fan-in per LUT", "unit": "", "better": "min", "kind": "model-computed", "source": "avg_fanin_per_lut"},
        ],
        "incomplete_runs": incomplete,
        "sources": [{"file": os.path.basename(path), "sha256": sha256(path)}],
    }
    return {"meta": meta, "rows": rows}


def main():
    hw_dir, urop_path, out_dir = sys.argv[1:4]
    os.makedirs(out_dir, exist_ok=True)
    hwd = build_hwnas(hw_dir)
    ud = build_urop(urop_path)
    js = [("hwnas-cifar10.js", "HWNAS_CIFAR10", "NAS-Bench-201 cells on CIFAR-10 with HW-NAS-Bench hardware cost. Built by build_site_data.py; see meta.sources."),
          ("urop-cifar10.js", "UROP_CIFAR10", "UROP1100 LUT-network sweep, completed runs. Built by build_site_data.py.")]
    for (name, obj), (js_name, var, comment) in zip([("hwnas_cifar10.json", hwd), ("urop_cifar10.json", ud)], js):
        p = os.path.join(out_dir, name)
        body = json.dumps(obj, separators=(",", ":"))
        with open(p, "w") as f:
            f.write(body)
        with open(os.path.join(out_dir, js_name), "w") as f:
            f.write(f"// {comment}\nwindow.{var}={body};\n")
        print(name, os.path.getsize(p), "bytes;", js_name)
    print("hwnas disconnected:", sum(not c for c in hwd["connected"]),
          "edgetpu missing:", sum(v is None for v in hwd["cols"]["edgetpu_latency"]))
    print("urop complete:", len(ud["rows"]), "incomplete:", len(ud["meta"]["incomplete_runs"]))


if __name__ == "__main__":
    main()
