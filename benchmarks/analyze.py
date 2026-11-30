"""Verify the archived reports and regenerate summaries and English figures.

Run from any directory: python benchmarks/analyze.py [--check]
This reads recorded measurements; it never imports or times optical packages.
"""

import argparse
import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ENGINES = ("xposim_numpy", "xposim_torch", "srw_cpu", "srw_gpu", "wofry")
LABELS = {
    "xposim_numpy": "XPOSim / NumPy (CPU)",
    "xposim_torch": "XPOSim / PyTorch (CUDA)",
    "srw_cpu": "SRW (CPU)",
    "srw_gpu": "SRW (CUDA)",
    "wofry": "WOFRY (CPU)",
}
COLORS = {
    "xposim_numpy": "#2563a6", "xposim_torch": "#df7c24",
    "srw_cpu": "#657581", "srw_gpu": "#92529c", "wofry": "#289568",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(series):
    data, rows, provenance = {}, [], []
    for path in sorted((ROOT / series / "results/raw").glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        engine = report["engine"]
        script = ROOT / series / "scripts" / f"bench_{engine}.py"
        ast.parse(script.read_text(encoding="utf-8"))
        require(sha256(script) == report["script_sha256"], f"Source hash: {script}")
        if series == "single_lens":
            identity = {k: report[k] for k in ("physics", "protocol", "focus_m", "z_values_m")}
            config = report["protocol"]
            require(report["finished"], f"Unfinished report: {path}")
            require(len(report["rows"]) == 15, f"Grid count: {path}")
        else:
            identity = config = report["configuration"]
            require(report["complete"], f"Incomplete report: {path}")
            require(len(report["rows"]) == 5, f"Stack count: {path}")
            log = path.with_suffix(".log").read_text(encoding="utf-8")
            require("SUCCESS;" in log and "Traceback" not in log, f"Log: {path}")
            logged = [float(v) for v in re.findall(r"OK; median=([0-9.]+) s", log)]
            require(len(logged) == 5, f"Log measurement count: {path}")
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        require(digest == report["case_id"], f"Case identity: {path}")
        provenance.append({
            "report": str(path.relative_to(ROOT)), "report_sha256": sha256(path),
            "script": str(script.relative_to(ROOT)), "script_sha256": sha256(script),
            "matches_recorded_source": True,
        })
        for index, row in enumerate(report["rows"]):
            if series == "single_lens":
                planes = row.get("planes", [])
                passed = row.get("accuracy_passed", False)
                fields = ("field_l2_phase_aligned", "intensity_l2", "power_relative_error", "reference_window_error")
                lenslets = 1
            else:
                planes = row["accuracy"]["planes"]
                passed = row["accuracy"]["passed"]
                fields = ("field_l2", "intensity_l2", "power_error", "window_error")
                lenslets = row["lenslets"]
                require(lenslets == config["counts"][index], f"Lenslet count: {path}")
                require(row["nx"] == row["ny"] == 4096, f"Wavefront shape: {path}")
            if row["status"] == "ok":
                values = [s["total_s"] for s in row["samples"]]
                require(len(values) == config["repeats"], f"Repeat count: {path}")
                for name, value in (("median_s", np.median(values)), ("q25_s", np.quantile(values, .25)), ("q75_s", np.quantile(values, .75))):
                    require(math.isclose(row[name], value, rel_tol=1e-12, abs_tol=1e-12), f"{name}: {path}")
                for sample in row["samples"]:
                    require(math.isclose(sample["compute_s"] + sample["export_s"], sample["total_s"], abs_tol=1e-9), f"Stage timings: {path}")
                require(len(planes) == config["plane_count" if series == "single_lens" else "planes"], f"Plane count: {path}")
                quality = all(
                    max(p[k] for k in fields) < 1e-3
                    and min(np.atleast_1d(p["samples_per_fwhm"])) >= 8
                    for p in planes
                )
                require(bool(passed) == bool(quality), f"Accuracy flag: {path}")
                if series == "crl_stack":
                    require(passed, f"Stack accuracy: {path}")
                    require(abs(logged[index] - row["median_s"]) <= .000501, f"Log median: {path}")
            else:
                require(series == "single_lens" and engine == "wofry" and row["status"] == "unsupported", f"Unexpected failure: {path}")
            rows.append({
                "engine": engine, "lenslets": lenslets, "nx": row["nx"], "ny": row["ny"],
                "points": row["nx"] * row["ny"], "status": row["status"],
                "accuracy_passed": bool(passed), "dtype": row.get("dtype", ""),
                "median_s": row.get("median_s", ""), "q25_s": row.get("q25_s", ""),
                "q75_s": row.get("q75_s", ""),
            })
        if engine == "srw_gpu":
            proofs = [r["gpu_proof"] for r in report["rows"]] if series == "single_lens" else [report["gpu_proof"]]
            for proof in proofs:
                require(proof["calls"] > 0 and proof["errors"] == 0, f"GPU proof: {path}")
                require(all(proof["module_sha256"] == r["implementation"]["module_sha256"] for r in report["rows"]), f"GPU binary: {path}")
        data[engine] = report
    expected = set(ENGINES) if series == "single_lens" else set(ENGINES) - {"wofry"}
    require(set(data) == expected, f"Engine coverage: {series}")
    require(len({d["case_id"] for d in data.values()}) == 1, f"Mixed cases: {series}")
    return data, rows, provenance


def figures(first, second):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "svg.hashsalt": "XPOSim-benchmarks",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#334252", "axes.edgecolor": "#9ba6b2",
    })
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)

    def save(fig, name):
        fig.savefig(folder / f"{name}.png", dpi=220)
        svg = folder / f"{name}.svg"
        fig.savefig(svg, metadata={"Date": None})
        svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for engine in ENGINES:
        rr = [r for r in first[engine]["rows"] if r.get("accuracy_passed")]
        ax.plot([r["points"] for r in rr], [r["median_s"] for r in rr], "o-", color=COLORS[engine], label=LABELS[engine], ms=4, lw=1.6)
    ax.set(xscale="log", yscale="log", xlabel="Total transverse samples (Nx × Ny)", ylabel="Time for nine fields, s (lower is better)")
    ax.set_xticks([2**p for p in (14, 16, 18, 20, 22)], [f"$2^{{{p}}}$" for p in (14, 16, 18, 20, 22)])
    ax.grid(axis="y", which="major", alpha=.18)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("Single lens: native workflows", fontsize=13, fontweight="bold")
    fig.text(.11, .02, "i5-12450H · RTX 4060 Laptop GPU · Accuracy-qualified grids only", fontsize=8, color="#596776")
    fig.tight_layout(rect=(0, .05, 1, .95))
    save(fig, "single_lens")

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8))
    for ax, engines, color, title, limit, ticks in (
        (axes[0], ("xposim_numpy", "srw_cpu"), "#2563a6", "(a) CPU", 310, [0, 100, 200, 300]),
        (axes[1], ("xposim_torch", "srw_gpu"), "#df7c24", "(b) GPU", 6, [0, 2, 4, 6]),
    ):
        for j, engine in enumerate(engines):
            rr = second[engine]["rows"]
            x, y = np.array([r["lenslets"] for r in rr]), np.array([r["median_s"] for r in rr])
            errors = [y - np.array([r["q25_s"] for r in rr]), np.array([r["q75_s"] for r in rr]) - y]
            col = color if j == 0 else "#7c8895"
            ax.errorbar(x, y, yerr=errors, fmt="o-", color=col, lw=2.2 if j == 0 else 1.5, ms=4, capsize=2, elinewidth=.8)
            ax.text(51, y[-1], "XPOSim" if j == 0 else "SRW", va="center", fontsize=9, fontweight="bold" if j == 0 else "normal", color=col)
        ratio = second[engines[1]]["rows"][-1]["median_s"] / second[engines[0]]["rows"][-1]["median_s"]
        ax.set(xlim=(7, 65), ylim=(0, limit), xlabel="Lenslets per CRL", ylabel="Total time, s ↓")
        ax.set_xticks([10, 20, 30, 40, 50])
        ax.set_yticks(ticks)
        ax.grid(axis="y", color="#e5e9ee", lw=.7)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=30)
        ax.text(0, 1.055, f"XPOSim: {ratio:.2f}× faster at N = 50", transform=ax.transAxes, color=color, fontsize=8.5, fontweight="bold")
    fig.suptitle("Multi-lens CRL · 4096 × 4096 · three fields", x=.085, ha="left", fontsize=13, fontweight="bold", y=.99)
    fig.text(.085, .018, "Intel Core i5-12450H · NVIDIA RTX 4060 Laptop GPU · Lower is better", fontsize=8, color="#596776")
    fig.subplots_adjust(left=.085, right=.98, bottom=.2, top=.72, wspace=.34)
    save(fig, "crl_stack")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify raw reports and source hashes without writing files or plotting")
    args = parser.parse_args()
    results = [verify(name) for name in ("single_lens", "crl_stack")]
    raw = {str(p.relative_to(ROOT)): sha256(p) for folder in ("single_lens", "crl_stack") for p in sorted((ROOT / folder / "results/raw").iterdir())}
    manifest = {"raw_sha256": raw, "source_provenance": results[0][2] + results[1][2]}
    if args.check:
        require(json.loads((ROOT / "provenance.json").read_text(encoding="utf-8")) == manifest, "Archive differs from provenance.json")
    if not args.check:
        for name, (_, rows, _) in zip(("single_lens", "crl_stack"), results):
            with (ROOT / name / "results/summary.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        (ROOT / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        figures(results[0][0], results[1][0])
    print("Verified 9 reports, 9 exact source hashes, 4 logs, recorded timing statistics and GPU proofs.")


if __name__ == "__main__":
    main()
