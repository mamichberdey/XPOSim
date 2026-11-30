"""Build the untimed cuFFT diagnostic expected by the archived first series."""

import argparse
import ast
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "src/SRW-cuda-benchmark")
    args = parser.parse_args()
    script = Path(__file__).resolve().parents[1] / "crl_stack/scripts/bench_srw_gpu.py"
    tree = ast.parse(script.read_text(encoding="utf-8"))
    source = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "C_PROBE" for target in node.targets))
    compiler = shutil.which("cc") or shutil.which("gcc")
    if not compiler:
        raise SystemExit("Install a system C compiler (for example, build-essential on Ubuntu/WSL).")
    folder = args.output_dir.expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    c_file = folder / "probe_cufft.c"
    library = folder / "libsrw_cufft_probe.so"
    c_file.write_text(source, encoding="utf-8")
    subprocess.run([compiler, "-shared", "-fPIC", "-O2", str(c_file), "-o", str(library), "-ldl"], check=True)
    print(f"Created {library}")
    print("The first-series SRW GPU runner discovers ~/src/SRW-cuda-*/libsrw_cufft_probe.so.")
    print("Do not preload this library in the timed benchmark process.")


if __name__ == "__main__":
    main()
