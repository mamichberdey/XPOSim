import os

THREADS = min(8, os.cpu_count() or 1)
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = str(THREADS)

import copy
import gc
import hashlib
import json
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from time import perf_counter

print("Process started; importing NumPy...", flush=True)
import numpy as np
print("NumPy ready.", flush=True)

ENGINE = "srw_cpu"
ROOT = Path(__file__).resolve().parent
SIZE = 4096
COUNTS = (10, 20, 30, 40, 50)
WARMUPS, REPEATS = 1, 3

P = dict(
    wavelength=1e-10, delta=3.35e-6, beta=3.7e-8,
    R=6.25e-6, A=50e-6, d=2e-6,
    window=65.536e-6, w=8e-6, z0=15.,
    x0=.31e-6, y0=-.23e-6, tx=1.2e-6, ty=-.8e-6,
)
K = 2 * np.pi / P["wavelength"]
PERIOD = P["d"] + P["A"] ** 2 / (4 * P["R"])


def reference(count, distance=0.):
    a = 1 / P["w"] ** 2 - 1j * K / (2 * P["z0"])
    bx = 2 * P["x0"] / P["w"] ** 2 + 1j * K * P["tx"]
    by = 2 * P["y0"] / P["w"] ** 2 + 1j * K * P["ty"]
    amp = complex(np.exp(
        -(P["x0"] ** 2 + P["y0"] ** 2) / P["w"] ** 2
    ))

    def drift(z):
        nonlocal a, bx, by, amp
        den = 1 + 2j * z * a / K
        amp *= np.exp(
            1j * z * (bx * bx + by * by) / (2 * K * den)
        ) / den
        a, bx, by = a / den, bx / den, by / den

    drift(PERIOD / 2)
    for i in range(count):
        a += K * (P["beta"] + 1j * P["delta"]) / P["R"]
        amp *= np.exp(
            -K * (P["beta"] + 1j * P["delta"]) * P["d"]
        )
        if i + 1 < count:
            drift(PERIOD)
    drift(PERIOD / 2)
    if distance:
        drift(distance)
    return a, bx, by, amp


def observation_planes(count):
    a = reference(count)[0]
    focus = float(K * a.imag / (2 * abs(a) ** 2))
    zr = float(K / (2 * reference(count, focus)[0].real))
    return focus, focus + np.array([-.5, 0., .5]) * zr


def inputs(size):
    axis = (np.arange(size) - (size - 1) / 2) * P["window"] / size
    x, y = axis[None, :], axis[:, None]
    field = np.exp(
        -((x - P["x0"]) ** 2 + (y - P["y0"]) ** 2) / P["w"] ** 2
        + 1j * K * (
            (x * x + y * y) / (2 * P["z0"])
            + P["tx"] * x + P["ty"] * y
        )
    )
    return axis, axis.copy(), field


def validate(out, n, zs):
    fields, xx, yy = out
    rows = []
    for j, z in enumerate(zs):
        x = xx if xx.ndim == 1 else xx[j]
        y = yy if yy.ndim == 1 else yy[j]
        a, bx, by, c = reference(n, float(z))
        ref = c * np.exp(
            -a * (x[None, :] ** 2 + y[:, None] ** 2)
            + bx * x[None, :] + by * y[:, None]
        )
        e = fields[j]
        if e.shape != ref.shape or not np.isfinite(e).all():
            raise RuntimeError("Invalid/non-finite field")
        phase = np.angle(np.vdot(ref, e))
        ee = float(
            np.linalg.norm(e * np.exp(-1j * phase) - ref)
            / np.linalg.norm(ref)
        )
        ii, jj = abs(e) ** 2, abs(ref) ** 2
        ei = float(np.linalg.norm(ii - jj) / np.linalg.norm(jj))
        dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
        flux = float(
            abs(c) ** 2
            * np.exp((bx.real ** 2 + by.real ** 2) / (2 * a.real))
            * np.pi / (2 * a.real)
        )
        ep = float(abs(ii.sum() * dx * dy / flux - 1))
        ew = float(abs(jj.sum() * dx * dy / flux - 1))
        samples = float(np.sqrt(2 * np.log(2) / a.real) / max(dx, dy))
        rows.append(dict(
            z_m=float(z), field_l2=ee, intensity_l2=ei,
            power_error=ep, window_error=ew,
            samples_per_fwhm=samples,
            x_range_m=[float(x[0]), float(x[-1])],
            y_range_m=[float(y[0]), float(y[-1])],
        ))
    ok = all(
        max(r["field_l2"], r["intensity_l2"],
            r["power_error"], r["window_error"]) < 1e-3
        and r["samples_per_fwhm"] >= 8
        for r in rows
    )
    return dict(passed=bool(ok), planes=rows)


def prepare(n, zs):
    from srwpy import srwlib as s

    x, y, incident = inputs(SIZE)
    wave = s.SRWLWfr()
    wave.allocate(1, SIZE, SIZE, _typeE="f")
    energy = 1.2398419843320026e-6 / P["wavelength"]
    wave.mesh.eStart = wave.mesh.eFin = energy
    wave.mesh.xStart, wave.mesh.xFin = float(x[0]), float(x[-1])
    wave.mesh.yStart, wave.mesh.yFin = float(y[0]), float(y[-1])
    wave.Rx = wave.Ry = P["z0"]
    wave.unitElFld = 0
    np.frombuffer(wave.arEx, np.float32).view(np.complex64)[:] = (
        incident.ravel()
    )
    map_size = min(SIZE, 2048)
    lens = s.srwl_opt_setup_CRL(
        _foc_plane=3, _delta=P["delta"],
        _atten_len=1 / (2 * K * P["beta"]),
        _shape=1, _apert_h=P["A"], _apert_v=P["A"],
        _r_min=P["R"], _n=1, _wall_thick=P["d"],
        _xc=0., _yc=0., _e_start=energy, _e_fin=energy,
        _nx=map_size, _ny=map_size,
    )
    optics = [s.SRWLOptD(PERIOD / 2)]
    for i in range(n):
        optics.append(lens)
        if i + 1 < n:
            optics.append(s.SRWLOptD(PERIOD))
    optics.append(s.SRWLOptD(PERIOD / 2))
    pars = [0, 0, 1., 1, 0, 1., 1., 1., 1., 0, 0., 0.]
    line = s.SRWLOptC(optics, [pars.copy() for _ in optics])
    scans = [
        s.SRWLOptC([s.SRWLOptD(float(dz))], [pars.copy()])
        for dz in np.diff(np.r_[0., zs])
    ]

    def calculate():
        work = copy.deepcopy(wave)
        s.srwl.PropagElecField(work, line, None, 0)
        outputs = []
        for scan in scans:
            s.srwl.PropagElecField(work, scan, None, 0)
            m = work.mesh
            if (m.nx, m.ny) != (SIZE, SIZE):
                raise RuntimeError("SRW changed sample counts")
            field = (
                np.frombuffer(work.arEx, np.float32)
                .view(np.complex64).copy().reshape(m.ny, m.nx)
            )
            outputs.append(
                (field, (m.xStart, m.xFin, m.yStart, m.yFin))
            )
        return outputs

    def sync(native=None):
        pass

    def export(native):
        return (
            np.stack([field for field, _ in native]),
            np.array([
                np.linspace(m[0], m[1], SIZE) for _, m in native
            ]),
            np.array([
                np.linspace(m[2], m[3], SIZE) for _, m in native
            ]),
        )

    module = Path(s.srwl.__file__).resolve()
    meta = dict(
        api="srwl_opt_setup_CRL(_n=1) + SRWLOptD + PropagElecField",
        version=version("srwpy"), device="CPU",
        module_sha256=hashlib.sha256(module.read_bytes()).hexdigest(),
        lenslet_count=n, lenslets_per_native_object=1,
        internal_propagation=True, semi_analytical_phase=True,
        transmission_mesh=[map_size, map_size],
        allocated_polarizations=["Ex", "Ey (zero)"],
    )
    return calculate, sync, export, meta


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = ROOT / f"bench2_{ENGINE}_{stamp}.json"
    log = target.with_suffix(".log").open(
        "w", encoding="utf-8", buffering=1
    )

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")

    config = dict(
        protocol="native-multilens-three-fields-v3",
        physics=P, size=SIZE, counts=list(COUNTS),
        warmups=WARMUPS, repeats=REPEATS, threads=THREADS, planes=3,
    )
    result = dict(
        engine=ENGINE, configuration=config, rows=[], complete=False,
        case_id=hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest()[:16],
        script_sha256=hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
    )

    def save():
        tmp = target.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(result, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        tmp.replace(target)

    save()
    say(f"{ENGINE}; output: {target}")
    try:
        if os.environ.get("LD_PRELOAD"):
            raise RuntimeError("Remove LD_PRELOAD before timing")

        packages = {}
        for name in ("XPOSim", "numpy", "torch", "srwpy"):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                pass
        cpu = platform.processor()
        if Path("/proc/cpuinfo").exists():
            cpu = next(
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            )
        result["environment"] = dict(
            python=sys.version, platform=platform.platform(),
            cpu=cpu, packages=packages,
        )
        try:
            result["environment"]["gpu"] = subprocess.check_output(
                ["nvidia-smi",
                 "--query-gpu=name,driver_version,memory.total",
                 "--format=csv"],
                text=True, timeout=10,
            ).strip()
        except Exception:
            pass

        a = 1 / P["w"] ** 2 - 1j * K / (2 * P["z0"])
        a = a / (1 + 1j * PERIOD * a / K)
        for _ in range(max(COUNTS)):
            a += K * (P["beta"] + 1j * P["delta"]) / P["R"]
            if 0 < K * a.imag / (2 * abs(a) ** 2) <= PERIOD:
                raise RuntimeError("A waist occurs inside the stack")
            a = a / (1 + 2j * PERIOD * a / K)

        for n in COUNTS:
            gc.collect()
            focus, zs = observation_planes(n)
            a = reference(n, focus)[0]
            if focus <= 0 or (
                np.sqrt(2 * np.log(2) / a.real)
                / (P["window"] / SIZE) < 8
            ):
                raise RuntimeError("Invalid focus or grid resolution")
            row = dict(
                lenslets=n, nx=SIZE, ny=SIZE,
                length_m=n * PERIOD, focus_from_exit_m=focus,
                z_values_m=zs.tolist(), samples=[],
            )
            result["rows"].append(row)
            save()
            say(
                f"\nN={n}; {SIZE}x{SIZE}; "
                f"focus={focus*1000:.6f} mm; preparing optics..."
            )
            calculate, sync, export, meta = prepare(n, zs)
            row["implementation"] = meta

            for i in range(WARMUPS + REPEATS):
                out = None
                gc.collect()
                kind = "warmup" if i < WARMUPS else "measurement"
                say(f"  {kind} {i+1} started")
                sync()
                t0 = perf_counter()
                native = calculate()
                sync(native)
                t1 = perf_counter()
                out = export(native)
                t2 = perf_counter()
                native = None
                sample = dict(
                    compute_s=t1-t0, export_s=t2-t1, total_s=t2-t0
                )
                if i >= WARMUPS:
                    row["samples"].append(sample)
                say(f"  completed: {sample['total_s']:.3f} s")
                save()
                if i == 0:
                    row["dtype"] = str(out[0].dtype)
                    row["accuracy"] = validate(out, n, zs)
                    save()
                    if not row["accuracy"]["passed"]:
                        raise RuntimeError("Accuracy check failed")

            row["accuracy"] = validate(out, n, zs)
            if not row["accuracy"]["passed"]:
                raise RuntimeError("Final accuracy check failed")
            values = [v["total_s"] for v in row["samples"]]
            row.update(
                status="ok", median_s=float(np.median(values)),
                q25_s=float(np.quantile(values, .25)),
                q75_s=float(np.quantile(values, .75)),
            )
            say(f"  OK; median={row['median_s']:.3f} s")
            save()
            out = calculate = sync = export = None
            gc.collect()

        result["complete"] = True
    except KeyboardInterrupt:
        result["interrupted"] = True
        say("Interrupted; results saved")
    except Exception:
        result["error"] = traceback.format_exc()
        say(result["error"])
    finally:
        save()
        status = "SUCCESS" if result["complete"] else "INCOMPLETE"
        say(f"{status}; send: {target}")
        log.close()
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())