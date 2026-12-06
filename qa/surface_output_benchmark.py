"""Сравнивает время записи CELL-истории двумя сборками aero на одной и той же поверхности."""
import argparse
import hashlib
import re
import shutil
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

from fwh import plane
from mpi_common import ROOT, mpi_workspace
from mpi_geometry import run


def measure(executable, case, work, options):
    """Запускает солвер и снимает время полей, выгрузки GPU и отпечаток всей истории."""
    with TemporaryDirectory(dir=work) as directory:
        log = run([executable.resolve(), f"--input={case}", f"--output={directory}", *options])
        def seconds(phase):
            """Берёт максимальное время фазы по рангам из штатного отчёта."""
            return float(re.search(rf"^{phase}\s+\d+\s+\S+\s+\S+\s+(\S+)", log, re.M)[1])
        path = Path(directory)/"side.fields"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024*1024), b""):
                digest.update(block)
        if "main:backend=gpu" in options:
            assert "Active backend = CUDA" in log or "Active backend = HIP" in log, log
        return seconds("fields_write"), seconds("output_readback"), seconds("integration"), digest.hexdigest(), path.stat().st_size


def compare(work, args):
    """Чередует порядок запусков до и после изменения, сверяет байты и выводит медианы."""
    case = work/"case"
    shutil.copytree(ROOT/"qa/cases/wave_3d", case)
    plane(case/"side.mesh", 0, args.side)
    (case/"gas.txt").write_text("gamma=1.4\np_inf=1\n")
    zone = ("[side]\nsurface=side.mesh\nlocation=cell\nfile=side.fields\n"
            f"variables={args.variables}\nevery_time=.0001\nmulti=2\n")
    if args.backend == "gpu":
        (case/"gpu.txt").write_text("devices=0\n")
    options = ["main:mpi_timing=1", "main:reconstruction=first_order", f"main:backend={args.backend}",
               f"main:omp_threads={args.threads}", f"main:final_time={(args.frames-1)/10000:.4f}"]
    if args.cfl is not None:
        options.append(f"main:cfl={args.cfl}")
    programs = {"before": args.before, "after": args.after}
    if args.zip:
        programs["after_zip"] = args.after
    times = {key: [] for key in programs}
    hashes, sizes = {}, {}
    for i in range(args.repeats):
        order = list(programs) if i % 2 == 0 else list(reversed(programs))
        for key in order:
            compressed = args.compare_zip or key == "after_zip"
            (case/"output.txt").write_text(zone + ("zip=1\n" if compressed else ""))
            write, readback, integration, digest, size = measure(programs[key], case, work, options)
            if digest != hashes.setdefault(compressed, digest):
                raise AssertionError("Содержимое CELL-историй различается")
            sizes[key] = size
            times[key].append((write, write + readback, integration))
            print(f"{key} fields_write={write:.6f}s readback={readback:.6f}s integration={integration:.6f}s bytes={size}", flush=True)
    for index, name in enumerate(("fields_write", "fields_write+output_readback", "integration")):
        before, after = (statistics.median(row[index] for row in times[key]) for key in ("before", "after"))
        print(f"{name}: {before:.6f} -> {after:.6f} s, {before/after:.2f}x")
    if args.zip:
        zipped = statistics.median(row[0] for row in times["after_zip"])
        print(f"zip=1: {zipped:.6f} s, {sizes['after_zip']} bytes, {sizes['after']/sizes['after_zip']:.2f}x smaller")
    print(f"sha256={hashes[args.compare_zip]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after"):
        parser.add_argument("--"+option, type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--side", type=int, default=256)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--cfl", type=float, help="Изменить число расчётных шагов между кадрами при том же интервале записи")
    parser.add_argument("--variables", default="rho,ux,uy,uz,p")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--zip", action="store_true", help="Дополнительно измерить запись со сжатием новой сборкой")
    mode.add_argument("--compare-zip", action="store_true", help="Сравнить две сборки с zip=1, включая ожидание перед recovery")
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.side, args.threads, args.repeats) < 1 or args.frames < 2:
        parser.error("side, threads, repeats >= 1; frames >= 2")
    with mpi_workspace("surface-benchmark-") as directory:
        compare(Path(directory), args)
