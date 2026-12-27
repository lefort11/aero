"""Сверяет средние с мгновенными полями и проверяет продолжение окна из recovery."""
import math
import shutil
from pathlib import Path

from mpi_common import ROOT, backend_parser, mpi_workspace
from mpi_fields import binary_snapshot
from mpi_geometry import run


# Сравнивает непрерывное и восстановленное усреднение на данных из root.
def check(root, args):
    case = root / "case"
    shutil.copytree(ROOT / "qa/cases/pulse_1d", case)
    if args.mpi:
        run([args.meshdec.resolve(), case / "grid.mesh", case / "grid.mdec", "--target-ranks=2"])
    zones = {
        "inst": "zone=inst\nevery_steps=99\nevery_time=.002\ntmin=.002\nmulti=1",
        "steps": "every_steps=1\nmulti=1",
        "mean": "zone=avg\nevery_steps=99\nevery_time=.002\ntmin=.002\nint=.006\nmulti=1",
        "offset": "zone=avg\nevery_time=.002\ntmin=.002\nint=.005\nmulti=1",
        "once": "zone=avg\nevery_steps=2\ntmin=.002\nint=.006",
        "empty": "zone=avg\nevery_steps=99999\ntmin=.002\nint=.006",
        "initial": "zone=avg\nevery_time=.05\ntmin=0\nint=.006",
    }
    (case / "output.txt").write_text("".join(
        f"[{name}]\nfile={name}.fields\nvariables=rho,mach\nlayout=global\n{options}\n"
        for name, options in zones.items()))

    # Считает до времени end, при resume продолжает сохранённый расчёт и возвращает журнал.
    def solve(folder, end, resume=False):
        cmd = [args.aero.resolve(), f"--input={case}", f"--output={folder}", f"main:final_time={end}"]
        if args.mpi:
            cmd.append("main:mesh=grid.mdec")
            if not resume:
                cmd = [args.mpiexec, "-n", "2", *cmd]
        if args.gpu:
            devices = args.devices if args.mpi and not resume else args.devices.split(",")[0]
            (case / "gpu.txt").write_text(f"devices={devices}\n")
            cmd.append("main:backend=gpu")
        if resume:
            cmd.append("--recover")
        return run(cmd)

    full, split = root / "full", root / "split"
    assert "no samples" in solve(full, ".014")
    solve(split, ".004")
    assert not list(split.glob("mean*.fields")) and not (split / "once.fields").exists()
    solve(split, ".014", True)
    resumed, = split.glob("resumed-*")
    means = sorted(full.glob("mean_*.fields"))
    assert len(means) == 2 and not (full / "empty.fields").exists()
    initial_meta, initial_fields = binary_snapshot(full / "initial.fields")
    assert math.isclose(initial_meta[4], .006)
    assert binary_snapshot(resumed / "initial.fields") == (initial_meta, initial_fields)
    samples = [binary_snapshot(f) for f in sorted(full.glob("inst_*.fields"))]
    steps = [binary_snapshot(f) for f in sorted(full.glob("steps_*.fields"))]
    offsets = sorted(full.glob("offset_*.fields"))
    assert len(offsets) == 2 and len(samples) == 7
    for path, group, end in [
        (offsets[0], samples[:3], .007),
        (offsets[1], samples[3:6], .012),
        (means[0], samples[:4], .008),
        (means[1], samples[4:], .014),
        (full / "once.fields", [s for s in steps if .002 <= s[0][4] <= .008 and s[0][3] % 2 == 0], .008),
    ]:
        assert group
        meta, result = binary_snapshot(path)
        recovered_meta, recovered = binary_snapshot(resumed / path.name)
        assert math.isclose(meta[4], end) and meta == recovered_meta
        for name, values in result.items():
            expected = [sum(row)/len(row) for row in zip(*(s[1][name] for s in group))]
            for value, reference, restarted in zip(values, expected, recovered[name]):
                assert math.isclose(value, reference, rel_tol=1.e-12, abs_tol=1.e-12)
                assert math.isclose(value, restarted, rel_tol=1.e-12, abs_tol=1.e-12)


if __name__ == "__main__":
    args = backend_parser(__doc__).parse_args()
    with mpi_workspace("output-avg-") as work:
        check(Path(work), args)
    print("Output averaging checks passed.")
