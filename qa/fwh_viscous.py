"""Проверка вязких стенок FW-H и соосных шайб с общим торцом на CPU, GPU и MPI."""
import math
from pathlib import Path
import shutil
import struct

from fwh_combine import read as combined_table
from fwh_rotation import difference
from fwh_terms import table
from history import rows, close
from mpi_common import ROOT, fwh_parser, backend_modes, backend_command, check_backend, mpi_workspace
from mpi_geometry import run
from output_precision import history
from rotation_initial import gas_fields
from rotation_turbulence import configure
from sliding_flow import sliding_archives
from sliding_geometry import preflight


def single_wall(source):
    """Задаёт одинаковые времена сил и звуковых источников для одной вязкой стенки."""
    group = "[single]\nwall_label=xmin\nevery_time=.001\n"
    (source / "history.txt").write_text(group + "variables=Fx,Fy,Fz\nfile=single.csv\n")
    (source / "output.txt").write_text(group + "variables=fwh_wall\nfile=force.fields\nmulti=2\n")


def wall_forces(folder, blocks, rotating=True):
    """Сравнивает суммарную силу источников со знаком минус с мгновенными нагрузками газа."""
    output = []
    for name in blocks:
        prefix, frames = history(folder / name / "force.fields")
        assert struct.unpack_from("<Q", prefix, 24)[0] == (50 if rotating else 34)
        assert all(("fwh_wall_F" + k).encode() in prefix for k in "xyz")
        x, y, z, omega, phase, origin = struct.unpack_from("<6d", prefix, 56) if rotating else (0.,)*6
        raw = rows(folder / ((name or "single") + ".csv"))
        assert len(frames) == len(raw) and frames
        for (stamp, values, _), row in zip(frames, raw):
            step, time = struct.unpack("<Qd", stamp)
            assert step == row["step"] and time == row["time"]
            a = phase + omega * (time-origin)
            n = len(values)//3
            f, g, h = (sum(values[k*n:(k+1)*n]) for k in range(3))
            cross = (y*h-z*g, z*f-x*h, x*g-y*f)
            axial = x*f + y*g + z*h
            for key, v, r, axis in zip(("Fx", "Fy", "Fz"), (f, g, h), cross, (x, y, z)):
                lab = v*math.cos(a) + r*math.sin(a) + axis*axial*(1-math.cos(a))
                close(lab, -row[key])
            output.extend(values)
    return output


def acoustics(args, folder, blocks, mode, resumed=None):
    """Пересчитывает сигналы заданным исполнителем и проверяет сумму по всем стенкам в двух микрофонах."""
    gpu, mpi = mode
    case = folder.parent / "case"
    if "upper" in blocks:
        text = (case / "fwh.txt").read_text(encoding="utf-8").replace("=out/", "=")
        text = text.replace("mesh=panel.mesh", "mesh=../case/panel.mesh")
    else:
        text = ("[fwh]\nc0=1000\ndt=.0004\nomp_ntr=1\n[surface single]\nmesh=force.mesh\n"
                "normals=mesh\nhistory=force.fields\nsources=loading,thickness,total\n"
                "[microphones]\na=3 .5 1\nb=.6 3.1 .5\n")
    if gpu:
        devices = args.devices if mpi else args.devices.split(",")[0]
        text = text.replace("[fwh]", f"[fwh]\nbackend=gpu\ndevices={devices}")
    if resumed:
        for path in resumed.rglob("*.fields"):
            key = "history=" + path.relative_to(resumed).as_posix()
            text = text.replace(key + "\n", key + "\nhistory=" + path.relative_to(folder).as_posix() + "\n")
    config = folder / "fwh.txt"
    config.write_text(text, encoding="utf-8")
    launch = [args.mpiexec, "-n", "2"] if mpi else []
    run([*launch, args.fwh.resolve(), config])
    tables = {}
    for key in blocks:
        label = key or "single"
        total, load, thickness = (table(folder / f"{label}_{kind}.tsv") for kind in ("total", "loading", "thickness"))
        joined = [[a[0], a[1]+b[1], a[2]+b[2]] for a, b in zip(load, thickness)]
        assert difference(total, joined) < 2.e-11
        tables[label] = total
    if len(blocks) == 1:
        return tables["single"]
    assert difference(table(folder / "flux.tsv"), table(folder / "prim.tsv")) < 2.e-11
    combine = folder / "combine.txt"
    shutil.copyfile(case / "combine.txt", combine)
    run([args.combine.resolve(), combine])
    _, rotors = combined_table(folder / "rotors.dat")
    expected = [[a[0], a[1]+b[1], a[2]+b[2]] for a, b in zip(tables["lower"], tables["upper"])]
    assert difference(expected, rotors) < 2.e-11
    _, joint = combined_table(folder / "joint.dat")
    expected = [[r[0][0], sum(a[1] for a in r), sum(a[2] for a in r)] for r in zip(*tables.values())]
    assert difference(expected, joint) < 2.e-11
    return joint


def check(args, root, multiple):
    """Проверяет вязкую стенку при разной декомпозиции и продолжение из середины акустической записи."""
    modes = list(backend_modes(args, reference=True))
    if multiple:
        source = root / "case"
        shutil.copytree(ROOT / "templates/rotation/coaxial", source)
        blocks = {"lower": "blade", "upper": "blade", "body": "body"}
        archives = sliding_archives(args, root, source, blocks)
    else:
        source, _, archives = configure(root, args, False, 3)
        gas_fields(source, 3, True)
        blocks = {"": "xmin"}
        single_wall(source)

    def solve(tag, mode, scheme, end=.012, recover=False, history_enabled=True, rotating=True):
        """Возвращает каталог текущего сегмента и силы в осях блоков для сопоставления исполнителей."""
        gpu, mpi = mode
        ranks = 2 if mpi else 1
        folder = root / tag
        command = [args.aero.resolve(), f"--input={source}", f"--output={folder}", f"main:time_scheme={scheme}",
                   "main:viscosity=normal", f"main:final_time={end}"]
        if not multiple:
            command.extend(["main:reconstruction=first_order", "rotation:omega=-.4" if rotating else "main:rotation=off"])
        if recover:
            command.append("--recover")
        log = run(backend_command(args, command, ranks, gpu, archives))
        check_backend(log, gpu, ranks=ranks)
        if recover:
            folder, = folder.glob("resumed-*")
        return folder, wall_forces(folder, blocks, rotating) if history_enabled else []

    for i, mode in enumerate(modes):
        if multiple:
            # На ободе трёх блоков выбор соседа не зависит от владельца ребра.
            gpu, mpi = mode
            ranks = 2 if mpi else 1
            report = root / f"geometry-{i}"
            log = run(backend_command(args, [args.aero.resolve(), f"--input={source}", f"--output={report}",
                                             "--geometry-only"], ranks, gpu, archives))
            counts = preflight(report, ranks, 7)
            assert all(not fallback for _, _, _, fallback in counts)
            assert "rays used = 1792, fallback = 0" in log
            if i == 0:
                reference_counts = counts
            assert counts == reference_counts
        folder, actual = solve(f"explicit-{i}", mode, "ssprk3")
        signal = acoustics(args, folder, blocks, mode)
        if i == 0:
            baseline, reference = actual, signal
            assert max(abs(x) for r in signal for x in r[1:]) > 0.
        else:
            assert len(actual) == len(baseline)
            assert max(abs(a-b) for a, b in zip(actual, baseline)) < 2.e-11
            assert difference(signal, reference) < 2.e-10
    first, _ = solve("cut", modes[0], "ssprk3", .006)
    if multiple:
        # У верхнего винта имитируем оборванный кадр. Остальные файлы
        # должны продолжиться на месте, этот потребует второго сегмента.
        with (first / "upper/force.fields").open("ab") as stream:
            stream.write(b"tail")
    second, _ = solve("cut", modes[-1], "ssprk3", recover=True, history_enabled=False)
    for name in blocks:
        assert (second / name / "force.fields").is_file() == (name == "upper")
        if name != "upper":
            _, frames = history(first / name / "force.fields")
            assert len(frames) == 13
    continued = acoustics(args, first, blocks, modes[-1], second)
    assert difference(continued, reference) < 2.e-10
    if not multiple:
        # Неподвижная плоскость xmin. Касательные составляющие начальной
        # нагрузки здесь может дать только трение, давление направлено по x.
        for i, mode in enumerate(modes):
            fixed, _ = solve(f"base-{i}", mode, "euler", .002, rotating=False)
            _, frames = history(fixed / "force.fields")
            initial = frames[0][1]
            assert any(abs(v) > 1.e-10 for v in initial[len(initial)//3:])
    # Для записи вязкой акустики таблицы суммарных сил не обязательны.
    _, expected = solve("implicit-forces", modes[0], "bdf2", .006)
    (source / "history.txt").write_text("")
    folder, _ = solve("implicit", modes[-1], "bdf2", .006, history_enabled=False)
    actual = []
    for name in blocks:
        _, frames = history(folder / name / "force.fields")
        assert len(frames) == 7 and all(math.isfinite(x) for _, data, _ in frames for x in data)
        for _, values, _ in frames:
            actual.extend(values)
    assert len(actual) == len(expected)
    assert max(abs(a-b) for a, b in zip(actual, expected)) < 2.e-11


if __name__ == "__main__":
    parser = fwh_parser(__doc__)
    parser.add_argument("--combine", type=Path, required=True)
    args = parser.parse_args()
    for multiple in (True, False):
        with mpi_workspace("fwh-viscous-") as directory:
            check(args, Path(directory), multiple)
