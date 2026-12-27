"""Проверки геометрии, знака давления, интегральных нагрузок и переноса SA на примере NASA."""

import csv
import math
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from mpi_common import ROOT, backend_modes, backend_parser, mpi_workspace
from mpi_fields import binary_snapshot

EXAMPLE = ROOT / "templates/rotation/caradonna_tung"
sys.path.insert(0, str(EXAMPLE))
from grid import CHORD, LEVELS, STATIONS, grades, section
from report import interpolate, taps


def rows(file):
    """Читает все строки именованной CSV-таблицы file для сравнения."""
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_units():
    """Проверяет профиль, растяжение, интерполяцию и смену знака табличного давления NASA."""
    for r in STATIONS:
        for x in (0., 1.):
            assert section(r, x, 1) == section(r, x, -1)
        assert math.isclose(math.dist(section(r, 0., 1), section(r, 1., 1)), CHORD)
        assert section(r, .25, 1)[2] > section(r, .25, -1)[2]
    for _, _, n, first in LEVELS.values():
        z = grades(n, first)
        assert z[0] == first and z[-1] == 1. and all(a < b for a, b in zip(z, z[1:]))
    sample = list(taps())
    assert len(sample) == 112 and sample[0] == (.5, "upper", 0., .8538)
    assert sample[1][-1] == -.8568 and {r for r, *_ in sample} == set(STATIONS)
    for x in (0., .25, .75, 1.):
        assert interpolate([(0., -1.), (.5, 0.), (1., 1.)], x) == 2*x-1
    try:
        interpolate([(0., -1.), (.5, 0.)], 1.)
    except ValueError:
        return
    raise AssertionError("extrapolation outside the chord")


def check_run(root, args, gpu, mpi):
    """Выполняет ограниченный запуск и возвращает нагрузки и давления в общей нумерации."""
    # Одинаковая последовательность псевдошагов без решений о приёме грубой поправки.
    command = [sys.executable, "-B", EXAMPLE / "case.py", root, "--smoke", "--no-mg",
               "--aero", args.aero, "--meshdec", args.meshdec]
    if mpi:
        command.extend(["--ranks=2", "--mpiexec", args.mpiexec])
    if gpu:
        command.extend(["--devices", args.devices if mpi else args.devices.split(",")[0]])
    subprocess.run(command, check=True)
    # Ускоренный разгон не должен менять матрицу физического расчёта.
    for folder, expected in (("steady", ("BJ", "on", "on", "1")), ("bdf2", ("CSGS", "off", "off", "0"))):
        lines = (root / folder / "implicit.txt").read_text(encoding="utf-8").splitlines()
        settings = dict(line.split(" = ", 1) for line in lines if line and line[0].isalpha() and " = " in line)
        keys = ("preconditioner", "simplified_jacobian", "compact_jacobian", "jacobian_update_every")
        assert tuple(settings[k] for k in keys) == expected
    geometry = (root / "geometry.log").read_text(encoding="utf-8")
    assert "identities I-IV checked, phases = 7" in geometry and "fallback = 0" in geometry
    out = root / "transient"
    loads = rows(out / "loads.csv")
    assert len(loads) == 3 and not rows(out / "turns.csv")
    for step in (rows(root / "frozen/loads.csv") + loads):
        assert math.isclose(float(step["CT"]), float(step["thrust"])/math.pi)
        assert math.isclose(float(step["CQ"]), -float(step["torque"])/math.pi)
        assert math.isclose(float(step["CP_rotor"]), float(step["CQ"]))
    for block in ("rotor", "stator"):
        meta, fields = binary_snapshot(out / block / "flow.fields")
        assert meta[3] == 3 and meta[4] == float(loads[-1]["time"])
        for name in ("nu_tilde", "nut"):
            assert max(fields[name]) > 0. and all(map(math.isfinite, fields[name]))
        if block == "rotor":
            pressure = fields["p"]
    report = root / "report"
    assert len(ET.parse(report / "cp.svg").findall(".//{*}circle")) == 112
    comparison = rows(report / "cp.csv")
    assert len(comparison) == 224
    raw = rows(report / "cp_nodes.csv")
    nodes = rows(root / "steady/sections.csv")
    assert len(raw) == len(nodes) == 2*2*len(STATIONS)*(LEVELS["smoke"][0]+1)
    for node, value in zip(nodes, raw):
        assert all(node[k] == value[k] for k in ("blade", "r_R", "side", "x_c"))
        p = pressure[int(node["node"])]
        cp = (p-1/(1.4*.439**2))/(.5*float(node["r_R"])**2)
        assert abs(float(value["Cp_solver"])-cp) < 2.e-10
    result = rows(report / "coefficients.csv")[0]
    assert result["CT"] == loads[-1]["CT"] and float(result["CT_NASA_fig4"]) == .00459
    return [float(result[k]) for k in ("CT", "CQ", "CP_rotor")] + [float(a["Cp_solver"]) for a in comparison]


def main():
    """Проверяет доступные сочетания CPU, GPU и MPI относительно последовательного CPU."""
    check_units()
    args = backend_parser(__doc__).parse_args()
    with mpi_workspace("caradonna-") as work:
        for gpu, mpi in backend_modes(args, reference=True):
            current = check_run(Path(work) / f"gpu{int(gpu)}-mpi{int(mpi)}", args, gpu, mpi)
            if not (gpu or mpi):
                baseline = current
            else:
                error = max(abs(a-b) for a, b in zip(baseline, current))
                print(f"GPU={gpu}, MPI={mpi}, max coefficient error = {error}", flush=True)
                assert error < 2.e-10


if __name__ == "__main__":
    main()
