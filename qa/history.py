"""Проверяет CSV датчиков, сил и шага, общее расписание с полями и продолжение из recovery."""
import csv
import math
import shutil
from pathlib import Path

from fwh import plane
from local_step_neighbors import prepare as prepare_line
from mpi_common import prepare_backends, check_backend, ROOT, backend_parser, mpi_workspace
from mpi_fields import binary_snapshot
from mpi_geometry import run


def rows(path):
    """Проверяет заголовок и возвращает числовые строки таблицы без потери точности."""
    with path.open(encoding="utf-8") as stream:
        table = csv.DictReader(stream)
        assert table.fieldnames[:2] == ["step", "time"]
        assert len(set(table.fieldnames)) == len(table.fieldnames)
        return [{k: float(v) for k, v in row.items()} for row in table]


def close(actual, expected):
    """Допускает отличия порядка суммирования на разных исполнителях."""
    assert math.isclose(actual, expected, rel_tol=2e-10, abs_tol=2e-12), (actual, expected)


def prepare(case, args):
    """Создаёт газ с линейной плотностью, постоянным давлением и нулевой скоростью."""
    shutil.copytree(ROOT / "qa/cases/momentum_2d", case)
    (case / "init.txt").write_text("initial_type=formula\nrho=1+x\nux=0\nuy=0\np=1\n")
    (case / "gas.txt").write_text("gamma=1.4\nmach=1\nphi=30\n")
    (case / "bc.txt").write_text("[xmin,xmax,ymin,ymax]\nbc_type wall\n")
    (case / "output.txt").write_text(
        "[clock]\nfile=clock.fields\nvariables=p\nlayout=global\nevery_time=.003\nmulti=1\n")
    (case / "points.txt").write_text("# name x y [z]\nmic .1 .6\n.5 .5 0\n")
    (case / "wall.txt").write_text("wall 1 .5\n")
    (case / "history.txt").write_text(
        "[clock]\nfile=csv/probes.csv\npoints=points.txt\nevery_time=.002\nevery_steps=1\n"
        "variables=CFL,primary,mach,vorticity,dp/dt,schlieren,dt,fluctuations,dt_local,CFL_local\n"
        "[wall]\nfile=wall.csv\npoints=wall.txt\nvariables=Cp,p\nevery_steps=2\n"
        "[load]\nfile=load.csv\nwall_label=xmax\nS_ref=2\nvariables=Cx,Cy,Cz,Cxa,Cya,Cza\nevery_steps=1\n"
        "[closed]\nfile=closed.csv\nwall_label=xmin,xmax,ymin,ymax\nS_ref=2\nvariables=Cx,Cy\n"
        "every_time=.002\ntmin=.002\ntmax=.004\n"
        "[solver]\nfile=solver.csv\nvariables=CFL,dt,dt_max,dt_min\nevery_steps=1\nbuffer_size=2\n")
    prepare_backends(case, args, run)


def check(case, args, label):
    """Сверяет значения, времена и номер шага при пересечении двух расписаний."""
    target = case / label
    command = [args.mpiexec, "-n", "2"] if label == "mpi" else []
    command += [args.aero, f"--input={case}", f"--output={target}", "main:reconstruction=first_order"]
    if label == "mpi":
        command.append("main:mesh=grid.mdec")
    if label == "gpu":
        command.append("main:backend=gpu")
    log = run([*command, "main:final_time=.006"])
    check_backend(log, label == "gpu", ranks=2 if label == "mpi" else 1)
    info = rows(target / "solver.csv")
    assert [r["time"] for r in info] == [.002, .003, .004, .006]
    for r, dt in zip(info, [.002, .001, .001, .002]):
        for key in ("dt", "dt_min", "dt_max"):
            close(r[key], dt)
        close(r["CFL"], .25)
    for step, time in [(2, .003), (4, .006)]:
        meta, _ = binary_snapshot(target / f"clock_{step:06}.fields")
        assert meta[3:] == (step, time)
    probes = rows(target / "csv/probes.csv")
    # Общие параметры идут один раз после полей обоих датчиков независимо от позиции в файле.
    assert list(probes[0])[-2:] == ["CFL", "dt"]
    assert "mic.CFL" not in probes[0] and "P2.dt" not in probes[0]
    assert [r["time"] for r in probes] == [0., .002, .004, .006]
    for r in probes:
        close(r["mic.rho"], 1.1)
        close(r["P2.rho"], 1.5)
        close(r["mic.schlieren"], 1.)
        close(r["mic.dt_local"], r["dt"])
        for name in ("p_prime", "vorticity", "mach", "dp_dt"):
            close(r["mic."+name], 0.)
        if r["step"]:
            assert 0 < r["mic.CFL_local"] <= r["CFL"]
    load = rows(target / "load.csv")
    assert len(load) == len(info)
    for r in load:
        close(r["Cx"], 2/7)
        close(r["Cxa"], math.sqrt(3)/7)
        close(r["Cya"], -1/7)
        for key in ("Cy", "Cz", "Cza"):
            close(r[key], 0.)
    wall = rows(target / "wall.csv")
    assert [r["step"] for r in wall] == [2, 4]
    close(wall[0]["wall.Cp"], 4/7)
    closed = rows(target / "closed.csv")
    assert [r["time"] for r in closed] == [.002, .004]
    for r in closed:
        close(r["Cx"], 0.)
        close(r["Cy"], 0.)
    run([*command, "--recover", "main:final_time=.009"])
    resumed = next(target.glob("resumed-4-*"))
    assert [r["time"] for r in rows(resumed/"csv/probes.csv")] == [.008]
    assert len(rows(target/"csv/probes.csv")) == 4


def check_stop(case, args):
    """После STOP на первом шаге в буфере остаются только назначенные отсчёты."""
    target = case / "stop"
    target.mkdir()
    (target / "control.txt").write_text("STOP\n")
    log = run([args.aero, f"--input={case}", f"--output={target}", "main:control_every=1",
               "main:final_time=.006", "main:reconstruction=first_order"])
    assert "STOP: final fields and recovery saved at step 1" in log
    assert [r["time"] for r in rows(target / "csv/probes.csv")] == [0., .002]
    assert [r["step"] for r in rows(target / "solver.csv")] == [1]
    assert not (target / "wall.csv").exists()


def check_steps(case, args, gpu):
    """На линии с отношением шагов 256 сверяет значения датчиков с границами LTS."""
    case.mkdir()
    prepare_line(case)
    (case / "points.txt").write_text("short 0\nlong .5\n")
    (case / "history.txt").write_text(
        "[lts]\npoints=points.txt\nfile=lts.csv\nevery_steps=1\nvariables=dt_local,CFL_local,dt_min,dt_max\n")
    target = case/"out"
    cmd = [args.aero, f"--input={case}", f"--output={target}", "main:omp_threads=1",
           "implicit:local_time_step=on", "implicit:steady_max_steps=1", "implicit:steady_tol=1e-14"]
    if gpu:
        # Проверяем, что переопределение gpu:devices заменяет исходный список до выбора карты.
        (case / "gpu.txt").write_text("devices=0,1\n")
        cmd.extend(["main:backend=gpu", "gpu:devices="+args.devices.split(",")[0]])
    assert "pseudo-step limit reached" in run(cmd, success=False)
    first, = rows(target / "lts.csv")
    close(first["short.dt_local"], first["dt_min"])
    close(first["long.dt_local"], first["dt_max"])
    close(first["long.dt_local"]/first["short.dt_local"], 256.)
    close(first["short.CFL_local"], .05)
    close(first["long.CFL_local"], .05)


def local_outputs(case, args, command):
    """Запускает команду на CPU и доступном GPU, выдаёт каталоги результатов."""
    for mode in ["cpu"] + (["gpu"] if args.gpu else []):
        target = case / mode
        run([*command, f"--output={target}", "main:backend="+mode])
        yield target


def check_surface(case, args):
    """Сравнивает частые отсчёты в 3D с редкими снимками и с эталоном на каждом шаге."""
    shutil.copytree(ROOT / "qa/cases/wave_3d", case)
    positions = plane(case/"side.mesh", 1, 5)
    (case/"points.txt").write_text(" ".join(map(str, positions[3]))+"\n")
    (case/"gpu.txt").write_text("devices="+args.devices.split(",")[0]+"\n")
    (case/"history.txt").write_text(
        "[fast]\nfile=fast.csv\npoints=points.txt\nvariables=primary,mach\nevery_steps=1\n"
        "[reused]\nfile=slow.csv\npoints=points.txt\nvariables=rho\nevery_steps=3\n")
    fields = "[side]\nfile=side.fields\nsurface=side.mesh\nvariables=primary,mach\nmulti=1\nevery_steps="
    cmd = [args.aero, f"--input={case}", "main:final_time=.035", "main:reconstruction=first_order"]
    (case/"output.txt").write_text(fields+"1\n")
    run([*cmd, f"--output={case/'reference'}"])
    (case/"output.txt").write_text(fields+"3\n")
    for target in local_outputs(case, args, cmd):
        fast = rows(target/"fast.csv")
        assert len(fast) >= 4
        for r in fast:
            step = int(r["step"])
            name = f"side_{step:06}.fields"
            meta, snapshot = binary_snapshot(case/"reference"/name)
            close(meta[4], r["time"])
            for key, values in snapshot.items():
                close(r["P1."+key], values[3])
            if step % 3 == 0:
                _, other = binary_snapshot(target/name)
                close(r["P1.rho"], other["rho"][3])
        assert rows(target/"slow.csv")[0]["P1.rho"] == fast[2]["P1.rho"]


def check_wall_3d(case, args):
    """Проверяет Cp между вершинами стенки и поворот сил при ненулевом возвышении."""
    shutil.copytree(ROOT / "qa/cases/wave_3d", case)
    (case/"gas.txt").write_text("gamma=1.4\nmach=1\nphi=30\ntheta=30\n")
    (case/"bc.txt").write_text("[xmin,xmax,ymin,ymax,zmin,zmax]\nbc_type wall\n")
    (case/"init.txt").write_text("initial_type=formula\nrho=1\nux=0\nuy=0\nuz=0\np=1\n")
    (case/"output.txt").write_text("")
    (case/"history.txt").write_text(
        "[cp]\nfile=cp.csv\npoints=xy.txt\nvariables=Cp\nevery_time=.01\n"
        "[wall]\nfile=wall.csv\nwall_label=zmax\nS_ref=2\nvariables=Cz,Cxa,Cya,Cza\nevery_time=.01\n")
    (case/"xy.txt").write_text("at_wall 1 .01 .34\n")
    (case/"gpu.txt").write_text("devices="+args.devices.split(",")[0]+"\n")
    cmd = [args.aero, f"--input={case}", "main:final_time=0", "main:reconstruction=first_order"]
    for target in local_outputs(case, args, cmd):
        close(rows(target/"cp.csv")[0]["at_wall.Cp"], 4/7)
        wall, = rows(target/"wall.csv")
        close(wall["Cz"], 2/7)
        close(wall["Cxa"], 1/7)
        close(wall["Cya"], 0.)
        close(wall["Cza"], math.sqrt(3)/7)
    (case/"xy.txt").write_text("in_gas .8 .01 .34\n")
    assert "solid wall for Cp" in run([*cmd, f"--output={case/'bad'}"], success=False)


def check_shear(case, args):
    """Проверяет знак трения при ux=y, на плоской стенке производная равна единице."""
    shutil.copytree(ROOT / "qa/cases/momentum_2d", case)
    (case / "init.txt").write_text("initial_type=formula\nrho=1\nux=y\nuy=0\np=1\n")
    (case / "gas.txt").write_text("gamma=1.4\nmach=1\nreynolds=20\nprandtl=.72\nt_amb=300\n")
    (case / "bc.txt").write_text(
        "[xmin]\nbc_type periodic\npair xmax\ntranslation 1 0 0\n"
        "[ymin]\nbc_type wall\n[ymax]\nbc_type novisc_wall\n")
    (case / "output.txt").write_text("")
    (case / "history.txt").write_text(
        "[wall]\nfile=shear.csv\nwall_label=ymin\nvariables=Cx,Cy\nevery_time=.001\nS_ref=1\n"
        "[slip]\nfile=slip.csv\nwall_label=ymax\nvariables=Cx\nevery_time=.001\nS_ref=1\n")
    prepare_backends(case, args, run, always_device=True)
    for mode in ["cpu"] + (["gpu"] if args.gpu else []) + (["mpi"] if args.mpi else []):
        target = case/mode
        cmd = [args.mpiexec, "-n", "2"] if mode=="mpi" else []
        cmd += [args.aero, f"--input={case}", f"--output={target}", "main:final_time=.002",
                "main:viscosity=normal", "main:reconstruction=first_order"]
        if mode=="gpu":
            cmd.append("main:backend=gpu")
        elif mode=="mpi":
            cmd.append("main:mesh=grid.mdec")
        run(cmd)
        results = rows(target/"shear.csv")
        assert len(results) == 3
        close(results[0]["Cx"], .1*math.sqrt(1.4))
        close(results[0]["Cy"], -4/7)
        close(rows(target/"slip.csv")[0]["Cx"], 0.)
        if mode!="cpu":
            for cpu, other in zip(rows(case/"cpu/shear.csv"), results):
                for key in cpu:
                    close(cpu[key], other[key])


def invalid(case, args):
    """Проверяет сообщения об ошибках и недопустимые пересечения путей."""
    for text, reason in (
        ("every_step=1", "every_step"),
        ("every_steps=1\npoints=points.txt\nwall_label=xmax", "choose points"),
        ("every_steps=1\nwall_label=xmax", "S_ref"),
        ("every_steps=1\nbuffer_size=0", "buffer_size"),
        ("every_steps=1\npoints=outside.txt", "outside volume mesh"),
        ("every_steps=1\npoints=points.txt\nS_ref=1", "S_ref"),
    ):
        (case / "outside.txt").write_text("sensor 2 0\n")
        (case / "history.txt").write_text("[test]\nfile=out.csv\nvariables=CFL\n"+text+"\n")
        log = run([args.aero, f"--input={case}", f"--output={case/'bad'}"], success=False)
        assert reason in log, log
    for key in ("unknown_field", "dt_local", "CFL_local", "Cx", "thrust", "torque"):
        (case/"history.txt").write_text(f"[test]\nfile=out.csv\nvariables=CFL,{key}\nevery_steps=1\n")
        log = run([args.aero, f"--input={case}", f"--output={case/'bad'}"], success=False)
        assert "unknown or duplicate variable: " + key in log, log
    (case/"history.txt").write_text("[test]\nfile=clock_000003.fields\nvariables=CFL\nevery_steps=1\n")
    log = run([args.aero, f"--input={case}", f"--output={case/'overlap'}"], success=False)
    assert "file names overlap" in log, log


if __name__ == "__main__":
    options = backend_parser(__doc__).parse_args()
    with mpi_workspace("history-") as directory:
        root = Path(directory)
        case = root/"case"
        prepare(case, options)
        check(case, options, "cpu")
        check_stop(case, options)
        check_steps(root/"line", options, False)
        if options.mpi:
            check(case, options, "mpi")
        if options.gpu:
            check(case, options, "gpu")
            check_steps(root/"line-gpu", options, True)
        check_surface(root/"surface", options)
        check_wall_3d(root/"wall3d", options)
        check_shear(root/"shear", options)
        invalid(case, options)
        print("OK history")
