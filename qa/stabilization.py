"""Проверяет откат в задаче Сода и глобальные счётчики первого порядка в Report."""
import measurements
import math
import re
import shutil
from pathlib import Path

from mpi_common import report_rows, ROOT, mpi_parser, mpi_workspace
from mpi_fields import binary_snapshot
from mpi_geometry import run


def check_auto_retry_steps(log):
    """Сопоставляет каждый повтор отклонённого шага с фактически принятым минимумом dt."""
    attempts = {}
    pattern = (r"^RETRY step (\d+) \| CFL (\S+) -> (\S+) \| failed nodes = [1-9]\d*"
               r" \| dt_min (\S+) -> (\S+)$")
    for step, old_cfl, new_cfl, old_dt, new_dt in re.findall(pattern, log, re.M):
        # Вся попытка должна уменьшиться в той же пропорции, в том числе если
        # нижний шаг auto до отказа уже был меньше шага, вычисленного из CFL.
        step = int(step)
        old_dt, new_dt = float(old_dt), float(new_dt)
        assert measurements.isclose(new_dt / old_dt, float(new_cfl) / float(old_cfl), rel_tol=2e-14), log
        if step in attempts:
            assert measurements.compare(old_dt, "==", attempts[step]), log
        attempts[step] = new_dt
    accepted = {int(step): float(dt) for step, dt in report_rows(log, r"^dt_min = (\S+)")}
    assert 2 in attempts and measurements.compare(attempts.keys(), "<=", accepted.keys()), log
    for step, final_dt in attempts.items():
        # В report печатаются шесть знаков после десятичной точки.
        assert measurements.isclose(accepted[step], final_dt, rel_tol=1e-6), log
    assert "next CFL is below cfl_min" in log, log


# Проверяет откат расчёта при недопустимом граничном состоянии.
def check_boundary_retry(args, case, mesh, archive):
    # Возмущение давления подходит к правой границе. Узловые плотность и давление
    # ещё положительны, но дозвуковое условие уже отклоняет поправку Ньютона.
    (case / "init.txt").write_text("initial_type formula\nrho=1\nux=0.02\np=if(x < 0.99,0.5,1)\n")
    (case / "bc.txt").write_text(
        "[xmin]\nbc_type free\nsuperin initial\ninflow base_p\noutflow base_u\n"
        "[xmax]\nbc_type free\nsuperin initial\ninflow base_u initial\noutflow base_p initial\n"
    )
    shutil.copyfile(ROOT / "templates/implicit.txt", case / "implicit.txt")
    for parallel in (False, True):
        cmd = [args.mpiexec, "-n", "2", args.aero] if parallel else [args.aero]
        if parallel and args.devices:
            cmd += ["main:backend=gpu", f"gpu:devices={args.devices}"]
        cmd += [f"--input={case}", f"main:mesh={archive if parallel else mesh}",
                "main:stabilization=low", "cfl:cfl_init=.5", "cfl:cfl_max=.5",
                "cfl:cfl_min=.05", "main:report_every=1"]
        log = run([*cmd, f"--output={case / f'boundary-{parallel}'}", "main:time_scheme=bdf1"], success=False)
        assert "RETRY step 2 | CFL 0.5 -> 0.25 | failed nodes = 1" in log, log
        assert re.search(r"STEP 2 +\|.*?failed since last report = 1 +first-order now = 1", log, re.S), log
        assert "next CFL is below cfl_min" in log, log
        steady = run([*cmd, f"--output={case / f'auto-retry-{parallel}'}", "main:time_scheme=steady",
                      "implicit:local_time_step=auto", "implicit:local_time_step_neighbor_ratio=2",
                      "implicit:local_time_step_max_ratio=off", "implicit:steady_max_steps=12"], success=False)
        check_auto_retry_steps(steady)
        print(f"OK steady auto retries after boundary rejection, MPI={parallel}", flush=True)


def single_backends(args):
    """Выбирает исполнителей для проверок на одной сетке без разбиения."""
    for backend in ("cpu", "gpu") if args.devices else ("cpu",):
        opts = [f"main:backend={backend}", "main:omp_threads=3"]
        if backend == "gpu":
            opts += [f"gpu:devices={args.devices.split(',')[0]}"]
        yield backend, opts


def check_incident_edges(args, case, mesh):
    """Проверяет оба следа на рёбрах отказавшего узла и сохранение MP5 за их пределами."""
    data = case / "incident"
    data.mkdir()
    for path in case.glob("*.txt"):
        shutil.copyfile(path, data / path.name)
    # Наклоны по обе стороны разрыва отличают первый порядок от MP5 даже
    # на гладкой стороне ребра. У кусочно-постоянного профиля следы совпадают.
    (data / "init.txt").write_text(
        "initial_type formula\nrho=if(x<0.5,1,0.125)+0.05*x\n"
        "ux=0.08*sin(4*pi*x)\np=if(x<0.5,1,0.1)+0.02*x\n"
    )
    for backend, opts in single_backends(args):
        def one_step(mode, scheme):
            """Останавливает Эйлер после первого принятого шага, включая возможные откаты."""
            dest = data / f"{backend}-{mode}-{scheme}"
            dest.mkdir()
            # В этой задаче две неудачные попытки при CFL 4 и 2 оставляют
            # один отмеченный узел. Оба эталона сразу стартуют при CFL 1.
            limits = [] if mode == "off" else ["cfl:cfl_init=4", "cfl:cfl_max=4"]
            command = [args.aero, f"--input={data}", f"main:mesh={mesh}",
                       *opts, *limits, "main:time_scheme=euler", "main:final_time=.012",
                       "main:report_every=1", "main:control_every=1", "main:cfl=1",
                       f"main:reconstruction={scheme}", f"main:stabilization={mode}"]
            # Сразу после первого принятого шага доводим CFL до нового
            # максимума. В low метка снимается, в on остаётся до reset_fail.
            change = "" if mode == "off" else "cfl_max=1\ncfl=1\n"
            (dest / "control.txt").write_text(change + "STOP\n")
            log = run([*command, f"--output={dest}"])
            snapshot = binary_snapshot(dest / "final.fields")
            if mode != "off":
                assert re.search(r"failed since last report = 1\s+first-order now = 1", log), log
                # Сравниваем пересборку масок из recovery с непрерывным расчётом.
                # Так обнаруживается и случай, когда флаг ребра «залип» после сброса.
                resumed = run([*command, f"--output={dest}", "--recover"])
                expected_marks = int(mode == "on")
                counts = dict(report_rows(resumed, r"^Stabilization .*first-order now = (\d+)"))
                assert int(counts["2"]) == expected_marks, resumed
                direct = data / f"{backend}-{mode}-direct"
                direct.mkdir()
                (direct / "control.txt").write_text(change)
                run([*command, f"--output={direct}"])
                restored = next(dest.glob("resumed-*/final.fields"))
                assert restored.read_bytes() == (direct / "final.fields").read_bytes()
            return snapshot

        stamp, first = one_step("off", "first_order")
        other, high = one_step("off", "mp5")
        assert stamp == other and stamp[-2] == 1
        # На линии Сода отказывает последний узел слева от разрыва.
        # Его невязка зависит от двух рёбер с противоположной ориентацией.
        center = len(first["rho"]) // 2 - 1
        assert max(abs(first[k][center] - high[k][center]) for k in first) > 1e-5
        for mode in ("low", "on"):
            actual, values = one_step(mode, "mp5")
            assert actual == stamp
            for key, row in values.items():
                assert measurements.error_below(abs(row[center] - first[key][center]), 1e-12)
                # У двух соседей меняется поток через общее ребро. На расстоянии
                # двух рёбер и дальше всё поле должно остаться как в чистой MP5.
                error = max(abs(v - high[key][i]) for i, v in enumerate(row) if abs(i - center) > 1)
                assert measurements.error_below(error, 1e-12)
        print(f"OK two-sided stabilization on {backend}", flush=True)


def check_ssprk_snapshot(args, case, mesh):
    """Проверяет один и тот же снимок для смешивания SSPRK3 и для отката."""
    # Два отказа на первом шаге должны вернуть все компоненты U_n. Сравниваем
    # двоичный файл после ещё 15 шагов с независимым стартом с уже уменьшенным CFL.
    for backend, opts in single_backends(args):
        common = [args.aero, f"--input={case}", f"main:mesh={mesh}", *opts,
                  "main:time_scheme=ssprk3", "main:final_time=.04"]
        direct = case / f"ssprk-{backend}-direct"
        run([*common, f"--output={direct}", "main:stabilization=off", "main:cfl=1"])
        expected = (direct / "final.fields").read_bytes()
        for report in (0, 2):
            output = case / f"ssprk-{backend}-retry-{report}"
            log = run([*common, f"--output={output}", f"main:report_every={report}",
                       "main:stabilization=cfl", "cfl:cfl_init=4", "cfl:cfl_max=4",
                       "cfl:cfl_min=.01", "cfl:cfl_num_steps=100"])
            assert re.findall(r"^RETRY step (\d+) \| CFL (\S+) -> (\S+)", log, re.M) == [
                ("1", "4", "2"), ("1", "2", "1")], log
            assert (output / "final.fields").read_bytes() == expected, (backend, report)
        print(f"OK SSPRK3 bitwise recovery on {backend}", flush=True)


# Проверяет откат неудачного шага, изменение CFL и метки первого порядка.
def check(args, case):
    source = ROOT / "qa/cases/sod_1d"
    for path in source.glob("*.txt"):
        shutil.copyfile(path, case / path.name)
    shutil.copyfile(ROOT / "templates/cfl.txt", case / "cfl.txt")
    (case / "output.txt").write_text(
        "[all]\nfile=final.fields\nevery_time=.04\nlayout=global\nmulti=0\nformat=binary\nvariables=rho,ux,p,E\n"
    )
    (case / "gpu.txt").write_text("devices=0\n")
    archive = case / "sod.mdec"
    mesh = source / "grid.mesh"
    check_incident_edges(args, case, mesh)
    check_ssprk_snapshot(args, case, mesh)
    run([args.meshdec, mesh, archive, "--target-ranks=2", "--compress"])
    # Уменьшаем долю сетки master: узлы у разрыва обслуживает второй процесс.
    common = [f"--input={case}", "main:time_scheme=euler", "main:final_time=.04", "main:cfl=4",
              "cfl:cfl_init=4", "cfl:cfl_max=4", "cfl:cfl_num_steps=3", "main:report_every=2"]
    mpi = [args.mpiexec, "-n", "2", args.aero]
    # При смене порядка CFL возвращается к начальному. Даже без отчётов каждый
    # переход должен появиться в журнале ровно один раз на весь MPI-расчёт.
    log = run([*mpi, f"--input={case}", f"--output={case / 'mp-alpha'}", f"main:mesh={archive}",
               "main:time_scheme=euler", "main:final_time=.04", "main:reconstruction=mp5",
               "main:stabilization=cfl", "main:report_every=0",
               "main:steps_fo=2", "cfl:cfl_init=.125", "cfl:cfl_max=.5", "cfl:cfl_num_steps=1"])
    changes = [tuple(map(float, row)) for row in re.findall(r"^CFL (\S+) -> (\S+) \| MP alpha = (\S+)$", log, re.M)]
    expected = [(.125, .25, 3), (.25, .125, 4), (.125, .25, 3), (.25, .5, 1)]
    assert measurements.compare(changes, "==", expected), log
    for mode in ("off", "cfl", "low", "on"):
        reference = None
        for parallel in (False, True):
            dest = case / f"{mode}-{parallel}"
            cmd = mpi if parallel else [args.aero]
            opts = ["main:mpi_rank_weights=1,8"] if parallel else []
            if parallel and args.devices:
                opts += ["main:backend=gpu", f"gpu:devices={args.devices}"]
            cmd = [*cmd, *common, *opts, f"main:mesh={archive if parallel else mesh}", f"--output={dest}",
                   f"main:stabilization={mode}"]
            log = run(cmd, success=mode != "off")
            if mode == "off":
                assert "stage" in log and "RETRY step" not in log
                continue
            reductions = re.findall(r"^RETRY step (\d+) \| CFL (\S+) -> (\S+) \| failed nodes = [1-9]\d*$", log, re.M)
            assert reductions and measurements.compare(len(reductions), "==", log.count("RETRY step")), log
            assert all(measurements.compare(float(new), "==", float(old) / 2) for _, old, new in reductions), reductions
            # Строка после нормы энергии относится к отчёту за принятый шаг.
            counts = list(report_rows(log, r"^Stabilization .*failed since last report = (\d+)\s+first-order now = (\d+)"))
            assert counts and any(int(failed) for _, failed, _ in counts)
            assert measurements.compare(any(int(low) for _, _, low in counts), "==", mode in ("low", "on"))
            _, fields = binary_snapshot(dest / "final.fields")
            if reference is None:
                reference = counts, fields, reductions
            else:
                assert measurements.compare(reductions, "==", reference[2])  # Каждый отказ печатает только процесс 0.
                assert measurements.compare(counts, "==", reference[0])
                for key in fields:
                    assert measurements.error_below(max(abs(a-b) for a,b in zip(fields[key], reference[1][key])), 1e-11)
        if mode == "cfl":
            # Уменьшение CFL сообщается сразу, даже когда обычный отчёт отключён.
            log = run([args.aero, *common, f"main:mesh={mesh}", f"--output={case / 'quiet'}",
                       "main:stabilization=cfl", "main:report_every=0"])
            assert "CFL 4 -> 2 |" in log, log
            assert "CFL 4 -> 2" in log.splitlines() and "MP alpha" not in log and "mp_alpha" not in log, log
        print("OK stabilization", mode)
    check_boundary_retry(args, case, mesh, archive)


if __name__ == "__main__":
    parser = mpi_parser(__doc__)
    parser.add_argument("--devices", help="two comma-separated GPU IDs for the MPI run")
    with mpi_workspace("stabilization-") as tmp:
        check(parser.parse_args(), Path(tmp))
