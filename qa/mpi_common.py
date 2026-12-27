"""Общие параметры запуска MPI-проверок и их временные каталоги."""

import argparse
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def program(name):
    """По умолчанию используем программы из bin последней сборки."""
    directory = Path(os.environ.get("AERO_BIN", ROOT / "bin"))
    return directory.resolve() / (name + (".exe" if os.name == "nt" else ""))


def check_backend(log, gpu, *, ranks=None, device=None, expected=None):
    """Проверяет фактический исполнитель, при необходимости число рангов и номер карты."""
    match = re.search(
        r"(?m)^Active backend = (CPU|CUDA|HIP)(?: device (\d+)| \(MPI\), processes = (\d+))?\s*$",
        log,
    )
    if (not match or (match[1] != "CPU") != gpu
            or (expected is not None and match[1] != expected)
            or (ranks is not None and int(match[3] or 1) != ranks)
            or (device is not None and match[2] != str(device))):
        raise AssertionError(f"Исполнитель не подтверждён (GPU={gpu}, рангов={ranks}, карта={device})\n{log}")


def check_run_backend(args, log, success):
    """Для явного выбора исполнителя проверяет также ожидаемый останов после начала расчёта."""
    if "--geometry-only" in args:
        return
    for arg in reversed(args):
        if isinstance(arg, str) and arg.startswith(("main:backend=", "main.txt:backend=")):
            # Отказы чтения постановки происходят до выбора устройства.
            if success or "Active backend =" in log or "pseudo-step limit reached" in log:
                check_backend(log, arg.split("=", 1)[1] != "cpu")
            return


def report_rows(log, pattern):
    """Сопоставляет строку внутри каждого блока с номером принятого шага."""
    headers = list(re.finditer(r"(?m)^STEP (\d+)  \|", log))
    for i, header in enumerate(headers):
        end = headers[i+1].start() if i+1 < len(headers) else len(log)
        row = re.search(pattern, log[header.end():end], re.M)
        if row:
            yield (header[1], *row.groups())


def mpi_parser(description, *, require_programs=False):
    """Добавляет пути к солверу, декомпозеру и программе запуска MPI."""
    parser = argparse.ArgumentParser(description=description)
    for name in ("aero", "meshdec"):
        # Часть сценариев требует явно выбрать сборку, например при проверке нескольких GPU.
        default = None if require_programs else program(name)
        parser.add_argument("--" + name, type=Path, required=require_programs, default=default)
    parser.add_argument("--mpiexec", default="mpiexec")
    return parser


def backend_parser(description, *, single_device=False, devices="0", require_programs=False):
    """Добавляет общие переключатели MPI/GPU и прежний формат идентификаторов карт."""
    parser = mpi_parser(description, require_programs=require_programs)
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    if single_device:
        parser.add_argument("--device", type=int, default=0)
    else:
        parser.add_argument("--devices", default=devices, help="Local GPU ids, e.g. 0,1 for two MPI ranks")
    return parser


def fwh_parser(description, *, devices="0"):
    """Дополняет обязательные пути расчёта и MPI путём к FW-H и выбором OpenMP."""
    parser = backend_parser(description, devices=devices, require_programs=True)
    parser.add_argument("--fwh", type=Path, required=True)
    parser.add_argument("--no-openmp", action="store_true")
    return parser


def fwh_arguments(description, *, empty_default=False):
    """Выбирает одну карту без MPI и две с MPI, сохраняя правило пустой строки формата."""
    args = fwh_parser(description, devices=None).parse_args()
    if args.devices is None or (empty_default and not args.devices):
        args.devices = "0,1" if args.mpi else "0"
    elif not args.mpi:
        args.devices = args.devices.split(",")[0]
    return args


def verify_mpi_cases(description, prefix, regular, sparse):
    """Запускает обычную и разреженную задачи с одними путями к программам."""
    args = mpi_parser(description).parse_args()
    with mpi_workspace(prefix) as work:
        programs = (args.aero.resolve(), args.meshdec.resolve(), args.mpiexec)
        regular(Path(work) / "case", *programs)
        sparse(Path(work) / "sparse", *programs)


def backend_modes(args, *, reference=False, mpi_first=False):
    """Выдаёт пары (GPU, MPI) в порядке сценария, опционально с эталоном CPU."""
    if reference:
        yield False, False
    if mpi_first and args.mpi:
        yield False, True
    if args.gpu:
        yield True, False
    if not mpi_first and args.mpi:
        yield False, True
    if args.gpu and args.mpi and "," in args.devices:
        yield True, True


def backend_command(args, command, ranks, gpu, archives=(), *, fixed_partition=False):
    """Готовит запуск MPI с архивами и картами. fixed_partition закрепляет равные веса рангов."""
    if ranks > 1:
        command = [args.mpiexec, "-n", str(ranks), *command, *archives]
        # Калибровка карт может дать другие границы агрегатов multigrid.
        # Для сопоставления промежуточных шагов воспроизводим разбиение CPU.
        if fixed_partition and gpu:
            command.append("main:mpi_rank_weights=" + ",".join(["1"]*ranks))
    if gpu:
        devices = args.devices if ranks > 1 else args.devices.split(",")[0]
        command = [*command, "main:backend=gpu", "gpu:devices=" + devices]
    return command


def prepare_backends(case, args, run, *, always_device=False):
    """Готовит grid.mdec на два ранга и gpu.txt для первой карты в каталоге case."""
    if args.mpi:
        run([args.meshdec, case / "grid.mesh", case / "grid.mdec", "--target-ranks=2"])
    if args.gpu or always_device:
        device = args.device if hasattr(args, "device") else args.devices.split(",")[0]
        (case / "gpu.txt").write_text(f"devices={device}\n")


def mpi_workspace(prefix):
    """Выделяет отдельный каталог для входов и результатов одного сценария."""
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    return TemporaryDirectory(prefix=prefix, dir=build)
