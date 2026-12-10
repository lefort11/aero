"""Проверяет zip основных полей, прямое чтение сжатой истории в FW-H и восстановление."""
import argparse
import io
import lzma
import shutil
import struct
import zlib
from pathlib import Path

from fwh import plane
from mpi_common import ROOT, mpi_workspace
from mpi_geometry import run, sparse_line


def unpack_stream(stream):
    """Распаковывает AEROLZMA независимо от Aero и проверяет CRC каждого блока."""
    data = bytearray()
    assert stream.read(12) == b"AEROLZMA\x01\0\0\0"
    while True:
        size, = struct.unpack("<I", stream.read(4))
        if not size:
            assert not stream.read(1)
            return data
        packed, crc = struct.unpack("<II", stream.read(8))
        raw = lzma.decompress(stream.read(5) + b"\xff"*8 + stream.read(packed), format=lzma.FORMAT_ALONE)
        assert len(raw) == size and zlib.crc32(raw) == crc
        data.extend(raw)


def unpack_snapshot(path):
    """Открывает обычный сжатый снимок целиком."""
    with path.open("rb") as stream:
        return unpack_stream(stream)


def check_global_blocks(work, args):
    """Сверяет общий MPI-снимок со вторым, неполным блоком в каждом столбце."""
    case = work/"global-blocks"
    shutil.copytree(ROOT/"qa/cases/sod_1d", case)
    sparse_line(case/"grid.mesh", 32786)
    (case/"bc.txt").write_text("[xmin]\nbc_type periodic\npair xmax\ntranslation 1 0 0\n")
    (case/"init.txt").write_text("initial_type formula\nrho=1+.04*cos(2*pi*x)\nux=.21\np=1\n")
    (case/"output.txt").write_text("".join(
        f"[{name}]\nfile={name}.fields\nlayout=global\nevery_steps=1\nvariables=E,rho,ux,p\nzip={zip_mode}\n"
        for name, zip_mode in (("packed", 1), ("raw", 0))))
    run([args.meshdec.resolve(), case/"grid.mesh", case/"grid.mdec", "--target-ranks=2"])
    out = case/"out"
    run(["mpiexec", "-n", "2", args.aero.resolve(), f"--input={case}", f"--output={out}",
         "main:backend=cpu", "main:mesh=grid.mdec", "main:reconstruction=first_order",
         "main:omp_threads=1", "main:final_time=0", "main:zip_queue_frames=1"])
    assert unpack_snapshot(out/"packed.fields") == (out/"raw.fields").read_bytes()


def compare_histories(directory, rows):
    """Проверяет биты всех пяти полей каждого кадра, включая неполный последний блок столбца."""
    with (directory/"packed.fields").open("rb") as packed, (directory/"raw.fields").open("rb") as raw:
        assert packed.read(8) == b"AEROFH03" and raw.read(8) == b"AEROFH02"
        # После фиксированной части заголовка следуют имена столбцов с их длинами.
        fixed = packed.read(144)
        assert fixed == raw.read(144)
        columns, = struct.unpack("<Q", fixed[-8:])
        for _ in range(columns):
            size = packed.read(8)
            assert raw.read(8) == size
            name = packed.read(struct.unpack("<Q", size)[0])
            assert raw.read(len(name)) == name
        sizes = [min(rows-i, 32768) for i in range(0,rows,32768)] * columns
        frames = 0
        while stamp := packed.read(16):
            start = packed.tell() - 16
            assert raw.read(16) == stamp
            span, = struct.unpack("<Q", packed.read(8))
            packed.seek(start + span - 8 - 8*len(sizes))
            ends = struct.unpack(f"<{len(sizes)}Q", packed.read(8*len(sizes)))
            marker = packed.read(8)
            begin = 24
            for n, end in zip(sizes, ends):
                packed.seek(start + begin)
                block = packed.read(end - begin)
                if len(block) != n*8:
                    planes = unpack_stream(io.BytesIO(block))
                    block = bytearray(8*n)
                    for byte in range(8):
                        block[byte::8] = planes[byte*n:(byte+1)*n]
                assert raw.read(n*8) == block
                begin = end
            assert raw.read(8) == marker
            packed.seek(start + span)
            frames += 1
        assert frames == 7 and not raw.read(1)


def compare_fwh(directory, case, args):
    """Сравнивает все отсчёты микрофонов из обычного и сжатого файлов на каждом исполнителе."""
    settings = directory/"fwh.txt"
    modes = [(args.fwh, False)]
    if args.gpu_fwh:
        modes.append((args.gpu_fwh, True))
    for program, gpu in modes:
        for distributed in ([False, True] if args.mpi else [False]):
            backend = "cuda" if gpu else "cpu"
            devices = f"devices={args.devices}\n" if gpu and distributed else ""
            settings.write_text(f"[fwh]\nc0=1500\nmach=0\ndt=.0002\nbackend={backend}\nomp_ntr=2\n{devices}"
                                + "".join(f"[surface {label}]\nmesh={case/'side.mesh'}\nhistory={label}.fields\nnormals=mesh\n"
                                          for label in ("raw", "packed", "zstd"))
                                + "[microphones]\nm1=1.6 .7 .8\nm2=.2 1.4 .3\n")
            run((["mpiexec", "-n", "2"] if distributed else []) + [program.resolve(), settings])
            result = (directory/"raw.tsv").read_bytes()
            assert len(result.splitlines()) > 10
            for label in ("packed", "zstd"):
                assert result == (directory/f"{label}.tsv").read_bytes()
            assert any(float(row.split()[1]) != 0 for row in result.splitlines()[1:])


def check(work, args):
    """Сверяет значения, кадры после рестарта и таблицы FW-H для одного расчёта."""
    case = work/"case"
    shutil.copytree(ROOT/"qa/cases/wave_3d", case)
    # В каждом столбце больше одного блока. Диапазон второго ранга пересекает границу блоков.
    plane(case/"side.mesh", 0, 183)
    (case/"gas.txt").write_text("gamma=1.4\nmach=.3\np_inf=1\n")
    (case/"bc.txt").write_text("[xmin,xmax,ymin,ymax,zmin,zmax]\nbc_type novisc_wall\n")
    zones = []
    for packed in (False, True):
        label = "packed" if packed else "raw"
        opt = "zip=1\n" if packed else ""
        zones.append(f"[wall_{label}]\nwall_label=ymin\nlayout=global\nfile=wall_{label}.fields\n"
                     f"variables=Cp\nevery_steps=1000\n{opt}")
        for kind, options in (("volume", "layout=global\nmulti=1\nvisualization=vtk,tecplot"),
                              ("local", "format=text"), ("slice", "surface=side.mesh\nlocation=cell")):
            zones.append(f"[{kind}_{label}]\nfile={kind}_{label}.fields\nvariables=rho,p\nevery_steps=1000\n"
                         f"{options}\n{opt}")
    for label, codec in (("raw", "0"), ("packed", "lzma"), ("zstd", "zstd")):
        zones.append(f"[{label}]\nsurface=side.mesh\nlocation=cell\nmulti=2\nfile={label}.fields\n"
                     f"variables=rho,ux,uy,uz,p\nevery_time=.001\nzip={codec}\n")
    (case/"output.txt").write_text("".join(zones))
    out = work/"out"
    cmd = [args.aero.resolve(), f"--input={case}", "main:reconstruction=first_order", "main:omp_threads=2"]
    if args.gpu:
        (case/"gpu.txt").write_text("devices=" + (args.devices if args.mpi else args.devices.split(",")[0]) + "\n")
        cmd.append("main:backend=gpu")
    if args.mpi:
        run([args.meshdec.resolve(), case/"grid.mesh", case/"grid.mdec", "--target-ranks=2"])
        cmd = ["mpiexec", "-n", "2", *cmd, "main:mesh=grid.mdec"]
    log = run([*cmd, f"--output={out}", "main:final_time=.006"])
    if args.gpu:
        assert "Active backend = CUDA" in log or "Active backend = HIP" in log, log
    for label, tag in (("packed", b"AEROFH03"), ("zstd", b"AEROFH04")):
        with (out/f"{label}.fields").open("rb") as f:
            assert f.read(8) == tag
        assert (out/f"{label}.fields").stat().st_size < (out/"raw.fields").stat().st_size
    compare_histories(out, 183**2)
    for ext in ("fields", "vtk", "plt"):
        raw, = out.glob(f"volume_raw_*.{ext}")
        packed, = out.glob(f"volume_packed_*.{ext}")
        assert raw.read_bytes() == (unpack_snapshot(packed) if ext == "fields" else packed.read_bytes())
    assert (out/"slice_raw.fields").read_bytes() == unpack_snapshot(out/"slice_packed.fields")
    assert (out/"wall_raw.fields").read_bytes() == unpack_snapshot(out/"wall_packed.fields")
    locals_ = list(out.rglob("local_raw.fields"))
    assert len(locals_) == (2 if args.mpi else 1)
    for raw in locals_:
        assert raw.read_bytes() == unpack_snapshot(raw.with_name("local_packed.fields"))
    compare_fwh(out, case, args)
    vis = args.aero.resolve().with_name("visfield" + args.aero.suffix)
    # VTK сохраняет двоичные значения, шаг и время. Сверяем каждый кадр и неполные блоки.
    for frame in range(7):
        for label in ("raw", "packed", "zstd"):
            run([vis, case/"side.mesh", out/f"{label}.fields", out/f"{label}.vtk", "--frame", frame])
        reference = (out/"raw.vtk").read_bytes()
        for label in ("packed", "zstd"):
            assert reference == (out/f"{label}.vtk").read_bytes()

    split = work/"split"
    run([*cmd, f"--output={split}", "main:final_time=.003"])
    torn = work/"torn"
    shutil.copytree(split, torn)
    run([*cmd, f"--output={split}", "main:final_time=.006", "--recover"])
    for label in ("packed", "zstd"):
        assert (split/f"{label}.fields").read_bytes() == (out/f"{label}.fields").read_bytes()
    # Обрыв внутри последнего кадра оставляет доступными все предыдущие.
    original = (torn/"packed.fields").read_bytes()[:-15]
    (torn/"packed.fields").write_bytes(original)
    assert "incomplete" in run([vis, case/"side.mesh", torn/"packed.fields", torn/"last.vtk"])
    run([*cmd, f"--output={torn}", "main:final_time=.006", "--recover"])
    segment, = torn.glob("resumed-*/packed.fields")
    assert segment.is_file() and (torn/"packed.fields").read_bytes() == original

    # Кадр из пяти столбцов занимает 1,28 МиБ. Сверяем границу очереди в один
    # кадр и случай, когда для кадра целиком не хватает разрешённой памяти.
    for mib in (1, 2):
        limited = work/f"limited-{mib}"
        run([*cmd, f"--output={limited}", "main:final_time=.006", "main:zip_queue_frames=1",
             f"main:zip_queue_mib={mib}"])
        assert (limited/"packed.fields").read_bytes() == (out/"packed.fields").read_bytes()

    # Ошибка фоновой публикации финального кадра должна дойти до всех рангов до recovery.
    failed = work/"failed"
    failed.mkdir()
    existing = failed/"busy.fields"
    existing.write_bytes(b"occupied")
    (case/"output.txt").write_text("[busy]\nsurface=side.mesh\nlocation=cell\nmulti=2\nfile=busy.fields\n"
                                   "variables=rho,p\nevery_time=.001\nzip=1\n")
    log = run([*cmd, f"--output={failed}", "main:final_time=0"], success=False)
    assert "busy.fields" in log and "Completed " not in log, log
    assert existing.read_bytes() == b"occupied" and not list(failed.glob("recovery-*.bin"))
    if args.mpi and not args.gpu:
        check_global_blocks(work, args)
    print("OK zip: snapshots, history, visualization, FW-H, queue limits, failure and recovery")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aero", "meshdec", "fwh", "gpu-fwh"):
        parser.add_argument("--"+name, type=Path, required=name != "gpu-fwh")
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--devices", default="0,1")
    with mpi_workspace("output-zip-") as work:
        check(Path(work), parser.parse_args())
