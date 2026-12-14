"""Проверяет точность выходных зон и автоматическое чтение историй FW-H."""
import argparse
import shutil
import struct
from pathlib import Path

from fwh import COMMIT, plane
from mpi_common import ROOT, mpi_workspace
from mpi_geometry import run


def history(path):
    """Разбирает несжатую историю независимо от C++ и сохраняет точные метки времени."""
    data = path.read_bytes()
    assert data[:8] == b"AEROFH02"
    mode, = struct.unpack_from("<Q", data, 24)
    wind_bytes = 24 if (mode & 7) in (5, 6, 7) else 0
    counts = struct.unpack_from("<4Q", data, 104 + wind_bytes)
    location, columns = struct.unpack_from("<QQ", data, 136 + wind_bytes)
    offset = 152 + wind_bytes
    for _ in range(columns):
        length, = struct.unpack_from("<Q", data, offset)
        offset += 8 + length
    prefix = data[:offset]
    value_format = struct.Struct("<"+str(counts[location]*columns)+("f" if mode & 8 else "d"))
    frames = []
    while offset < len(data):
        stamp = data[offset:offset+16]
        step, = struct.unpack_from("<Q", stamp)
        values = value_format.unpack_from(data, offset+16)
        marker, = struct.unpack_from("<Q", data, offset+16+value_format.size)
        assert marker == COMMIT ^ step
        frames.append((stamp, values, data[offset+16+value_format.size:offset+24+value_format.size]))
        offset += 24+value_format.size
    return prefix, frames


def write_history64(path, prefix, frames):
    """Записывает кадры в несжатый эталонный файл с 64-битными значениями."""
    with path.open("wb") as file:
        file.write(prefix)
        for stamp, values, marker in frames:
            file.write(stamp + struct.pack(f"<{len(values)}d", *values) + marker)


def reference(out,label):
    """Сверяет значения с однократным округлением и строит точный binary64-эталон для fwh."""
    original, frames64 = history(out/f"{label}_64.fields")
    narrow, frames32 = history(out/f"{label}_32.fields")
    assert narrow[:24] == original[:24] and narrow[32:] == original[32:] and narrow[24] == original[24]+8
    assert len(frames64) == len(frames32) >= 3
    for (stamp, full, marker), (t, stored, end) in zip(frames64,frames32):
        assert stamp == t and marker == end
        fmt = "<"+str(len(full))+"f"
        assert stored == struct.unpack(fmt,struct.pack(fmt,*full))
    write_history64(out/f"{label}_expected.fields", original, frames32)


def check_overlap(out, command, backend, threads):
    """Сверяет перекрывающиеся ветви и вручную обрезанный эталон в независимых запусках FW-H."""
    prefix, frames = history(out/"both_expected.fields")
    samples = [(struct.unpack("<Qd", stamp)[1], values) for stamp, values, _ in frames]
    assert len(samples) >= 6

    def write_branch(name, rows):
        """Нумерует шаги внутри одной ветви. Физическое время задают сами строки."""
        write_history64(out/name, prefix, (
            (struct.pack("<Qd", step, time), values, struct.pack("<Q", COMMIT ^ step))
            for step, (time, values) in enumerate(rows)))

    def solve(label, paths, success=True):
        """Запускает один кусок, чтобы его допустимый интервал не ограничивался временем эталона."""
        cfg = out/"overlap.txt"
        cfg.write_text(f"[fwh]\nc0=1000\ndt=.0005\nterms=total,1/r,1/r2\nomp_ntr={threads}\n{backend}\n"
                       f"[surface {label}]\nmesh=../case/side.mesh\nnormals=mesh\n"
                       + "".join(f"history={path}\n" for path in paths)
                       + "[microphones]\na=1.2 .3 .7\nb=.1 1.2 .3\n")
        return run([*command, cfg], success=success)

    # Одинаковые времена в разных ветвях имеют заведомо разное давление в микрофонах.
    shifted = [(t, [v + i + 1 for v in values]) for i, (t, values) in enumerate(samples)]
    write_branch("old.fields", shifted)
    write_branch("restart.fields", shifted[2:])
    # Имитируем обрыв записи в том хвосте, который новый запуск заменит целиком.
    with (out/"restart.fields").open("ab") as file:
        file.write(b"\x00")
    write_branch("superseded.fields", shifted[4:])
    # Последний откат начинается между кадрами, пересекает две ветви и заканчивается раньше исходной.
    midway = (samples[2][0] + samples[3][0]) / 2
    latest = [(midway, samples[2][1])] + samples[3:-1]
    write_branch("latest.fields", latest)
    write_branch("trimmed.fields", samples[:2] + shifted[2:3] + latest)
    solve("trimmed", ["trimmed.fields"])
    solve("overlap", ["old.fields", "both_zip.fields", "restart.fields", "superseded.fields", "latest.fields"])
    for suffix in ("", "_1r", "_1r2"):
        assert (out/f"overlap{suffix}.tsv").read_bytes() == (out/f"trimmed{suffix}.tsv").read_bytes()

    # Повтор времени внутри файла по-прежнему является ошибкой. Откат возможен только на стыке.
    write_branch("unordered.fields", samples[:3] + samples[2:3])
    assert "must increase within a history file" in solve("unordered", ["unordered.fields"], success=False)
    assert "unfinished history tail" in solve("unfinished", ["restart.fields"], success=False)


def check(work,args):
    """Проверяет снимки, визуализацию, обе ширины и оба кодека в одном расчёте."""
    case = work/"case"
    shutil.copytree(ROOT/"qa/cases/wave_3d",case)
    plane(case/"side.mesh",0,15)
    (case/"gas.txt").write_text("gamma=1.4\nmach=.3\nmach_inf=0\np_inf=1\n")
    (case/"bc.txt").write_text("[xmin,xmax,ymin,ymax,zmin,zmax]\nbc_type novisc_wall\n")
    sources={"prim":"rho,ux,uy,uz,p","both":"fwh_1r,fwh_1r2","near":"fwh_1r2"}
    zones=[]
    for label,fields in sources.items():
        for name,choice in (("64",""),("32","precision=float32"),("zip","precision=float32\nzip=1"),
                            ("zstd","precision=float32\nzip=zstd")):
            zones.append(f"[{label}_{name}]\nsurface=side.mesh\nlocation=cell\nmulti=2\nvariables={fields}\n"
                         f"every_time=.002\n{choice}\nfile={label}_{name}.fields\n")
    for name in ("global","wall"):
        for packed in (0,1):
            extra="wall_label=ymin\nvariables=Cp" if name=="wall" else "variables=rho,p"
            zones.append(f"[{name}{packed}]\nfile={name}{packed}.fields\nlayout=global\nevery_steps=99\n"
                         f"precision=float32\nzip={packed}\nvisualization=vtk,tecplot\n{extra}\n")
    text="".join(zones)
    cfg=case/"output.txt"
    cfg.write_text(text)
    mpi=[args.mpiexec,"-n","2"] if args.mpi else []
    threads = 1 if args.no_openmp else 2
    cmd=[*mpi,args.aero,f"--input={case}",f"main:omp_threads={threads}","main:reconstruction=first_order"]
    if args.mpi:
        run([args.meshdec,case/"grid.mesh",case/"grid.mdec","--target-ranks=2"])
        cmd.append("main:mesh=grid.mdec")
    if args.gpu:
        (case/"gpu.txt").write_text("devices="+args.devices+"\n")
        cmd.append("main:backend=gpu")
    out=work/"out"
    run([*cmd,f"--output={out}","main:final_time=.012"])
    vis=args.aero.with_name("visfield"+args.aero.suffix)
    for name in ("global","wall"):
        for ext in ("vtk","plt"):
            assert (out/f"{name}0.{ext}").read_bytes()==(out/f"{name}1.{ext}").read_bytes()
    vtk=(out/"wall0.vtk").read_bytes()
    assert b"SCALARS Cp float " in vtk and b"SCALARS node_id double " in vtk and b" double\n" in vtk
    for ext,options in (("vtk",[]),("plt",["--transient"])):
        run([vis,case/"grid.mesh",out/"global1.fields",out/f"export.{ext}",*options])
        assert (out/f"global1.{ext}").read_bytes()==(out/f"export.{ext}").read_bytes()
    backend="backend=cuda\ndevices="+args.devices if args.gpu else "backend=cpu"
    for label in sources:
        reference(out,label)
        settings=out/"fwh.txt"
        terms="1/r2" if label=="near" else "total,1/r,1/r2"
        settings.write_text(f"[fwh]\nc0=1000\ndt=.0005\nterms={terms}\nomp_ntr={threads}\n{backend}\n"
                            +"".join(f"[surface s{k}]\nmesh=../case/side.mesh\nhistory={label}_{k}.fields\nnormals=mesh\n"
                                     for k in ("32","zip","zstd","expected"))+"[microphones]\na=1.2 .3 .7\nb=.1 1.2 .3\n")
        run([*mpi,args.fwh,settings])
        for suffix in (["_1r2"] if label=="near" else ["","_1r","_1r2"]):
            expected=(out/f"sexpected{suffix}.tsv").read_bytes()
            for kind in ("32","zip","zstd"):
                assert (out/f"s{kind}{suffix}.tsv").read_bytes()==expected
    # Меняем точность одной зоны и кодек другой. Для каждой нужен отдельный сегмент.
    split=work/"split"
    run([*cmd,f"--output={split}","main:final_time=.006"])
    cfg.write_text(text.replace("file=both_64.fields","precision=float32\nfile=both_64.fields")
                       .replace("zip=zstd\nfile=both_zstd.fields","zip=lzma\nfile=both_zstd.fields"))
    run([*cmd,f"--output={split}","main:final_time=.012","--recover"])
    next_file,=split.glob("resumed-*/both_64.fields")
    next_codec,=split.glob("resumed-*/both_zstd.fields")
    assert (split/"both_zstd.fields").read_bytes()[:8] == b"AEROFH04"
    assert next_codec.read_bytes()[:8] == b"AEROFH03"
    header32,tail=history(next_file)
    assert header32[24] & 8
    assert (out/"both_zip.fields").read_bytes()==(split/"both_zip.fields").read_bytes()
    # На одинаковом наборе отсчётов смена ширины между сегментами должна дать
    # тот же интеграл, что одна непрерывная история с точно расширенным хвостом.
    prefix,head=history(split/"both_64.fields")
    write_history64(split/"reference.fields", prefix, head+tail)
    mixed=split/"mixed.txt"
    mixed.write_text(f"[fwh]\nc0=1000\ndt=.0005\nterms=total,1/r,1/r2\nomp_ntr={threads}\n{backend}\n"
                     "[surface mixed]\nmesh=../case/side.mesh\nnormals=mesh\nhistory=both_64.fields\n"
                     f"history={next_file.relative_to(split).as_posix()}\n"
                     "[surface switched]\nmesh=../case/side.mesh\nnormals=mesh\nhistory=both_zstd.fields\n"
                     f"history={next_codec.relative_to(split).as_posix()}\n"
                     "[surface continuous]\nmesh=../case/side.mesh\nnormals=mesh\nhistory=both_zip.fields\n"
                     "[surface reference]\nmesh=../case/side.mesh\nnormals=mesh\nhistory=reference.fields\n"
                     "[microphones]\na=1.2 .3 .7\nb=.1 1.2 .3\n")
    run([*mpi,args.fwh,mixed])
    for suffix in ("","_1r","_1r2"):
        assert (split/f"mixed{suffix}.tsv").read_bytes()==(split/f"reference{suffix}.tsv").read_bytes()
        assert (split/f"switched{suffix}.tsv").read_bytes()==(split/f"continuous{suffix}.tsv").read_bytes()
    check_overlap(out, [*mpi,args.fwh], backend, threads)
    cfg.write_text(text.replace("precision=float32","precision=float16"))
    assert "precision must be" in run([*cmd,f"--output={work/'bad'}","main:final_time=0"],success=False)
    print("OK field precision: snapshots, visualizations, histories, FW-H and recovery",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("aero","fwh","meshdec"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--mpiexec",default="mpiexec")
    parser.add_argument("--mpi",action="store_true")
    parser.add_argument("--gpu",action="store_true")
    parser.add_argument("--no-openmp",action="store_true")
    parser.add_argument("--devices")
    args=parser.parse_args()
    if not args.devices:
        args.devices="0,1" if args.mpi else "0"
    elif not args.mpi:
        args.devices=args.devices.split(",")[0]
    with mpi_workspace("output-precision-") as directory:
        check(Path(directory),args)
