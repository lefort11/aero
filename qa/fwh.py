"""Сверяет сумму шести поверхностей FW-H с давлением аналитического точечного источника."""
import argparse
import math
import shutil
import struct
from pathlib import Path

from mpi_common import ROOT, mpi_workspace
from mpi_geometry import run

MICROPHONES = [(1.6, .7, .8), (-.35, 1.15, .95)]
CENTER = (.5, .5, .5)
FREQUENCY = 5.2
RHO = 1.4
COMMIT = 0x31444e454d524641


def plane(path, face, n):
    """Пишет квадратную грань куба со штатной топологией и возвращает центры и узлы."""
    axis, side = divmod(face, 2)

    # Возвращает координаты узла с индексами i и j.
    def coordinates(i, j):
        xyz = list(CENTER)
        xyz[axis] += .22 * (2*side-1)
        xyz[(axis+1) % 3] += .44*(i/n-.5)
        xyz[(axis+2) % 3] += .44*(j/n-.5)
        return xyz

    nodes = [coordinates(i, j) for j in range(n+1) for i in range(n+1)]
    centers = [coordinates(i+.5, j+.5) for j in range(n) for i in range(n)]
    faces, incidence, rows, signs = {}, [], [], []
    for j in range(n):
        for i in range(n):
            a = j*(n+1)+i
            ring = (a, a+1, a+n+2, a+n+1)
            for x, y in zip(ring, ring[1:]+ring[:1]):
                edge = tuple(sorted((x, y)))
                if edge not in faces:
                    faces[edge] = len(faces)
                    incidence.append(0)
                k = faces[edge]
                rows.append(k)
                signs.append(1 if x < y else -1)
                incidence[k] += 1
    rim = [k for k, count in enumerate(incidence) if count == 1]
    with path.open("w") as out:
        print("AEROMESH 3 TEXT\nDIMENSION 2", file=out)
        print("COUNTS", len(nodes), len(faces), 2*len(faces), len(centers), len(rows), len(rim), 1, file=out)
        for label, coords in zip("XYZ", zip(*nodes)):
            print(label, *coords, file=out)
        print("FACE_OFFSETS", *range(0, 2*len(faces)+1, 2), file=out)
        print("FACE_NODES", *(v for edge in faces for v in edge), file=out)
        print("CELL_OFFSETS", *range(0, len(rows)+1, 4), file=out)
        print("CELL_FACES", *rows, file=out)
        print("CELL_ORIENTATIONS", *signs, file=out)
        print("BOUNDARY_FACES", *rim, file=out)
        print("BOUNDARY_PATCH", *([0]*len(rim)), file=out)
        print('PATCH_NAMES "rim"\nEND', file=out)
    return nodes if face % 2 else centers


def potential(x, t, wind):
    """Запаздывающий потенциал монополя. Акустическое время решает |r−U*T| = c*T при c=1."""
    r = [a-b for a, b in zip(x, CENTER)]
    b = 1 - sum(u*u for u in wind)
    along = sum(a*u for a, u in zip(r, wind))
    s = math.sqrt(along*along + b*sum(a*a for a in r))
    return math.sin(FREQUENCY*(t-(s-along)/b))/s


def harmonic(x, t, wind):
    """Независимо дифференцирует потенциал по координатам и времени для получения u′, p′."""
    h = 2.e-6
    v = []
    for d in range(3):
        hi, lo = list(x), list(x)
        hi[d] += h
        lo[d] -= h
        v.append((potential(hi, t, wind)-potential(lo, t, wind))/(2*h))
    temporal = (potential(x, t+h, wind)-potential(x, t-h, wind))/(2*h)
    p = -RHO*(temporal+sum(a*b for a, b in zip(v, wind)))
    return (p, *v, p)


def header(path, location, count, linear, rho_inf, p_inf):
    """Сверяет метаданные от настоящего солвера, возвращает заголовок для аналитической истории."""
    with path.open("rb") as f:
        assert f.read(8) == b"AEROFH02"
        rho, p, mode, dim = struct.unpack("<ddQQ", f.read(32))
        assert (rho, mode, dim) == (rho_inf, int(linear), 2) and abs(p-p_inf) < 1.e-14
        f.read(64)
        counts = struct.unpack("<4Q", f.read(32))
        loc, cols = struct.unpack("<QQ", f.read(16))
        assert loc == location and counts[loc] == count
        names = [f.read(struct.unpack("<Q", f.read(8))[0]).decode() for _ in range(cols)]
        assert names == ["rho", "ux", "uy", "uz", "p"]
        length = f.tell()
        f.seek(0)
        return f.read(length)


def synthetic(path, prefix, points, wind, linear, rho_inf, p_inf):
    """Генерирует неравномерную сетку времени. Пространственные производные считаются только для двух фаз."""
    phases = [(harmonic(x, 0., wind), harmonic(x, math.pi/(2*FREQUENCY), wind)) for x in points] if linear else []
    field = struct.Struct(f"<{len(points)}d")
    with path.open("wb") as out:
        out.write(prefix)
        for step in range(151):
            t = .02*step + (.002 if step % 2 else 0.)
            out.write(struct.pack("<Qd", step, t))
            sine, cosine = math.sin(FREQUENCY*t), math.cos(FREQUENCY*t)
            for col in range(5):
                if linear:
                    data = [a[col]*cosine+b[col]*sine for a, b in phases]
                else:
                    data = [(rho_inf, *wind, p_inf)[col]] * len(points)
                out.write(field.pack(*data))
            out.write(struct.pack("<Q", COMMIT ^ step))


def check_history_cache(work, args, points):
    """Сверяет блочный и обычный форматы на нескольких блоках интеграла и двух точностях."""
    count = len(points)
    prefix = header(work/"history"/"s0.fields", 3, count, True, RHO, 1.)
    sections = []
    for k, kind in enumerate(("f", "d")):
        # AEROFH03 допускает несжатый блок, если его длина равна длине исходных чисел.
        field = struct.Struct(f"<{count}{kind}")
        data = bytearray(prefix)
        if kind == "f":
            data[24] |= 8
        offsets = [24 + field.size*(j+1) for j in range(5)]
        for mode in ("plain", "blocked"):
            path = work/f"{mode}{k}.fields"
            with path.open("wb") as file:
                file.write((b"AEROFH03" if mode == "blocked" else b"AEROFH02") + data[8:])
                for step in range(256*k, 256*(k+1)):
                    file.write(struct.pack("<Qd", step, .01*step))
                    if mode == "blocked":
                        file.write(struct.pack("<Q", offsets[-1]+48))
                    for j in range(5):
                        file.write(field.pack(*(math.sin(.01*step+j+.02*i) for i in range(count))))
                    if mode == "blocked":
                        file.write(struct.pack("<5Q", *offsets))
                    file.write(struct.pack("<Q", COMMIT ^ step))
    for mode in ("plain", "blocked"):
        sections.append(f"[surface {mode}]\nmesh=s0.mesh\nnormals=mesh\n"
                        f"history={mode}0.fields\nhistory={mode}1.fields\n")
    config = work/"cache.txt"
    config.write_text(f"[fwh]\nc0=1\ndt=.03\nblock_mib=1\nomp_ntr={1 if args.no_openmp else 3}\n" +
                      "".join(sections) + "[microphones]\nm=1.4 .75 .9\n")
    log = run([args.fwh, config])
    assert "cache " in log, log
    for stage in ("Opening", "Indexing"):
        for pct in ("0.00%", "100.00%"):
            assert f"{stage} blocked0.fields {pct}" in log, log
    assert "overall 100% | saved blocked.tsv" in log, log
    expected = (work/"plain.tsv").read_bytes()
    assert expected == (work/"blocked.tsv").read_bytes()
    scratch = work/"scratch files"
    scratch.mkdir()
    marker = scratch/"fwh-1.fields"
    marker.write_bytes(b"keep")
    for ranks in ([1, 2] if args.mpi else [1]):
        command = ([args.mpiexec, "-n", "2"] if ranks == 2 else []) + [args.fwh, config]
        log = run(command + ["--scratch", scratch])
        assert "Scratch: 4 histories" in log
        assert any("Opening history:" in line and "blocked0.fields" in line for line in log.splitlines())
        assert list(scratch.iterdir()) == [marker] and marker.read_bytes() == b"keep"
        assert (work/"plain.tsv").read_bytes() == (work/"blocked.tsv").read_bytes()
        if ranks == 1:
            assert expected == (work/"blocked.tsv").read_bytes()
    if args.gpu_fwh:
        # Малый лимит вынуждает повторное заполнение буферов и обработку неполного последнего блока.
        device = args.devices.split(",")[0]
        config.write_text(config.read_text().replace("[fwh]", f"[fwh]\nbackend=gpu\ndevice={device}"))
        log = run([args.gpu_fwh, config])
        assert "CUDA pipeline" in log or "HIP pipeline" in log, log
        assert (work/"plain.tsv").read_bytes() == (work/"blocked.tsv").read_bytes()
    print("OK FW-H history cache, float32 + float64, scratch")


def check_full_flux(work, args, points):
    """Проверяет квадратичный поток rho*u² по одной открытой грани при ненулевой скорости в истории Euler."""
    original=work/"history"/"s0.fields"
    prefix=header(original,3,len(points),False,1.,1./1.4)
    with (work/"flux.fields").open("wb") as out:
        out.write(prefix)
        for step in range(31):
            t=.1*step
            out.write(struct.pack("<Qd",step,t))
            for value in (1.,.2+.3*t,0.,0.,1./1.4+.4*t):
                out.write(struct.pack("<d",value)*len(points))
            out.write(struct.pack("<Q",COMMIT^step))
    mic=(1.4,.75,.9)
    config=work/"flux.txt"
    config.write_text(f"[fwh]\nc0=1\ndt=.07\nomp_ntr={1 if args.no_openmp else 2}\n[surface flux]\nmesh=s0.mesh\n"
                      "history=flux.fields\nnormals=mesh\n[microphones]\nm=1.4 .75 .9\n")
    run([args.fwh,config])
    area=.44**2/len(points)
    with (work/"flux.tsv").open() as table:
        assert table.readline().split()==["t","p_prime_m"]
        for line in table:
            time,p=map(float,line.split())
            expected=0.
            for x in points:
                r=math.dist(mic,x)
                emission=time-r
                u=.2+.3*emission
                loading=.4*emission+u*u
                rate=.4+2*u*.3
                cosine=(mic[0]-x[0])/r
                expected+=area/(4*math.pi*r)*(.3+cosine*(rate+loading/r))
            assert abs(p-expected)<1.e-13,(time,p,expected)
    print("OK FW-H full Euler mass and momentum flux",flush=True)


def check(work, args, wind, linear):
    """Проверяет таблицы каждого куска и сумму в двух микрофонах для всех выбранных исполнителей."""
    work.mkdir()
    case = work/"case"
    shutil.copytree(ROOT/"qa/cases/wave_3d", case)
    points = [plane(work/f"s{k}.mesh", k, 12) for k in range(6)]
    zones = [f"[s{k}]\nsurface=../s{k}.mesh\nlocation={'node' if k%2 else 'cell'}\n"
             f"variables=rho,ux,uy,uz,p\nfile=s{k}.fields\nevery_time=.01\nmulti=2\n" for k in range(6)]
    (case/"output.txt").write_text("".join(zones))
    # Для Euler p_inf получается из rho_inf/(gamma*mach²); в Linear опора берётся из linear.txt.
    (case/"gas.txt").write_text("gamma=1.4\nmach=1\nmach_inf=0\n")
    (case/"linear.txt").write_text(f"rho0={RHO}\np0=1\nux0={wind[0]}\nuy0={wind[1]}\nuz0={wind[2]}\n")
    rho_inf, p_inf = (RHO, 1.) if linear else (1., 1./1.4)
    init = (0., 0., 0., 0., 0.) if linear else (rho_inf, *wind, p_inf)
    (case/"init.txt").write_text("initial_type=formula\n"+"".join(
        f"{name}={value}\n" for name,value in zip(("rho","ux","uy","uz","p"),init)))
    run([args.aero, f"--input={case}", f"--output={work/'history'}", "main:final_time=0",
         "main:reconstruction=first_order", "main:Equations="+("Linear" if linear else "Euler")])
    for k, coords in enumerate(points):
        path = work/"history"/f"s{k}.fields"
        prefix = header(path, 0 if k%2 else 3, len(coords), linear, rho_inf, p_inf)
        synthetic(path, prefix, coords, wind, linear, rho_inf, p_inf)
    # Обёртка .submesh с прямой нумерацией той же поверхности проверяет чтение встроенной геометрии.
    n = len(points[1])
    mapping = f"AEROSLICE 1\n{'0'*64} {n} {n}\n"+"".join(f"{i} {i} 0\n" for i in range(n))
    (work/"s1.submesh").write_bytes(mapping.encode()+(work/"s1.mesh").read_bytes())
    common = ("[fwh]\nc0=1\n"+"mach="+str(math.sqrt(sum(u*u for u in wind)))+"\n"
              +"direction="+" ".join(map(str,wind))+f"\ndt=.025\nomp_ntr={1 if args.no_openmp else 2}\n")
    sections = "".join(f"[surface f{k}]\nmesh=s{k}.{'submesh' if k==1 else 'mesh'}\n"
                       f"history=history/s{k}.fields\ninside=.5 .5 .5\n" for k in range(6))
    sections += "[microphones]\n"+"".join(f"m{k}="+" ".join(map(str,x))+"\n" for k,x in enumerate(MICROPHONES))
    config = work/"fwh.txt"
    modes = [(args.fwh, False, False)]
    if args.mpi:
        modes.append((args.fwh, False, True))
    if args.gpu_fwh:
        modes.append((args.gpu_fwh, True, False))
        if args.mpi and "," in args.devices:
            modes.append((args.gpu_fwh, True, True))
    baseline = None
    for program,gpu,mpi in modes:
        backend = "gpu" if gpu else "cpu"
        selected = args.devices if mpi else args.devices.split(",")[0]
        devices = f"devices={selected}\n" if gpu else ""
        config.write_text(common+f"backend={backend}\n"+devices+sections)
        log = run(([args.mpiexec,"-n","2"] if mpi else [])+[program,config])
        labels = ("CUDA", "HIP") if gpu else ("CPU",)
        assert any(f"FW-H {label}, MPI ranks = {2 if mpi else 1}" in log for label in labels), log
        pieces = []
        for k in range(6):
            with (work/f"f{k}.tsv").open() as out:
                assert out.readline().split() == ["t","p_prime_m0","p_prime_m1"]
                pieces.append([list(map(float,line.split())) for line in out])
        assert len(pieces[0])>40 and all(len(piece)==len(pieces[0]) for piece in pieces)
        if baseline:
            for k,(a,b) in enumerate(zip(pieces,baseline)):
                delta=max((abs(p-q),p,q) for l,r in zip(a,b) for p,q in zip(l,r))
                assert delta[0]<2.e-11, (backend,mpi,k,delta)
        baseline = pieces
        worst = 0.
        for m,x in enumerate(MICROPHONES):
            error = energy = 0.
            for rows in zip(*pieces):
                t = rows[0][0]
                assert all(row[0]==t for row in rows)
                result = sum(row[1+m] for row in rows)
                expected = harmonic(x,t,wind)[-1] if linear else 0.
                error += (result-expected)**2
                energy += expected**2
            worst = max(worst,math.sqrt(error/(energy or 1.)))
        assert worst < (0.012 if linear else 1.e-12), (wind,backend,mpi,worst)
        print(f"OK FW-H M={math.sqrt(sum(u*u for u in wind)):.3f}, {backend}, ranks={2 if mpi else 1}, error={worst:.5g}",flush=True)
    if not linear:
        check_full_flux(work,args,points[0])
    elif not any(wind):
        check_history_cache(work,args,points[0])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aero",type=Path,required=True)
    parser.add_argument("--fwh",type=Path,required=True)
    parser.add_argument("--gpu-fwh",type=Path)
    parser.add_argument("--no-openmp",action="store_true")
    parser.add_argument("--mpi",action="store_true")
    parser.add_argument("--mpiexec",default="mpiexec")
    parser.add_argument("--devices",default="0,1")
    options=parser.parse_args()
    with mpi_workspace("fwh-") as directory:
        for i,(velocity,linear) in enumerate([((0.,0.,0.),True),((.24,-.12,.08),True),((0.,0.,0.),False)]):
            check(Path(directory)/str(i),options,velocity,linear)
