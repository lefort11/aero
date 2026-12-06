"""Проверяет историю на независимой поверхности и на срезе, включая MPI, CUDA и продолжение."""
import math
import os
import shutil
import struct
from pathlib import Path

from mpi_common import ROOT, mpi_parser, mpi_workspace
from mpi_fields import binary_snapshot
from mpi_geometry import run


def history(path, dimension=2):
    """Независимо от C++ читает заголовок и все завершённые временные слои."""
    with path.open("rb") as f:
        def word():
            return struct.unpack("<Q", f.read(8))[0]
        assert f.read(8) == b"AEROFH02"
        assert struct.unpack("<ddQ", f.read(24)) == (1., 1., 0)
        assert word() == dimension
        digest = f.read(64)
        counts = struct.unpack("<4Q", f.read(32))
        location, columns = word(), word()
        names = [f.read(word()).decode() for _ in range(columns)]
        frames = []
        while raw := f.read(16):
            step, time = struct.unpack("<Qd", raw)
            n = counts[location]
            fields = {name: struct.unpack(f"<{n}d", f.read(8*n)) for name in names}
            assert word() == 0x31444e454d524641 ^ step
            frames.append((step, time, fields))
        return digest, location, frames


def check_volume_cells(work,args):
    """Проверяет поиск в тетраэдре, пирамиде, призме, гексаэдре и в двумерной задаче."""
    for dim,base in ((3,"wave_3d"),(2,"momentum_2d")):
        case=work/f"geometry{dim}"
        shutil.copytree(ROOT/"qa/cases"/base,case)
        with (case/"gas.txt").open("a") as gas:
            gas.write("\nrho_inf=1\np_inf=1\n")
        if dim==3:
            shutil.copyfile(ROOT/"qa/cases/mixed_3d/grid.mesh",case/"grid.mesh")
            (case/"bc.txt").write_text("[outer,wall]\nbc_type novisc_wall\n")
            # Четыре точки внутри четырёх разных типов объёмных ячеек.
            words=(case/"grid.mesh").read_text().split()
            xyz=[list(map(float,words[words.index(k)+1:words.index(k)+13])) for k in "XYZ"]
            points=[tuple(sum(axis[i] for i in ids)/len(ids) for axis in xyz)
                    for ids in ((4,5,6,7,8),(4,5,8,9),tuple(range(8)),(1,2,10,5,6,11))]
            surface="AEROMESH 3 TEXT\nDIMENSION 2\nCOUNTS 4 5 10 2 6 4 1\n"
            for d,axis in enumerate("XYZ"):
                surface+=axis+" "+" ".join(str(p[d]) for p in points)+"\n"
            surface+=("FACE_OFFSETS 0 2 4 6 8 10\nFACE_NODES 0 1 1 2 2 0 2 3 3 0\n"
                      "CELL_OFFSETS 0 3 6\nCELL_FACES 0 1 2 2 3 4\nCELL_ORIENTATIONS 1 1 1 -1 1 1\n"
                      'BOUNDARY_FACES 0 1 3 4\nBOUNDARY_PATCH 0 0 0 0\nPATCH_NAMES "rim"\nEND\n')
            location="node"
        else:
            (case/"bc.txt").write_text("[xmin,xmax,ymin,ymax]\nbc_type novisc_wall\n")
            surface=("AEROMESH 3 TEXT\nDIMENSION 1\nCOUNTS 2 2 2 1 2 2 1\n"
                     "X .13 .73\nY .17 .41\nZ 0 0\nFACE_OFFSETS 0 1 2\nFACE_NODES 0 1\n"
                     "CELL_OFFSETS 0 2\nCELL_FACES 0 1\nCELL_ORIENTATIONS -1 1\n"
                     'BOUNDARY_FACES 0 1\nBOUNDARY_PATCH 0 0\nPATCH_NAMES "ends"\nEND\n')
            points=[(.43,.29,0)]
            location="cell"
        (case/"surface.mesh").write_text(surface)
        velocity="ux=0\nuy=0\n"+("uz=0\n" if dim==3 else "")
        (case/"init.txt").write_text("initial_type formula\nrho=1+x+.5*y+.25*z\np=1\n"+velocity)
        (case/"output.txt").write_text(f"[s]\nsurface=surface.mesh\nlocation={location}\nfile=s.fields\n"
                                       "variables=rho\nevery_time=.001\nmulti=2\n")
        dest=case/"out"
        run([args.aero,f"--input={case}",f"--output={dest}","main:final_time=0","main:reconstruction=first_order"])
        frame,=history(dest/"s.fields",dim-1)[2]
        assert all(abs(q-(1+x+.5*y+.25*z))<2.e-13 for q,(x,y,z) in zip(frame[2]["rho"],points))


def check_surface_averages(case, work, aero):
    """Сверяет кадры средних по полным окнам с нумерованными снимками, в том числе после перезапуска."""
    zones = []
    for mode in (0, 1, 2):
        zones.append(f"[avg{mode}]\nsurface=panel.mesh\nfile=avg{mode}.fields\nmulti={mode}\n"
                     "variables=rho\nzone=avg\nint=.002\nevery_time=.001\ntmax=.004\n")
    (case/"output.txt").write_text("".join(zones))
    command = [aero, f"--input={case}", "main:reconstruction=first_order"]
    directory = work/"averages"
    run([*command, f"--output={directory}", "main:final_time=.004"])
    frames = history(directory/"avg2.fields")[2]
    assert [t for _, t, _ in frames] == [.002, .004]
    snapshots = sorted(directory.glob("avg1_*.fields"))
    assert len(snapshots) == len(frames)
    assert binary_snapshot(directory/"avg0.fields") == binary_snapshot(snapshots[0])
    for path, (step, t, fields) in zip(snapshots, frames):
        meta, data = binary_snapshot(path)
        assert meta[-2:] == (step, t) and fields == data
    split = work/"avg-restart"
    run([*command, f"--output={split}", "main:final_time=.002"])
    run([*command, f"--output={split}", "main:final_time=.004", "--recover"])
    assert history(split/"avg2.fields")[2] == frames


def check(work, args):
    case = work / "input"
    shutil.copytree(ROOT / "qa/cases/wave_3d", case)
    with (case/"gas.txt").open("a") as gas:
        gas.write("\nrho_inf=1\np_inf=1\n")
    # Трапеция в вертикальной плоскости. Геометрический центроид отличается от среднего вершин.
    panel = case / "panel.mesh"
    panel.write_text("""AEROMESH 3 TEXT
DIMENSION 2
COUNTS 4 4 8 1 4 4 1
X .43 .43 .43 .43
Y .25 .75 .50 .25
Z .25 .25 .75 .75
FACE_OFFSETS 0 2 4 6 8
FACE_NODES 0 1 1 2 2 3 3 0
CELL_OFFSETS 0 4
CELL_FACES 0 1 2 3
CELL_ORIENTATIONS 1 1 1 1
BOUNDARY_FACES 0 1 2 3
BOUNDARY_PATCH 0 0 0 0
PATCH_NAMES "rim"
END
""")
    (case / "init.txt").write_text("initial_type formula\nrho=1+x+.5*y+.25*z\nux=.2\nuy=0\nuz=0\np=1\n")
    (case / "bc.txt").write_text("[xmin,xmax,ymin,ymax,zmin,zmax]\nbc_type novisc_wall\n")
    suffix = ".exe" if os.name == "nt" else ""
    slicer = args.aero.parent / ("mesh_slice"+suffix)
    vis = args.aero.parent / ("visfield"+suffix)
    cut = case / "cut.submesh"
    run([slicer, case/"grid.mesh", cut, "cut", 0, 0, 1, ".52"])
    with cut.open("rb") as f:
        f.readline()
        size = int(f.readline().split()[2])
        for _ in range(size):
            f.readline()
        (case/"cut.mesh").write_bytes(f.read())
    run([args.meshdec, case/"grid.mesh", case/"grid.mdec", "--target-ranks=2"])
    zones = []
    for label, geometry, location in (("cell",panel.name,"cell"), ("node",panel.name,"node"),
                                      ("raw","cut.mesh","cell"), ("mapped",cut.name,"cell"),
                                      ("edge",cut.name,"node")):
        key = "submesh" if label == "edge" else "surface"
        zones.append(f"[{label}]\n{key}={geometry}\nlocation={location}\nfile={label}.fields\n"
                     "variables=primary\nevery_time=.001\ntmax=.003\nmulti=2\n")
    # Те же узлы и расписание позволяют сравнить каждый снимок с кадром истории.
    for label, geometry in (("panel", "surface=panel.mesh"), ("cut", "submesh=cut.submesh")):
        for mode, option in (("default", ""), ("latest", "multi=0\n"), ("series", "multi=1\n")):
            zones.append(f"[{label}_{mode}]\n{geometry}\nfile={label}_{mode}.fields\n"
                         f"variables=rho\nevery_time=.001\ntmax=.003\n{option}")
    zones.append("[volume]\nfile=volume.fields\nvariables=rho\nlayout=global\nevery_time=.002\ntmin=.001\ntmax=.003\n")
    zones.append("[never]\nfile=never.fields\nvariables=p\nevery_steps=1\ntmin=.01\n")
    zones.append("[step_window]\nfile=volume_step.fields\nvariables=p\nevery_steps=1\n"
                 "tmin=.0008\ntmax=.0019\nmulti=1\nlayout=global\n")
    (case/"output.txt").write_text("".join(zones))
    runs = [("cpu",args.aero,False,False)]
    if args.mpi:
        runs.append(("mpi",args.aero,True,False))
    if args.gpu_aero:
        runs.append(("gpu",args.gpu_aero,False,True))
        if args.mpi and args.devices:
            runs.append(("mpi-gpu",args.gpu_aero,True,True))
    reference = {}
    for name, exe, mpi, gpu in runs:
        directory = work/name
        launch = [args.mpiexec,"-n","2"] if mpi else []
        mesh = "grid.mdec" if mpi else "grid.mesh"
        if gpu:
            (case/"gpu.txt").write_text("devices="+(args.devices if mpi else "0")+"\n")
        command = [*launch, exe, f"--input={case}", f"--output={directory}", f"main:mesh={mesh}",
                   "main:backend="+("gpu" if gpu else "cpu"), "main:reconstruction=first_order"]
        log = run([*command, "main:final_time=.004"])
        if gpu:
            assert "Active backend = CUDA" in log or "Active backend = HIP" in log, log
        assert not (directory/"never.fields").exists()
        assert [p.name for p in directory.glob("volume_step_*.fields")]==["volume_step_000001.fields"]
        assert math.isclose(binary_snapshot(directory/"volume.fields")[0][-1], .003)
        for zone in ("cell","node","raw","mapped","edge"):
            digest, location, frames = history(directory/f"{zone}.fields")
            assert location == (0 if zone in ("node","edge") else 3)
            assert [round(t,12) for _,t,_ in frames] == [0,.001,.002,.003]
            assert list(frames[0][2]) == ["rho","ux","uy","uz","p","E"]
            if zone=="cell":
                assert abs(frames[0][2]["rho"][0]-frames[2][2]["rho"][0])>1.e-7
                # Трапеция состоит из треугольников площадей 1/8 и 1/16.
                y=(2*(.25+.75+.5)+(.25+.5+.25))/9
                z=(2*(.25+.25+.75)+(.25+.75+.75))/9
                assert math.isclose(frames[0][2]["rho"][0], 1+.43+.5*y+.25*z, rel_tol=0., abs_tol=1.e-13)
            if zone=="node":
                for actual,y,z in zip(frames[0][2]["rho"],(.25,.75,.50,.25),(.25,.25,.75,.75)):
                    assert math.isclose(actual, 1+.43+.5*y+.25*z, rel_tol=0., abs_tol=1.e-13)
            if name=="cpu":
                reference[zone]=digest,frames
            expected_hash, expected_frames = reference[zone if zone!="mapped" else "raw"]
            assert digest==expected_hash
            for (step, t, fields), (other_step, other_t, other_fields) in zip(frames,expected_frames):
                assert (step,t)==(other_step,other_t)
                for field,values in fields.items():
                    assert len(values)==len(other_fields[field])
                    assert max(abs(a-b) for a,b in zip(values,other_fields[field]))<3.e-12,(name,zone,field)
        for label, source in (("panel", "node"), ("cut", "edge")):
            frames = history(directory/f"{source}.fields")[2]
            numbered = sorted(directory.glob(f"{label}_series*.fields"))
            assert [p.name for p in numbered] == [f"{label}_series_{step:06}.fields" for step, _, _ in frames[1:]]
            checks = list(zip(numbered, frames[1:]))
            for mode in ("default", "latest"):
                path = directory/f"{label}_{mode}.fields"
                assert list(directory.glob(f"{label}_{mode}*.fields")) == [path]
                checks.append((path, frames[-1]))
            for path, (step, t, fields) in checks:
                meta, data = binary_snapshot(path)
                assert meta[-2:] == (step, t) and data["rho"] == fields["rho"], path
        print("OK surface CELL/NODE, multi=0/1/2 and time windows:",name,flush=True)
    directory=work/"cpu"
    result=run([vis,panel,directory/"cell.fields",directory/"frame.vtk","--frame","2"])
    assert "step=2" in result
    truncated=directory/"short.fields"
    truncated.write_bytes((directory/"cell.fields").read_bytes()[:-3])
    log=run([vis,panel,truncated,directory/"short.vtk"])
    assert "incomplete" in log and "step=2" in log
    # Возобновление внутри окна переносит таймер за контрольную точку.
    restart=work/"restart"
    command=[args.aero,f"--input={case}",f"--output={restart}","main:reconstruction=first_order"]
    run([*command,"main:final_time=.002"])
    torn=work/"torn"
    shutil.copytree(restart,torn)
    with (torn/"cell.fields").open("ab") as f:
        f.write(b"tail")
    original=(torn/"cell.fields").read_bytes()
    run([args.aero,f"--input={case}",f"--output={torn}","main:reconstruction=first_order",
         "--recover","main:final_time=.004"])
    segment,=torn.glob("resumed-*")
    assert (torn/"cell.fields").read_bytes()==original
    assert [t for _,t,_ in history(segment/"cell.fields")[2]]==[.003]
    run([*command,"--recover","main:final_time=.004"])
    resumed,=restart.glob("resumed-*")
    assert not (resumed/"cell.fields").exists()
    assert [t for _,t,_ in history(restart/"cell.fields")[2]]==[0,.001,.002,.003]
    check_surface_averages(case, work, args.aero)
    # Обычный поверхностный снимок можно получить без опорного состояния для FW-H.
    (case/"gas.txt").write_text("gamma=1.4\n")
    (case/"output.txt").write_text("[s]\nsurface=panel.mesh\nfile=s.fields\nvariables=rho\nevery_steps=1\n")
    dest = work/"no-reference"
    run([args.aero, f"--input={case}", f"--output={dest}", "main:final_time=0", "main:reconstruction=first_order"])
    assert binary_snapshot(dest/"s.fields")[0][-2:] == (0, 0.)
    panel.write_text(panel.read_text().replace("X .43 .43 .43 .43","X 2 2 2 2"))
    assert "outside volume mesh" in run([args.aero,f"--input={case}",f"--output={work/'outside'}"],success=False)
    check_volume_cells(work,args)


if __name__=="__main__":
    parser=mpi_parser(__doc__)
    parser.add_argument("--mpi",action="store_true")
    parser.add_argument("--gpu-aero",type=Path)
    parser.add_argument("--devices",default="",help="Two GPU ids for the MPI/CUDA run")
    with mpi_workspace("surface-output-") as directory:
        check(Path(directory),parser.parse_args())
