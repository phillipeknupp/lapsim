"""
sim_inputs.py
=============
Entradas da simulação COMPARTILHADAS por run_lap.py, tune_lap.py e lap_viewer_3d.py.

Os arquivos de entrada (--track, --vehicle, --hardpoints) são SEMPRE informados na linha de comando: nenhum
programa tem caminho padrão para eles. Cada programa grava em sua própria pasta de saída
(output/run_lap, output/tune_lap, output/lap_viewer).

Garantia de identidade: pista, configuração do veículo, hardpoints e alvo do piloto são lidos SEMPRE por
`make_setup()` (mesmos argumentos, mesmo código). Cada volta gravada pelo run_lap.py / tune_lap.py /
lap_viewer_3d.py --run deixa em <out>/run_manifest.json:
    - caminho absoluto e sha256 de cada arquivo de entrada (pista, veículo, hardpoints, driver, escala local),
    - configurações resolvidas da pista (fechada?, ds, suavização efetiva), do piloto e da integração,
    - sha256 + nº de linhas do log da volta (99_log_completo.csv) e o resumo do resultado.
O lap_viewer_3d.py reconstrói tudo A PARTIR DO MANIFESTO e confere os hashes: se algum arquivo mudou depois
da simulação, ou o log não é o da volta do manifesto, ele recusa (use --force para ver mesmo assim).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lapsim import DriverParams, load_driver, load_speed_scale         # noqa: E402
from sevendof_core import VehicleParams, load_vehicle_params          # noqa: E402
from track import Track                                               # noqa: E402

MANIFEST_NAME = "run_manifest.json"
LOG_NAME = "99_log_completo.csv"
SCHEMA = 1


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# Argumentos (iguais em todos os programas)
# =============================================================================
def add_sim_arguments(ap: argparse.ArgumentParser, driver_args: bool = True, open_alias: bool = False,
                      default_out: Optional[str] = None, laps_arg: bool = True, laps_default: int = 1,
                      standing_default: bool = False, required_inputs: bool = True) -> None:
    """Argumentos de simulação iguais em todos os programas. --track/--vehicle/--hardpoints não têm padrão."""
    ap.add_argument("--vehicle", required=required_inputs, default=None, help="configuração do veículo (.toml)")
    ap.add_argument("--hardpoints", required=required_inputs, default=None, help="arquivo de hardpoints (.toml)")
    ap.add_argument("--track", required=required_inputs, default=None, help="pista (.csv: Point,X,Y,Z[,Width])")
    ap.add_argument("--out", default=default_out, help="pasta de saída (padrão: %(default)s)")
    ap.add_argument("--dt", type=float, default=0.01, help="passo do piloto/log/saída [s]")
    ap.add_argument("--dt-int", type=float, default=None,
                    help="passo INTERNO de integração do veículo [s] (padrão: numerics.dt_max)")
    ap.add_argument("--ds", type=float, default=1.0, help="reamostragem da pista [m]")
    ap.add_argument("--smooth", type=float, default=None,
                    help="suavização da pista [m]; padrão automático = 1,5 x espaçamento dos pontos (mín. 3, máx. 15)")
    if standing_default:
        ap.add_argument("--rolling-start", dest="standing_start", action="store_false",
                        help="volta 1 com a velocidade inicial do perfil em vez de partir do repouso")
        ap.set_defaults(standing_start=True)
    else:
        ap.add_argument("--standing-start", action="store_true", help="volta 1 partindo do repouso")
    if laps_arg:
        ap.add_argument("--laps", type=int, default=laps_default,
                        help="nº de voltas emendadas: a 1ª de repouso (--standing-start) ou com a V inicial do perfil; "
                             "cada seguinte é lançada com V inicial = V ao cruzar a largada (padrão %(default)s)")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--closed", action="store_true", help="força pista fechada")
    names = ["--open-track"] + (["--open"] if open_alias else [])
    grp.add_argument(*names, dest="open_track", action="store_true", help="força pista aberta")
    if driver_args:
        ap.add_argument("--driver", default=None,
                        help="arquivo .toml com a tabela [driver] (alvo do piloto); padrão: a de --vehicle, se existir")
        ap.add_argument("--grip", type=float, default=None,
                        help="ALVO do piloto: fração do limite de aderência usada no perfil de velocidade (padrão 0.92)")
        ap.add_argument("--grip-lat", type=float, default=None, help="multiplicador do alvo só em curva")
        ap.add_argument("--grip-brake", type=float, default=None, help="multiplicador do alvo só na frenagem")
        ap.add_argument("--grip-accel", type=float, default=None, help="multiplicador do alvo só na aceleração")
        ap.add_argument("--max-error", type=float, default=None,
                        help="aborta a volta se o erro lateral passar disso [m] (padrão 12)")
        ap.add_argument("--speed-scale", default=None, help="CSV (s_m,scale) com a escala local de velocidade")


# =============================================================================
# Montagem das entradas
# =============================================================================
@dataclass
class SimSetup:
    params: VehicleParams
    track: Track
    dp: DriverParams
    scale: Optional[np.ndarray]
    dt: float
    dt_int: Optional[float]
    standing_start: bool
    inputs: Dict[str, Dict[str, str]] = field(default_factory=dict)     # papel -> {path, sha256}
    settings: Dict[str, object] = field(default_factory=dict)
    laps: int = 1

    def header_lines(self) -> List[str]:
        t, dp, ts = self.track, self.dp, self.track.summary()
        L = [f"Pista: {Path(self.inputs['track']['path']).name} | {ts['length_m']:.0f} m | "
             f"{'fechada' if ts['closed'] else 'aberta'} | raio mín {ts['min_radius_m']:.1f} m | "
             f"greide máx {ts['max_grade_pct']:.1f} %",
             f"Suavização da pista: {t.smooth_m:.1f} m ({'automática' if t.smooth_auto else 'manual'}; "
             f"pontos do CSV a {t.spacing_m:.1f} m)",
             (f"Voltas emendadas: {self.laps} (volta 1 {'de repouso' if self.standing_start else 'com a V inicial do perfil'}; "
              f"as seguintes lançadas com V inicial = V ao cruzar a largada)" if self.laps > 1 else
              f"Volta única ({'de repouso' if self.standing_start else 'com a V inicial do perfil'})"),
             f"Alvo do piloto: grip {dp.grip_factor:g} (curva x{dp.grip_lat:g}, freio x{dp.grip_brake:g}, "
             f"aceleração x{dp.grip_accel:g})"
             + (f" + escala local de velocidade ({self.scale.min():.2f}..{self.scale.max():.2f})"
                if self.scale is not None else "")]
        return L


def _entry(path) -> Dict[str, str]:
    p = Path(path).resolve()
    return {"path": str(p), "sha256": sha256_file(p)}


def make_setup(a, closed_override: Optional[bool] = None, smooth_override: Optional[float] = None) -> SimSetup:
    """Lê TUDO que define a simulação (pista, veículo, hardpoints, driver) a partir dos argumentos."""
    missing = [f"--{n}" for n in ("track", "vehicle", "hardpoints") if not getattr(a, n, None)]
    if missing:
        raise SystemExit(f"informe pela linha de comando: {' '.join(missing)} (não há arquivos padrão no código)")
    params = load_vehicle_params(a.vehicle, a.hardpoints)
    closed = closed_override if closed_override is not None else (True if a.closed else (False if a.open_track else None))
    smooth = smooth_override if smooth_override is not None else a.smooth
    track = Track.from_csv(a.track, closed=closed, ds=a.ds, smooth_m=smooth)
    driver_path = getattr(a, "driver", None) or a.vehicle
    dp, scale_file = load_driver(driver_path)
    for k, v in (("grip_factor", getattr(a, "grip", None)), ("grip_lat", getattr(a, "grip_lat", None)),
                 ("grip_brake", getattr(a, "grip_brake", None)), ("grip_accel", getattr(a, "grip_accel", None)),
                 ("max_lateral_error", getattr(a, "max_error", None))):
        if v is not None:
            setattr(dp, k, v)
    scale_path = getattr(a, "speed_scale", None) or scale_file
    scale = load_speed_scale(scale_path, track) if scale_path else None
    inputs = {"track": _entry(a.track), "vehicle": _entry(params.config_path or a.vehicle),
              "hardpoints": _entry(params.hardpoints_path)}
    if Path(driver_path).exists():
        inputs["driver"] = _entry(driver_path)
    if scale_path:
        inputs["speed_scale"] = _entry(scale_path)
    settings = dict(closed=bool(track.closed), ds=float(a.ds), smooth_m=float(track.smooth_m),
                    smooth_auto=bool(track.smooth_auto), spacing_m=float(track.spacing_m),
                    standing_start=bool(a.standing_start), laps=int(getattr(a, "laps", 1)), dt=float(a.dt),
                    dt_int=None if a.dt_int is None else float(a.dt_int))
    return SimSetup(params, track, dp, scale, float(a.dt), a.dt_int, bool(a.standing_start), inputs, settings,
                    laps=int(getattr(a, "laps", 1)))


# =============================================================================
# Manifesto
# =============================================================================
def write_manifest(out_dir, setup: SimSetup, res=None, dp_used: Optional[DriverParams] = None,
                   origin: str = "run_lap.py", extra: Optional[dict] = None) -> Path:
    """Grava <out>/run_manifest.json. Chame DEPOIS de export_all (o log precisa existir)."""
    out_dir = Path(out_dir)
    log = out_dir / LOG_NAME
    m = {"schema": SCHEMA, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "origin": origin,
         "command": " ".join(sys.argv), "inputs": setup.inputs, "settings": setup.settings,
         "driver": asdict(dp_used or setup.dp)}
    if log.exists():
        with open(log, "rb") as fh:
            rows = sum(1 for _ in fh) - 1
        m["log"] = {"file": LOG_NAME, "sha256": sha256_file(log), "rows": rows}
    if res is not None:
        m["result"] = {"completed": bool(res.completed), "reason": str(res.reason),
                       "lap_time": None if not res.completed else float(res.lap_time),
                       "qss_time": float(res.qss_time), "fuel_used_kg": float(getattr(res, "fuel_used", 0.0)),
                       "laps": [{k: float(v) for k, v in l.items()} for l in getattr(res, "laps", [])]}
    if extra:
        m.update(extra)
    path = out_dir / MANIFEST_NAME
    path.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


class ManifestMismatch(RuntimeError):
    pass


def read_manifest(out_dir) -> dict:
    p = Path(out_dir) / MANIFEST_NAME
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8"))


def verify_manifest(m: dict, out_dir) -> List[str]:
    """Compara os arquivos atuais com os do momento da simulação. Devolve a lista de problemas (vazia = tudo igual)."""
    bad: List[str] = []
    for role, e in m["inputs"].items():
        p = Path(e["path"])
        if not p.exists():
            bad.append(f"{role}: arquivo não encontrado ({p})")
        elif sha256_file(p) != e["sha256"]:
            bad.append(f"{role}: {p.name} foi alterado depois da simulação")
    lg = m.get("log")
    if lg:
        p = Path(out_dir) / lg["file"]
        if not p.exists():
            bad.append(f"log: {p} não encontrado")
        elif sha256_file(p) != lg["sha256"]:
            bad.append(f"log: {p.name} não é o da volta registrada no manifesto (foi sobrescrito/alterado)")
    return bad


def setup_from_manifest(m: dict) -> SimSetup:
    """Reconstrói pista, veículo, hardpoints e driver EXATAMENTE como na simulação (arquivos/valores do manifesto)."""
    ins, st = m["inputs"], m["settings"]
    ns = argparse.Namespace(
        vehicle=ins["vehicle"]["path"], hardpoints=ins["hardpoints"]["path"], track=ins["track"]["path"],
        ds=st["ds"], smooth=st["smooth_m"], closed=False, open_track=False, standing_start=st["standing_start"],
        dt=st["dt"], dt_int=st["dt_int"], laps=st.get("laps", 1), driver=ins.get("driver", {}).get("path"), grip=None, grip_lat=None,
        grip_brake=None, grip_accel=None, max_error=None, speed_scale=ins.get("speed_scale", {}).get("path"))
    setup = make_setup(ns, closed_override=bool(st["closed"]), smooth_override=float(st["smooth_m"]))
    setup.track.smooth_auto = bool(st.get("smooth_auto", False))      # só rótulo: o valor numérico já é o efetivo
    # o driver usado é o resolvido no momento da simulação (inclui sobreposições da linha de comando)
    for k, v in m["driver"].items():
        setattr(setup.dp, k, v)
    return setup


# =============================================================================
# Execução única (run_lap.py e lap_viewer_3d.py --run usam EXATAMENTE este caminho)
# =============================================================================
def run_and_export(setup: SimSetup, out_dir, png: bool = False, quiet: bool = False, origin: str = "run_lap.py"):
    """Roda a volta, grava os CSVs de análise e o manifesto. Devolve (res, env, profile, car, arquivos)."""
    import math
    from analysis import export_all
    from lapsim import run_lap
    from sevendof_core import SevenDofVehicle
    out_dir = Path(out_dir)
    car = SevenDofVehicle(setup.params, dt_max=setup.dt_int)
    n_sub = max(1, math.ceil(setup.dt / car.dt_max - 1e-9))
    print(f"Combustível inicial: {car.fuel0:.3f} kg | massa total {car.mass:.2f} kg (suspensa {car.m_s:.2f}) | "
          f"CG a={car.a:.3f} m, b={car.b:.3f} m, h={car.h:.3f} m")
    print(f"Passo de tempo: piloto/log {setup.dt * 1e3:g} ms | integração interna {car.dt_max * 1e3:g} ms "
          f"({n_sub} subpassos/passo, efetivo {setup.dt / n_sub * 1e3:g} ms)")
    res, env, profile = run_lap(car, setup.track, setup.dp, dt=setup.dt, standing_start=setup.standing_start,
                                verbose=not quiet, dt_int=setup.dt_int, speed_scale=setup.scale, laps=setup.laps)
    print(f"Resultado: {res.reason}")
    if res.laps_text():
        print(res.laps_text())
    print(env.top_speed_text())
    if res.completed:
        print(f"Tempo de volta{' (última)' if len(res.laps) > 1 else ''}: {res.lap_time:.3f} s  "
              f"(referência QSS: {res.qss_time:.3f} s)")
    print(res.fuel_text())
    print(f"Passos: {res.step_info()}")
    print(f"Tempo de CPU: {res.cpu_time:.1f} s")
    files = export_all(res, setup.track, profile, env, car, str(out_dir), png=png)
    mp = write_manifest(out_dir, setup, res, origin=origin)
    print(f"{len(files)} arquivos gravados em {out_dir} (+ {mp.name}: entradas e hashes da simulação)")
    return res, env, profile, car, files
