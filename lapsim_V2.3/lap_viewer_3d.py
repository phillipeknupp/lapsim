"""
lap_viewer_3d.py
================
Visualizador 3D da volta: mostra o veículo correndo na pista, quadro a quadro, com os dados do simulador.

Gera UM arquivo HTML autocontido (three.js embutido, funciona offline, sem backend do matplotlib) que abre em
qualquer navegador — inclusive gerado em servidor/SSH e aberto em outro computador.

O que aparece
    - pista em 3D (largura e elevação reais), colorível pela velocidade registrada; trajetória percorrida;
    - carro com carroceria, asas, piloto, 4 rodas girando, esterço e cambagem de cada roda (dados do log),
      disco de freio que "esquenta" com o torque de freio e pneus que avermelham com o uso de aderência;
    - suspensão (braços, barra de direção, push-rod e mola) acompanhando a rolagem/arfagem/avanço do chassi;
    - HUD: velocidade, marcha, rpm, pedais, volante, medidor G, combustível, cargas e cursos por roda,
      aviso de fora da pista; gráficos de velocidade/pedais/aceleração com cursor (clique = ir ao instante);
    - câmeras: perseguição, onboard, TV (beira de pista), aérea, livre (mouse) e visão geral.

Simulação mostrada (2 voltas emendadas por padrão)
    volta 1   parte do REPOUSO (--rolling-start usa a V inicial do perfil);
    volta 2   LANÇADA, emendada na 1ª: perfil com V inicial = V com que o carro cruzou a largada no fim da volta 1
              (mesmo estado do veículo, sem reset). --laps N muda o número de voltas.
    O mapa de calor colore a pista com a velocidade da última volta; --no-heatmap (ou a caixa / tecla H no
    navegador) oculta e deixa o asfalto liso.

Origem dos dados — IDÊNTICA à simulação (garantido por run_manifest.json)
    padrão    simula agora pelo MESMO código do run_lap.py (sim_inputs.run_and_export) e grava CSVs + manifesto em
              output/lap_viewer/; exige --track, --vehicle e --hardpoints (nenhum arquivo padrão no código).
    --replay PASTA   mostra a volta já gravada em PASTA (ex.: output/run_lap ou output/tune_lap). Pista (fechada?, ds,
              suavização efetiva), veículo, hardpoints e driver vêm do MANIFESTO (caminhos + sha256); se qualquer arquivo
              mudou depois da simulação, ou o log não é o do manifesto, o viewer recusa (--force mostra mesmo assim).
              Opções de simulação na linha de comando são ignoradas, com aviso.
    --check   (com --replay) só confere se as entradas atuais são as da simulação e sai.

Uso
    python lap_viewer_3d.py --track minha_pista.csv --vehicle vehicle_config.toml --hardpoints meus_hardpoints.toml --open
    python lap_viewer_3d.py ... --no-heatmap            # pista sem o mapa de calor de velocidade
    python lap_viewer_3d.py ... --laps 3 --grip 0.8     # 3 voltas, alvo do piloto 0,8
    python lap_viewer_3d.py --replay output/run_lap --open        # a MESMA volta do run_lap.py (manifesto verificado)
    python lap_viewer_3d.py --replay output/tune_lap --check      # só confere os hashes e sai

Saída: <out>/<pista>_volta_3d.html (padrão: output/lap_viewer/). Atalhos no navegador: espaço = play/pausa, setas = ±1 s,
1-6 = câmeras, [ ] = velocidade da reprodução.
three.js (MIT): usa three.min.js ao lado do script; se não existir tenta baixar (r149) e, sem internet,
o HTML carrega do CDN (precisa de internet ao ABRIR o arquivo).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
import webbrowser
from pathlib import Path
from typing import Dict, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hardpoints import build_mass_model, chassis_box          # noqa: E402
from sevendof_core import WHEELS                               # noqa: E402
from sim_inputs import (LOG_NAME, MANIFEST_NAME, add_sim_arguments, make_setup, read_manifest,   # noqa: E402
                        run_and_export, setup_from_manifest, verify_manifest)
from track import Track                                        # noqa: E402

THREE_VERSION = "0.149.0"
THREE_CDN = f"https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/build/three.min.js"
W4 = WHEELS                                                     # ("fl", "fr", "rl", "rr")


# =============================================================================
# Dados do simulador
# =============================================================================
def read_log(path: Path) -> Dict[str, np.ndarray]:
    raw = np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8-sig")
    if raw.size < 3:
        raise ValueError(f"{path}: log com poucas linhas")
    return {k: np.asarray(raw[k], float) for k in raw.dtype.names}


def unwrap_deg(deg: np.ndarray) -> np.ndarray:
    return np.unwrap(np.radians(deg))


def prepare_channels(c: Dict[str, np.ndarray], params, track: Track, stride: int) -> Dict[str, list]:
    """Seleciona/converte os canais usados pela animação (unidades SI/rad), reamostrados a cada `stride` linhas."""
    n = len(c["time_s"])
    dt_full = np.gradient(c["time_s"]) if n > 1 else np.ones(1)
    R = {"fl": params.tire_front.radius, "fr": params.tire_front.radius,
         "rl": params.tire_rear.radius, "rr": params.tire_rear.radius}
    warn = []
    if "heading_deg" in c:
        psi = unwrap_deg(c["heading_deg"])
    else:                                     # log antigo: direção da trajetória - deriva (beta)
        tt = c["time_s"]
        traj = np.unwrap(np.arctan2(np.gradient(c["y_m"], tt), np.gradient(c["x_m"], tt)))
        k = max(1, int(round(0.2 / max(float(np.median(dt_full)), 1e-3))))
        traj = np.convolve(np.pad(traj, (k, k), mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
        psi = traj - np.radians(c["beta_deg"])
        warn.append("log sem heading_deg: direção do carro estimada da trajetória")
    spin = {}
    for w in W4:
        key = f"omega_{w}_rads"
        om = c[key] if key in c else (c["speed_kmh"] / 3.6) / R[w]
        spin[w] = np.cumsum(om * dt_full)
    if "omega_fl_rads" not in c:
        warn.append("log sem omega_*_rads: rotação das rodas estimada da velocidade")
    for m in warn:
        print(f"[aviso] {m}; rode run_lap.py novamente para o valor exato.")

    sl = slice(0, n, stride)
    ch: Dict[str, np.ndarray] = {
        "t": c["time_s"], "x": c["x_m"], "y": c["y_m"], "psi": psi,
        "z": c["elevation_m"], "grade": np.arctan(c["grade_pct"] / 100.0),
        "roll": np.radians(c["roll_deg"]), "pitch": np.radians(c["pitch_deg"]), "heave": c["heave_mm"] / 1000.0,
        "steerw": c["steer_wheel_deg"], "speed": c["speed_kmh"], "vref": c["speed_ref_kmh"],
        "thr": c["throttle_pct"] / 100.0, "brk": c["brake_pct"] / 100.0, "gear": c["gear"], "rpm": c["rpm"],
        "ax": c["ax_g"], "ay": c["ay_g"], "fuel": c["fuel_mass_kg"] if "fuel_mass_kg" in c else np.zeros(n),
        "dist": c["distance_m"], "lat": c["lat_error_m"], "gutil": c["grip_util_max"], "yaw": c["yaw_rate_degs"],
        "lap": c["lap"] if "lap" in c else np.ones(n), "dtot": c["distance_total_m"] if "distance_total_m" in c else c["distance_m"],
    }
    for w in W4:
        ch[f"ws_{w}"] = np.radians(c[f"wheel_steer_{w}_deg"])
        ch[f"cam_{w}"] = np.radians(c[f"camber_{w}_deg"])
        ch[f"spin_{w}"] = spin[w]
        ch[f"fz_{w}"] = c[f"fz_{w}_n"]
        ch[f"ut_{w}"] = c[f"util_{w}"]
        ch[f"bt_{w}"] = c[f"brake_torque_{w}_nm"]
        ch[f"tr_{w}"] = c[f"travel_{w}_mm"]
    dec = {"t": 4, "x": 3, "y": 3, "psi": 4, "z": 3, "grade": 4, "roll": 5, "pitch": 5, "heave": 4, "steerw": 1,
           "speed": 2, "vref": 2, "thr": 3, "brk": 3, "gear": 0, "rpm": 0, "ax": 3, "ay": 3, "fuel": 4, "dist": 1,
           "lat": 2, "gutil": 2, "yaw": 1, "lap": 0, "dtot": 1, "ws": 4, "cam": 4, "spin": 3, "fz": 0, "ut": 2, "bt": 0, "tr": 1}
    out: Dict[str, list] = {}
    for k, v in ch.items():
        d = dec[k.split("_")[0]]
        arr = np.round(np.asarray(v, float)[sl], d)
        out[k] = (arr.astype(int) if d == 0 else arr).tolist()
    return out


def laps_from_log(cols: Dict[str, np.ndarray]) -> list:
    """Resumo por volta a partir do log (usado se o manifesto não trouxer): tempos e velocidades nas bordas."""
    t, v = cols["time_s"], cols["speed_kmh"] / 3.6
    lap = cols["lap"] if "lap" in cols else np.ones_like(t)
    out, t0 = [], 0.0
    for k in sorted(set(int(x) for x in lap)):
        m = lap == k
        t_end = float(t[m][-1])
        out.append(dict(lap=k, t_start=t0, t_end=t_end, time=t_end - t0, v_start=float(v[m][0]), v_end=float(v[m][-1])))
        t0 = t_end
    return out


def car_geometry(params) -> Dict[str, object]:
    """Geometria do carro para o modelo 3D (referencial dos hardpoints: origem no solo sob a roda dianteira)."""
    hp = params.hardpoints
    mp = build_mass_model(hp).props()
    L, W, H = chassis_box(hp)

    def susp(hs):
        d = {k: list(getattr(hs, k)) for k in ("uca_front", "uca_rear", "uca_outer", "lca_front", "lca_rear",
                                               "lca_outer", "tie_inner", "tie_outer", "wheel_center", "pushrod_outer",
                                               "rocker_pushrod", "rocker_spring", "spring_chassis")}
        d["actuation"] = hs.actuation
        d["pushrod_on"] = hs.pushrod_on
        return d

    zs = [getattr(hs, n)[2] for hs in (hp.susp_front, hp.susp_rear)
          for n in ("uca_front", "uca_rear", "lca_front", "lca_rear", "tie_inner", "spring_chassis", "rocker_axis_a",
                    "rocker_axis_b", "rocker_pushrod", "rocker_spring") if any(getattr(hs, n))]
    drv = hp.sprung_body.cg if hp.sprung_body is not None else mp.cg
    return dict(cg=list(mp.cg), susp_f=susp(hp.susp_front), susp_r=susp(hp.susp_rear),
                rf=params.tire_front.radius, rr=params.tire_rear.radius,
                rotor_f=params.brakes.rotor_radius_front, rotor_r=params.brakes.rotor_radius_rear,
                tire_w_f=0.20, tire_w_r=0.22, box=[L, W, H], ztop=float(max(zs)), driver_x=float(drv[0]) + 0.10,
                mass=mp.mass, fuel0=mp.fuel)


def track_data(track: Track, c: Dict[str, np.ndarray], width_default: float, max_pts: int = 3000) -> Dict[str, object]:
    stride = max(1, int(math.ceil(len(track.s) / max_pts)))
    sl = slice(0, len(track.s), stride)
    w = track.width if track.width is not None else np.full_like(track.s, np.nan)
    w = np.where(np.isfinite(w), w, width_default)
    d, v = c["distance_m"], c["speed_kmh"]
    order = np.argsort(d)
    spd = np.interp(track.s, d[order], v[order], left=np.nan, right=np.nan)
    spd = np.where(np.isfinite(spd), np.round(spd, 1), -1.0)
    return dict(x=np.round(track.x[sl], 3).tolist(), y=np.round(track.y[sl], 3).tolist(),
                z=np.round(track.z[sl], 3).tolist(), psi=np.round(track.psi[sl], 4).tolist(),
                w=np.round(w[sl], 2).tolist(), spd=spd[sl].tolist(), closed=bool(track.closed),
                length=float(track.length), ds=float(track.ds * stride))


def ensure_three(prefer_cdn: bool) -> str:
    """Devolve a tag <script> do three.js: embutido (offline) ou, sem arquivo/internet, do CDN."""
    if prefer_cdn:
        return f'<script src="{THREE_CDN}"></script>'
    p = HERE / "three.min.js"
    if not p.exists():
        try:
            print(f"Baixando three.js r{THREE_VERSION} para {p} ...")
            with urllib.request.urlopen(THREE_CDN, timeout=20) as r:
                p.write_bytes(r.read())
        except Exception as exc:                                     # noqa: BLE001
            print(f"[aviso] não foi possível baixar o three.js ({exc}); o HTML usará o CDN (exige internet ao abrir).")
            return f'<script src="{THREE_CDN}"></script>'
    return "<script>" + p.read_text(encoding="utf-8").replace("</script", "<\\/script") + "</script>"


SIM_OPTS = ("--vehicle", "--hardpoints", "--track", "--ds", "--smooth", "--closed", "--open-track", "--driver", "--grip",
            "--grip-lat", "--grip-brake", "--grip-accel", "--max-error", "--speed-scale", "--standing-start",
            "--rolling-start", "--laps", "--dt", "--dt-int")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Visualizador 3D da volta (HTML + three.js): simula 2 voltas emendadas (repouso + lançada) e mostra "
                    "exatamente o que foi simulado; --replay mostra a volta já gravada por run_lap.py / tune_lap.py")
    add_sim_arguments(ap, driver_args=True, open_alias=False, default_out=str(HERE / "output" / "lap_viewer"),
                      laps_default=2, standing_default=True, required_inputs=False)
    ap.add_argument("--replay", default=None, metavar="PASTA_OU_LOG",
                    help="não simula: mostra a volta gravada em PASTA (ex.: output/run_lap) usando run_manifest.json")
    ap.add_argument("--run", action="store_true", help=argparse.SUPPRESS)           # compatibilidade: simular já é o padrão
    ap.add_argument("--name", default=None, help="nome do HTML (padrão: <pista>_volta_3d.html)")
    ap.add_argument("--no-heatmap", action="store_true",
                    help="oculta o mapa de calor de velocidade que colore a pista (começa com asfalto liso; "
                         "no navegador: caixa 'mapa de calor' ou tecla H)")
    ap.add_argument("--check", action="store_true", help="(com --replay) só confere se as entradas são as da simulação e sai")
    ap.add_argument("--force", action="store_true", help="(com --replay) mostra mesmo que o manifesto não bata com os arquivos")
    ap.add_argument("--width", type=float, default=8.0, help="largura da pista [m] se o CSV não tiver coluna Width")
    ap.add_argument("--rate", type=float, default=50.0, help="taxa dos quadros da animação [Hz] (reduz o tamanho do HTML)")
    ap.add_argument("--cdn", action="store_true", help="não embutir o three.js: carregar do CDN")
    ap.add_argument("--open", action="store_true", dest="open_browser", help="abre o HTML no navegador")
    argv_list = sys.argv[1:] if argv is None else list(argv)
    a = ap.parse_args(argv)
    if (a.check or a.force) and not a.replay:
        ap.error("--check/--force só fazem sentido com --replay")
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    # ---- de onde vêm pista/veículo/hardpoints/driver: da própria simulação ou do manifesto de uma simulação anterior
    if not a.replay:
        setup = make_setup(a)                                  # exige --track/--vehicle/--hardpoints
        for line in setup.header_lines():
            print(line)
        run_and_export(setup, out, quiet=True, origin="lap_viewer_3d.py")
        log_path, m = out / LOG_NAME, read_manifest(out)
        prov_source, verified = f"simulação de {setup.laps} volta(s) executada agora, mesmo código do run_lap.py", True
    else:
        rp = Path(a.replay).expanduser()
        log_path = rp if rp.is_file() else rp / LOG_NAME
        if not log_path.exists():
            print(f"Log não encontrado: {log_path}\nRode antes:  python run_lap.py --track ... --vehicle ... --hardpoints ... "
                  f"--out {rp}", file=sys.stderr)
            return 2
        mdir = log_path.parent
        if (mdir / MANIFEST_NAME).exists():
            m = read_manifest(mdir)
            problems = verify_manifest(m, mdir)
            if problems:
                print("As entradas NÃO são as da simulação que gerou este log:", file=sys.stderr)
                for p in problems:
                    print(f"  - {p}", file=sys.stderr)
                if not a.force:
                    print("Rode a simulação de novo (ou use --force para ver mesmo assim).", file=sys.stderr)
                    return 3
            ignored = [o for o in SIM_OPTS if any(t == o or t.startswith(o + "=") for t in argv_list)]
            if ignored:
                print(f"[aviso] ignorando {', '.join(ignored)}: a volta foi simulada com as entradas do manifesto "
                      f"({mdir / MANIFEST_NAME}).")
            setup = setup_from_manifest(m)
            verified = not problems
            prov_source = (f"manifesto de {m.get('origin', 'run_lap.py')} ({m.get('created', '?')}) — "
                           + ("entradas e log conferidos (sha256)" if verified else "ENTRADAS DIFERENTES (--force)"))
        else:
            print(f"[aviso] {mdir / MANIFEST_NAME} não existe (log de uma versão antiga do run_lap.py): usando os argumentos "
                  f"da linha de comando — NÃO dá para provar que pista/veículo/hardpoints/driver são os da simulação.")
            m = None
            setup = make_setup(a)                              # exige --track/--vehicle/--hardpoints
            verified, prov_source = False, "sem manifesto: entradas pelos argumentos (não verificado)"
        for line in setup.header_lines():
            print(line)
    params, track = setup.params, setup.track
    if a.check:
        print("Verificação:", prov_source)
        return 0 if verified else 3

    cols = read_log(log_path)
    print(f"Log: {log_path} | {len(cols['time_s'])} linhas | {cols['time_s'][-1]:.2f} s")
    need = ["time_s", "x_m", "y_m", "speed_kmh", "speed_ref_kmh", "distance_m", "elevation_m", "grade_pct", "roll_deg",
            "pitch_deg", "heave_mm", "steer_wheel_deg", "throttle_pct", "brake_pct", "gear", "rpm", "ax_g", "ay_g",
            "beta_deg", "yaw_rate_degs", "lat_error_m", "grip_util_max"]
    miss = [k for k in need + [f"{p}_{w}{s}" for w in W4 for p, s in (("wheel_steer", "_deg"), ("camber", "_deg"),
            ("fz", "_n"), ("util", ""), ("brake_torque", "_nm"), ("travel", "_mm"))] if k not in cols]
    if miss:
        print(f"O log não tem as colunas {miss[:6]}{'...' if len(miss) > 6 else ''}; gere-o com o run_lap.py atual.",
              file=sys.stderr)
        return 2
    dt = float(np.median(np.diff(cols["time_s"])))
    stride = max(1, int(round(1.0 / (a.rate * dt))))
    stride = max(stride, int(math.ceil(len(cols["time_s"]) / 40000)))
    frames = prepare_channels(cols, params, track, stride)
    dp = setup.dp
    laps = [dict(l) for l in (m or {}).get("result", {}).get("laps", [])] or laps_from_log(cols)
    res_txt = ""
    if m and m.get("result"):
        r = m["result"]
        res_txt = r["reason"] + (f" — {r['lap_time']:.3f} s" if r.get("lap_time") else "")
    track_name = Path(setup.inputs["track"]["path"]).stem
    last = int(cols["lap"].max()) if "lap" in cols else 1                 # o mapa de calor mostra a ÚLTIMA volta (lançada)
    mk = (cols["lap"] == last) if "lap" in cols else np.ones(len(cols["time_s"]), bool)
    heat = {"distance_m": cols["distance_m"][mk], "speed_kmh": cols["speed_kmh"][mk]}
    prov = dict(ok=bool(verified), source=prov_source,
                items=[[role, Path(e["path"]).name, e["sha256"][:8]] for role, e in setup.inputs.items()
                       if role in ("track", "vehicle", "hardpoints", "driver", "speed_scale")],
                driver=(f"grip {dp.grip_factor:g} (curva x{dp.grip_lat:g}, freio x{dp.grip_brake:g}, "
                        f"acel. x{dp.grip_accel:g})" + (" + escala local" if setup.scale is not None else "")))
    data = dict(meta=dict(track=track_name, vehicle=Path(setup.inputs["vehicle"]["path"]).name, result=res_txt,
                          stride=stride, dt=dt * stride, frames=len(frames["t"]), prov=prov, laps=laps,
                          heatmap=not a.no_heatmap, heat_lap=last, standing=bool(setup.standing_start)),
                car=car_geometry(params), track=track_data(track, heat, a.width), f=frames)
    html = HTML.replace("/*__THREE__*/", ensure_three(a.cdn)).replace("__TITLE__", f"{track_name} — volta 3D")
    html = html.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    name = a.name or f"{track_name}_volta_3d.html"
    path = out / name
    path.write_text(html, encoding="utf-8")
    print(f"HTML gravado: {path} ({path.stat().st_size / 1e6:.2f} MB, {len(frames['t'])} quadros a {1 / (dt * stride):.0f} Hz)")
    print(f"Origem dos dados: {prov_source}")
    if a.open_browser:
        webbrowser.open(path.resolve().as_uri())
    return 0


# =============================================================================
# Página (HTML + JS). Convenção: ISO 8855 nos dados (x frente, y esquerda, z cima);
# three.js usa Y para cima: (x, y, z)_iso -> (x, z, -y)_three.
# =============================================================================
HTML = r'''<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}html,body{margin:0;height:100%;overflow:hidden;background:#0d1117;color:#e6edf3;font:13px/1.35 system-ui,Segoe UI,Roboto,sans-serif}
#view{position:fixed;inset:0}#view canvas{display:block}
.panel{position:fixed;background:rgba(13,17,23,.74);border:1px solid rgba(255,255,255,.12);border-radius:10px;padding:10px 12px;backdrop-filter:blur(4px)}
#info{left:12px;top:12px;max-width:340px}#info h1{font-size:14px;margin:0 0 4px}#info .sub{opacity:.7;font-size:12px}
#tele{left:12px;bottom:152px;width:330px}
#ctrl{right:12px;top:12px;width:230px}
#bar{left:12px;right:12px;bottom:12px;height:130px;display:flex;gap:12px;align-items:stretch}
.big{font-size:44px;font-weight:700;line-height:1;font-variant-numeric:tabular-nums}.unit{font-size:13px;opacity:.7;margin-left:4px}
.row{display:flex;align-items:center;gap:8px;margin:5px 0}.lbl{width:44px;opacity:.7;font-size:12px}
.meter{flex:1;height:9px;background:rgba(255,255,255,.12);border-radius:5px;overflow:hidden}.meter i{display:block;height:100%;width:0}
#gearbox{font-size:26px;font-weight:700;border:2px solid #58a6ff;border-radius:8px;padding:0 10px;min-width:42px;text-align:center}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:6px}.w{background:rgba(255,255,255,.07);border-radius:6px;padding:4px 6px;font-size:11px;text-align:center}
.w b{display:block;font-size:12px}.w .bar{height:5px;border-radius:3px;margin-top:3px;background:#3fb950}
button,select{background:#21262d;color:#e6edf3;border:1px solid rgba(255,255,255,.2);border-radius:6px;padding:5px 9px;cursor:pointer;font:inherit}
button:hover{background:#30363d}button.on{background:#1f6feb;border-color:#1f6feb}
.cams{display:grid;grid-template-columns:1fr 1fr;gap:5px;margin-bottom:8px}.opt{display:flex;align-items:center;gap:6px;margin:4px 0;font-size:12px}
input[type=range]{width:100%}#warn{position:fixed;left:50%;top:16px;transform:translateX(-50%);background:#da3633;color:#fff;font-weight:700;padding:6px 16px;border-radius:8px;display:none}
#wheel{width:46px;height:46px;border:4px solid #8b949e;border-radius:50%;position:relative}#wheel:before{content:"";position:absolute;left:50%;top:-4px;width:6px;height:14px;margin-left:-3px;background:#f0883e;border-radius:3px}
canvas.cv{background:rgba(0,0,0,.25);border-radius:6px}#play{width:44px}#t{font-variant-numeric:tabular-nums}
#err{position:fixed;inset:0;display:none;align-items:center;justify-content:center;background:#0d1117;text-align:center;padding:30px}
</style></head><body>
<div id="view"></div>
<div id="err"><div><h2>Não foi possível iniciar o 3D</h2><p id="errmsg"></p><p>Verifique se o navegador tem WebGL habilitado (aceleração de hardware).</p></div></div>
<div id="warn">FORA DA PISTA</div>
<div class="panel" id="info"><h1 id="title"></h1><div class="sub" id="sub"></div><div class="sub" id="laps" style="margin-top:6px"></div><div class="sub" id="clock" style="margin-top:6px"></div><div class="sub" id="prov" style="margin-top:6px;font-size:11px"></div></div>
<div class="panel" id="tele">
  <div style="display:flex;align-items:flex-end;gap:12px"><div><span class="big" id="spd">0</span><span class="unit">km/h</span></div>
   <div id="gearbox">N</div><div style="flex:1"></div><div id="wheel"></div></div>
  <div class="row"><span class="lbl">rpm</span><div class="meter"><i id="mrpm" style="background:#58a6ff"></i></div><span id="vrpm" style="width:48px;text-align:right"></span></div>
  <div class="row"><span class="lbl">acel.</span><div class="meter"><i id="mthr" style="background:#3fb950"></i></div></div>
  <div class="row"><span class="lbl">freio</span><div class="meter"><i id="mbrk" style="background:#f85149"></i></div></div>
  <div style="display:flex;gap:10px;align-items:center;margin-top:4px"><canvas id="gg" class="cv" width="96" height="96"></canvas>
   <div style="font-size:12px;line-height:1.6;font-variant-numeric:tabular-nums" id="num"></div></div>
  <div class="grid4" id="wheels"></div>
</div>
<div class="panel" id="ctrl">
  <div class="cams" id="cams"></div>
  <div class="opt"><input type="checkbox" id="oHeat" checked><label for="oHeat">mapa de calor da velocidade na pista (H)</label></div>
  <div class="opt"><input type="checkbox" id="oTrail" checked><label for="oTrail">trajetória do carro</label></div>
  <div class="opt"><input type="checkbox" id="oSusp" checked><label for="oSusp">suspensão (braços)</label></div>
  <div class="opt"><input type="checkbox" id="oTire" checked><label for="oTire">pneus: uso de aderência</label></div>
  <div class="opt"><label style="width:100%">Exagero rolagem/arfagem: <b id="vexag">1×</b></label></div>
  <input type="range" id="exag" min="1" max="10" step="0.5" value="1">
  <div class="opt" style="margin-top:6px"><label>Velocidade</label>
   <select id="rate"><option>0.1</option><option>0.25</option><option>0.5</option><option selected>1</option><option>2</option><option>4</option></select><span>×</span></div>
</div>
<div class="panel" id="bar">
  <div style="display:flex;flex-direction:column;gap:6px;justify-content:center"><button id="play">⏸</button><span id="t">0.00 s</span></div>
  <div style="flex:1;display:flex;flex-direction:column;gap:4px;min-width:0"><div style="flex:1;position:relative;min-height:0"><canvas id="trace" class="cv" style="position:absolute;left:0;top:0;width:100%;height:100%"></canvas></div>
   <input type="range" id="seek" min="0" max="1000" value="0"></div>
</div>
/*__THREE__*/
<script>const D=__DATA__;</script>
<script>
(function(){'use strict';
const T=THREE,$=id=>document.getElementById(id),clamp=(v,a,b)=>Math.min(b,Math.max(a,v)),PI=Math.PI;
const iso=(x,y,z)=>new T.Vector3(x,z,-y);
const F=D.f,C=D.car,TR=D.track,N=F.t.length,W4=['fl','fr','rl','rr'];
const t0=F.t[0],t1=F.t[N-1];
// ---------------- renderer / cena
let renderer;
try{renderer=new T.WebGLRenderer({antialias:true});}catch(e){$('err').style.display='flex';$('errmsg').textContent=String(e);return;}
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));$('view').appendChild(renderer.domElement);
const scene=new T.Scene();scene.background=new T.Color(0x9cc4e8);scene.fog=new T.Fog(0x9cc4e8,300,2600);
const camera=new T.PerspectiveCamera(55,1,0.1,8000);
scene.add(new T.HemisphereLight(0xdfefff,0x39402f,0.85));
const sun=new T.DirectionalLight(0xffffff,0.9);sun.position.set(-300,600,200);scene.add(sun);
// ---------------- cores
function turbo(u){u=clamp(u,0,1);const s=[[0.19,0.07,0.23],[0.27,0.5,0.95],[0.1,0.85,0.8],[0.45,0.95,0.3],[0.95,0.85,0.15],[0.95,0.45,0.1],[0.6,0.05,0.05]];
 const p=u*(s.length-1),i=Math.min(Math.floor(p),s.length-2),f=p-i;return s[i].map((a,k)=>a+(s[i+1][k]-a)*f);}
// ---------------- pista
const n=TR.x.length;let zmin=1e18,zmax=-1e18;for(const z of TR.z){zmin=Math.min(zmin,z);zmax=Math.max(zmax,z);}
let xmin=1e9,xmax=-1e9,ymin=1e9,ymax=-1e9;
const L=[],R=[];
for(let i=0;i<n;i++){const nx=-Math.sin(TR.psi[i]),ny=Math.cos(TR.psi[i]),h=TR.w[i]/2;
 L.push([TR.x[i]+nx*h,TR.y[i]+ny*h,TR.z[i]]);R.push([TR.x[i]-nx*h,TR.y[i]-ny*h,TR.z[i]]);
 for(const p of [L[i],R[i]]){xmin=Math.min(xmin,p[0]);xmax=Math.max(xmax,p[0]);ymin=Math.min(ymin,p[1]);ymax=Math.max(ymax,p[1]);}}
const base=zmin-4,ext=Math.max(xmax-xmin,ymax-ymin),cx=(xmin+xmax)/2,cy=(ymin+ymax)/2;
const mx=a=>a.reduce((p,c)=>c>p?c:p,-1e18),mnf=a=>a.reduce((p,c)=>c<p?c:p,1e18);
const vmax=Math.max(mx(TR.spd),1),vmin=Math.min(mnf(TR.spd.filter(v=>v>=0)),vmax);
const nseg=TR.closed?n:n-1;
const pos=new Float32Array(n*6),col=new Float32Array(n*6),idx=[];
for(let i=0;i<n;i++){const a=iso(...L[i]),b=iso(...R[i]);pos.set([a.x,a.y,a.z,b.x,b.y,b.z],i*6);}
for(let i=0;i<nseg;i++){const j=(i+1)%n;idx.push(2*i,2*i+1,2*j,2*i+1,2*j+1,2*j);}
const tgeo=new T.BufferGeometry();tgeo.setAttribute('position',new T.BufferAttribute(pos,3));tgeo.setAttribute('color',new T.BufferAttribute(col,3));tgeo.setIndex(idx);
function paintTrack(mode){for(let i=0;i<n;i++){let c;
  if(mode==='spd'&&TR.spd[i]>=0)c=turbo((TR.spd[i]-vmin)/Math.max(vmax-vmin,1));else{const g=0.2+0.03*Math.sin(i*0.7);c=[g,g,g+0.02];}
  col.set([...c,...c],i*6);}tgeo.attributes.color.needsUpdate=true;}
paintTrack(D.meta.heatmap?'spd':'asf');
scene.add(new T.Mesh(tgeo,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1})));
function edgeLine(P,color){const a=[];for(let i=0;i<(TR.closed?n+1:n);i++){const p=P[i%n],v=iso(p[0],p[1],p[2]+0.04);a.push(v.x,v.y,v.z);}
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(a,3));scene.add(new T.Line(g,new T.LineBasicMaterial({color})));}
edgeLine(L,0xffffff);edgeLine(R,0xffffff);
// cortinas (mostram a elevação) e base
function skirt(P,flip){const p=new Float32Array(n*6),c=new Float32Array(n*6),ix=[];
 for(let i=0;i<n;i++){const a=iso(P[i][0],P[i][1],P[i][2]),b=iso(P[i][0],P[i][1],base);p.set([a.x,a.y,a.z,b.x,b.y,b.z],i*6);c.set([.32,.28,.22,.1,.1,.1],i*6);}
 for(let i=0;i<nseg;i++){const j=(i+1)%n;ix.push(2*i,2*i+1,2*j,2*i+1,2*j+1,2*j);}
 const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(p,3));g.setAttribute('color',new T.BufferAttribute(c,3));g.setIndex(ix);
 scene.add(new T.Mesh(g,new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide})));}
skirt(L);skirt(R);
const ground=new T.Mesh(new T.PlaneGeometry(ext*2.2,ext*2.2),new T.MeshLambertMaterial({color:0x2d3b2a}));
ground.rotation.x=-PI/2;ground.position.set(cx,base-0.05,-cy);scene.add(ground);
const grid=new T.GridHelper(ext*2.2,Math.round(ext*2.2/50),0x4a5a47,0x3a4838);grid.position.set(cx,base,-cy);scene.add(grid);
{ // linha de largada/chegada
 const q=new T.Group();q.position.copy(iso(TR.x[0],TR.y[0],TR.z[0]+0.06));q.rotation.y=TR.psi[0];
 const m=new T.Mesh(new T.PlaneGeometry(1.6,TR.w[0]),new T.MeshBasicMaterial({color:0xffffff,side:T.DoubleSide}));m.rotation.x=-PI/2;q.add(m);scene.add(q);}
// trajetória percorrida
const trail=(()=>{const p=new Float32Array(N*3),c=new Float32Array(N*3),sp=mx(F.speed),mn=mnf(F.speed);
 for(let i=0;i<N;i++){const v=iso(F.x[i],F.y[i],F.z[i]+0.07),k=turbo((F.speed[i]-mn)/Math.max(sp-mn,1));p.set([v.x,v.y,v.z],i*3);c.set(k,i*3);}
 const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(p,3));g.setAttribute('color',new T.BufferAttribute(c,3));
 const l=new T.Line(g,new T.LineBasicMaterial({vertexColors:true}));scene.add(l);return l;})();
// ---------------- carro
const cg=C.cg,mat=(c,o)=>new T.MeshStandardMaterial(Object.assign({color:c,roughness:.55,metalness:.15,flatShading:true},o||{}));
const root=new T.Group();root.rotation.order='YZX';scene.add(root);
const body=new T.Group();body.rotation.order='ZXY';root.add(body);
const loc=(x,y,z)=>iso(x-cg[0],y-cg[1],z-cg[2]);          // hardpoints -> local do corpo (origem no CG)
function taper(x0,x1,w0,w1,b0,t0_,b1,t1_,m,y0){y0=y0||0;const V=[];
 for(const [x,w,b,t] of [[x0,w0,b0,t0_],[x1,w1,b1,t1_]])for(const [yy,zz] of [[-w/2,b],[w/2,b],[w/2,t],[-w/2,t]]){const v=loc(x,yy+y0,zz);V.push(v.x,v.y,v.z);}
 const ix=[0,1,2,0,2,3,4,6,5,4,7,6,0,4,5,0,5,1,1,5,6,1,6,2,2,6,7,2,7,3,3,7,4,3,4,0];
 const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(V,3));g.setIndex(ix);g.computeVertexNormals();
 const me=new T.Mesh(g,m);body.add(me);return me;}
function box(x0,x1,y0,y1,z0,z1,m){const g=new T.BoxGeometry(x1-x0,z1-z0,y1-y0),me=new T.Mesh(g,m);
 me.position.copy(loc((x0+x1)/2,(y0+y1)/2,(z0+z1)/2));body.add(me);return me;}
const sf=C.susp_f,sr=C.susp_r,xf=sf.wheel_center[0],xr=sr.wheel_center[0],tf=2*sf.wheel_center[1],trr=2*sr.wheel_center[1];
const red=mat(0xd32f2f),carbon=mat(0x1c1f24,{roughness:.8}),white=mat(0xf0f0f0),grey=mat(0x6e7681,{metalness:.5});
const zt=Math.max(C.ztop+0.03,0.42);
taper(xf+0.78,xf+0.22,0.12,0.40,0.09,0.20,0.09,zt,red);                // nariz (sobe até a antepara)
taper(xf+0.22,xf-0.30,0.40,0.42,0.09,zt,0.09,zt,red);                  // antepara dianteira (cobre rockers e molas)
taper(xf-0.30,xr+0.62,0.42,0.46,0.09,0.34,0.09,0.42,red);              // monocoque (cockpit)
taper(xr+0.62,xr-0.30,0.46,0.30,0.09,0.50,0.11,0.30,red);              // capô do motor
for(const s of[-1,1])taper(xf-0.30-1.0,xf-0.30-0.25,0.18,0.18,0.10,0.34,0.10,0.34,mat(0x30363d),s*0.34);    // sidepods
box(xr+0.1,xf+0.5,-0.32,0.32,0.05,0.075,carbon);                       // assoalho
{const ww=tf/2+0.18;box(xf+0.62,xf+0.84,-ww,ww,0.06,0.085,carbon);for(const s of[-1,1])box(xf+0.56,xf+0.90,s*ww-0.01,s*ww+0.01,0.04,0.22,red);}
{const ww=0.46,zw=C.box[2]+0.62;box(xr-0.42,xr-0.14,-ww,ww,zw,zw+0.02,carbon);box(xr-0.50,xr-0.22,-ww,ww,zw+0.12,zw+0.14,carbon);
 for(const s of[-1,1]){box(xr-0.52,xr-0.12,s*ww-0.01,s*ww+0.01,zw-0.05,zw+0.2,red);box(xr-0.30,xr-0.26,s*0.12-0.015,s*0.12+0.015,0.4,zw,carbon);}}
{const hx=xr+0.78,pts=[[hx,-0.22,0.38],[hx,-0.19,0.62],[hx-0.04,-0.1,0.78],[hx-0.04,0.1,0.78],[hx,0.19,0.62],[hx,0.22,0.38]].map(p=>loc(...p));
 body.add(new T.Mesh(new T.TubeGeometry(new T.CatmullRomCurve3(pts),24,0.018,6),grey));}
const dx=C.driver_x,driver=new T.Group();body.add(driver);{const h=new T.Mesh(new T.SphereGeometry(0.115,14,10),mat(0xffd33d));h.position.copy(loc(dx,0,0.56));driver.add(h);const tz=new T.Mesh(new T.BoxGeometry(0.24,0.2,0.32),mat(0x2a6fdb));tz.position.copy(loc(dx-0.1,0,0.40));driver.add(tz);}
const headLocal=loc(dx+0.03,0,0.60);
// rodas
const wheels={};const dir={fl:[1,1],fr:[1,-1],rl:[0,1],rr:[0,-1]};
function makeWheel(c){const front=c[0]==='f',S=front?sf:sr,sd=dir[c][1],r=front?C.rf:C.rr,w=front?C.tire_w_f:C.tire_w_r,rot=front?C.rotor_f:C.rotor_r;
 const pivot=new T.Group(),steer=new T.Group(),spin=new T.Group();steer.rotation.order='YXZ';root.add(pivot);pivot.add(steer);steer.add(spin);
 const tire=new T.Mesh(new T.CylinderGeometry(r,r,w,32),mat(0x15181c,{roughness:.9,emissive:0x000000}));tire.rotation.x=PI/2;spin.add(tire);
 const rim=new T.Mesh(new T.CylinderGeometry(r*0.62,r*0.62,w*0.94,24),mat(0xb0b6bd,{metalness:.7}));rim.rotation.x=PI/2;spin.add(rim);
 for(let k=0;k<5;k++){const sp=new T.Mesh(new T.BoxGeometry(r*1.15,0.03,0.03),mat(0x3b4048));sp.rotation.z=k*PI/5;sp.position.z=-sd*w*0.46;spin.add(sp);}
 const mk=new T.Mesh(new T.BoxGeometry(0.04,r*0.28,w*1.02),mat(0xffffff));mk.position.y=r*0.86;spin.add(mk);
 const disc=new T.Mesh(new T.CylinderGeometry(rot,rot,0.01,24),mat(0x888888,{emissive:0x000000}));disc.rotation.x=PI/2;disc.position.z=sd*w*0.3;spin.add(disc);
 const cal=new T.Mesh(new T.BoxGeometry(0.1,0.07,0.04),mat(0xe0a800));cal.position.set(0,rot,sd*w*0.3);steer.add(cal);
 wheels[c]={pivot,steer,spin,tire,disc,wc:S.wheel_center.slice(),sd,r};wheels[c].wc[1]=Math.abs(wheels[c].wc[1])*sd;}
W4.forEach(makeWheel);
// suspensão (cilindros finos entre dois pontos; pontos do chassi seguem o corpo, os da manga seguem a roda)
const links=[];const Y=new T.Vector3(0,1,0);
function mkLink(col){const m=new T.Mesh(new T.CylinderGeometry(0.008,0.008,1,5),new T.MeshBasicMaterial({color:col}));root.add(m);return m;}
function setLink(m,a,b){const d=b.clone().sub(a),len=d.length();m.position.copy(a).addScaledVector(d,0.5);m.scale.set(1,Math.max(len,1e-4),1);m.quaternion.setFromUnitVectors(Y,d.normalize());}
const mir=(p,sd)=>[p[0],Math.abs(p[1])*sd,p[2]];
W4.forEach(c=>{const S=c[0]==='f'?sf:sr,sd=dir[c][1],P=k=>mir(S[k],sd);
 const add=(ka,kb,col,bBody)=>links.push({c,m:mkLink(col),a:P(ka),b:P(kb),kb,bBody:!!bBody});
 add('uca_front','uca_outer',0xf0883e);add('uca_rear','uca_outer',0xf0883e);add('lca_front','lca_outer',0xf0883e);add('lca_rear','lca_outer',0xf0883e);
 add('tie_inner','tie_outer',0x39c5cf);
 if(S.actuation==='pushrod'){add('rocker_pushrod','pushrod_outer',0xe3b341);add('spring_chassis','rocker_spring',0xff7b72,true);}
 else add('spring_chassis','pushrod_outer',0xff7b72);});
const bodyPt=p=>iso(p[0]-cg[0],p[1]-cg[1],p[2]-cg[2]).applyMatrix4(body.matrix);
// sombra
const shadow=new T.Mesh(new T.CircleGeometry(1,24),new T.MeshBasicMaterial({color:0,transparent:true,opacity:0.32,depthWrite:false}));
shadow.rotation.x=-PI/2;shadow.scale.set((xf-xr+1.0)/2,(Math.max(tf,trr)+0.4)/2,1);shadow.position.y=0.03;
{const g=new T.Group();g.add(shadow);root.add(g);shadow.position.set(-(cg[0]-(xf+xr)/2),0.03,0);}
// ---------------- estado / reprodução
let t=t0,playing=true,rate=1,exag=1,camMode='chase';
const KEYS=['x','y','psi','z','grade','roll','pitch','heave','steerw','speed','vref','thr','brk','rpm','ax','ay','fuel','dist','lat','gutil','yaw'];
W4.forEach(c=>['ws','cam','spin','fz','ut','bt','tr'].forEach(p=>KEYS.push(p+'_'+c)));
const S={};let ci=0;
const LAPS=D.meta.laps&&D.meta.laps.length?D.meta.laps:[{lap:1,t_start:t0,time:t1-t0,v_start:0,v_end:0}];
const lapT0=k=>(LAPS.find(l=>l.lap===k)||{t_start:t0}).t_start;
function sample(tt){tt=clamp(tt,t0,t1);while(ci<N-2&&F.t[ci+1]<=tt)ci++;while(ci>0&&F.t[ci]>tt)ci--;
 const f=clamp((tt-F.t[ci])/(F.t[ci+1]-F.t[ci]||1),0,1);for(const k of KEYS){const a=F[k];S[k]=a[ci]+(a[ci+1]-a[ci])*f;}S.gear=F.gear[f<0.5?ci:ci+1];S.lap=F.lap[f<0.5?ci:ci+1];return S;}
const tmp=new T.Vector3(),tmp2=new T.Vector3();
function pose(s){
 root.position.copy(iso(s.x,s.y,s.z));root.rotation.y=s.psi;root.rotation.z=s.grade;
 body.position.set(0,cg[2]+s.heave*exag,0);body.rotation.z=-s.pitch*exag;body.rotation.x=s.roll*exag;body.updateMatrix();
 for(const c of W4){const w=wheels[c];
  w.pivot.position.copy(iso(w.wc[0]-cg[0],w.wc[1]-cg[1],w.r));
  w.steer.rotation.y=s['ws_'+c];w.steer.rotation.x=s['cam_'+c];w.spin.rotation.z=-s['spin_'+c];
  const ut=clamp(s['ut_'+c],0,1);const ue=optTire?Math.pow(Math.max(ut-0.45,0)/0.55,2):0;w.tire.material.emissive.setRGB(ue*0.8,ue*0.2,0);
  const bt=clamp(s['bt_'+c]/BT_REF,0,1);w.disc.material.emissive.setRGB(bt,bt*0.25,0);}
 driver.visible=camMode!=='onboard';
 for(const l of links){l.m.visible=optSusp&&camMode!=='onboard';if(!l.m.visible)continue;
  const w=wheels[l.c],a=bodyPt(l.a);let b;
  if(l.bBody)b=bodyPt(l.b);
  else{let rx=l.b[0]-w.wc[0],ry=l.b[1]-w.wc[1];
   if(l.kb==='tie_outer'){const g=s['ws_'+l.c],cs=Math.cos(g),sn=Math.sin(g),x2=rx*cs-ry*sn;ry=rx*sn+ry*cs;rx=x2;}
   b=iso(rx,ry,l.b[2]-w.wc[2]).add(w.pivot.position);}
  setLink(l.m,a,b);}
}
const BT_REF=Math.max(300,C.mass*0.9*0.2);   // torque de freio de referência p/ o brilho do disco [N m]
let optTire=true,optSusp=true;
// ---------------- câmeras
const cams=[['chase','Perseguição'],['onboard','Onboard'],['tv','TV (pista)'],['top','Aérea'],['free','Livre'],['over','Visão geral']];
cams.forEach(([k,nm],i)=>{const b=document.createElement('button');b.textContent=(i+1)+' '+nm;b.dataset.k=k;b.onclick=()=>setCam(k);$('cams').appendChild(b);});
function setCam(k){camMode=k;[...$('cams').children].forEach(b=>b.classList.toggle('on',b.dataset.k===k));if(k==='over')resetOver();}
let orb={th:0.9,ph:0.9,r:12},ovr={th:0.6,ph:0.8,r:ext*1.1,tx:cx,ty:0,tz:-cy},camYaw=0,tvPos=null,first=true;
function resetOver(){ovr={th:0.6,ph:0.8,r:ext*1.1,tx:cx,ty:(zmin+zmax)/2,tz:-cy};}
const el=renderer.domElement;let drag=null;
el.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,b:e.button};el.setPointerCapture(e.pointerId);});
el.addEventListener('pointerup',()=>drag=null);
el.addEventListener('pointermove',e=>{if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;drag.x=e.clientX;drag.y=e.clientY;
 const o=camMode==='over'?ovr:orb;if(drag.b===2&&camMode==='over'){const k=o.r*0.0016;o.tx-=Math.cos(o.th)*dx*k;o.tz-=Math.sin(o.th)*dx*k;o.tx+=Math.sin(o.th)*dy*k;o.tz-=Math.cos(o.th)*dy*k;}
 else{o.th-=dx*0.006;o.ph=clamp(o.ph+dy*0.006,0.05,1.5);}if(camMode!=='free'&&camMode!=='over')setCam('free');});
el.addEventListener('contextmenu',e=>e.preventDefault());
el.addEventListener('wheel',e=>{e.preventDefault();const o=camMode==='over'?ovr:orb;o.r=clamp(o.r*(1+Math.sign(e.deltaY)*0.1),camMode==='over'?30:3,camMode==='over'?ext*4:200);
 if(camMode!=='free'&&camMode!=='over')setCam('free');},{passive:false});
function updateCamera(dt){const car=root.position;
 const fw=tmp.set(Math.cos(S.psi),0,-Math.sin(S.psi));
 if(camMode==='chase'){let d=S.psi-camYaw;d=Math.atan2(Math.sin(d),Math.cos(d));camYaw+=d*Math.min(1,dt*3);if(first){camYaw=S.psi;first=false;}
  camera.position.set(car.x-Math.cos(camYaw)*6.5,car.y+2.6,car.z+Math.sin(camYaw)*6.5);camera.up.set(0,1,0);camera.lookAt(car.x+fw.x*4,car.y+0.7,car.z+fw.z*4);}
 else if(camMode==='onboard'){root.updateMatrixWorld(true);camera.position.copy(body.localToWorld(headLocal.clone()));camera.up.set(0,1,0);
  const q=new T.Quaternion();body.getWorldQuaternion(q);q.multiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(0,1,0),-PI/2));camera.quaternion.copy(q);}
 else if(camMode==='tv'){const sx=iso(S.x,S.y,S.z);
  if(!tvPos||tvPos.distanceTo(sx)>140||sx.clone().sub(tvPos).dot(fw)>20){let k=Math.round(S.dist/TR.ds)+Math.round(70/TR.ds);k=TR.closed?((k%n)+n)%n:clamp(k,0,n-1);
   const nx=-Math.sin(TR.psi[k]),ny=Math.cos(TR.psi[k]),o=TR.w[k]/2+7;tvPos=iso(TR.x[k]+nx*o,TR.y[k]+ny*o,TR.z[k]+4.5);}
  camera.position.copy(tvPos);camera.up.set(0,1,0);camera.lookAt(car.x,car.y+0.5,car.z);const fov=clamp(55*14/Math.max(tvPos.distanceTo(car),14),12,55);if(Math.abs(camera.fov-fov)>0.3){camera.fov=fov;camera.updateProjectionMatrix();}}
 else if(camMode==='top'){camera.position.set(car.x,car.y+75,car.z+0.001);camera.up.set(fw.x,0,fw.z);camera.lookAt(car.x,car.y,car.z);}
 else{const o=camMode==='over'?ovr:orb,tx=camMode==='over'?o.tx:car.x,ty=camMode==='over'?o.ty:car.y+0.4,tz=camMode==='over'?o.tz:car.z;
  camera.position.set(tx+o.r*Math.cos(o.ph)*Math.cos(o.th),ty+o.r*Math.sin(o.ph),tz+o.r*Math.cos(o.ph)*Math.sin(o.th));camera.up.set(0,1,0);camera.lookAt(tx,ty,tz);}
 if(camMode!=='tv'&&camera.fov!==55){camera.fov=55;camera.updateProjectionMatrix();}}
// ---------------- HUD
$('title').textContent=D.meta.track;$('sub').innerHTML=D.meta.vehicle+(D.meta.result?' — '+D.meta.result:'')+' — '+Math.round(C.mass)+' kg<br><span id="legend">pista colorida pela velocidade da volta '+D.meta.heat_lap+': '+Math.round(vmin)+' (azul) → '+Math.round(vmax)+' km/h (vermelho)</span>';
{const p=D.meta.prov;$('prov').innerHTML='<details'+(p.ok?'':' open')+'><summary style="cursor:pointer">'+(p.ok?'<span style="color:#3fb950">✔</span> origem dos dados verificada':'<span style="color:#f0883e">⚠</span> origem dos dados NÃO verificada')+'</summary>'+p.source+'<br>'+p.items.map(i=>i[0]+': '+i[1]+' <span style="opacity:.55">'+i[2]+'</span>').join(' · ')+'<br>piloto: '+p.driver+'</details>';}
$('laps').innerHTML=LAPS.map(l=>'<b>volta '+l.lap+(l.lap===1&&D.meta.standing?' (de repouso)':l.lap>1?' (lançada)':'')+':</b> '+l.time.toFixed(2)+' s · V inicial '+(l.v_start*3.6).toFixed(1)+' km/h → V na largada '+(l.v_end*3.6).toFixed(1)+' km/h').join('<br>');
const wh=$('wheels');W4.forEach(c=>{const d=document.createElement('div');d.className='w';d.innerHTML='<span>'+c.toUpperCase()+'</span><b id="fz'+c+'">0</b><span id="tr'+c+'"></span><div class="bar" id="ub'+c+'"></div>';wh.appendChild(d);});
const gg=$('gg').getContext('2d'),gtrail=[];
function hud(s){$('spd').textContent=Math.round(s.speed);$('gearbox').textContent=s.gear<1?'N':Math.round(s.gear);
 $('mrpm').style.width=clamp(s.rpm/14000*100,0,100)+'%';$('vrpm').textContent=Math.round(s.rpm);$('mthr').style.width=s.thr*100+'%';$('mbrk').style.width=clamp(s.brk*100,0,100)+'%';
 $('wheel').style.transform='rotate('+s.steerw+'deg)';
 $('num').innerHTML='ax '+s.ax.toFixed(2)+' g · ay '+s.ay.toFixed(2)+' g<br>rolagem '+(s.roll*57.2958).toFixed(2)+'° · arfagem '+(s.pitch*57.2958).toFixed(2)+'°<br>comb. '+s.fuel.toFixed(3)+' kg · dist. '+s.dist.toFixed(0)+' m<br>aderência máx. '+(s.gutil*100).toFixed(0)+' %';
 for(const c of W4){$('fz'+c).textContent=Math.round(s['fz_'+c])+' N';$('tr'+c).textContent=s['tr_'+c].toFixed(1)+' mm';const u=clamp(s['ut_'+c],0,1.2);$('ub'+c).style.width=Math.min(u,1)*100+'%';$('ub'+c).style.background=u>0.95?'#f85149':u>0.8?'#d29922':'#3fb950';}
 const half=TR.w[clamp(Math.round(s.dist/TR.ds),0,n-1)]/2;$('warn').style.display=Math.abs(s.lat)>half?'block':'none';
 $('clock').textContent='volta '+s.lap+' de '+LAPS.length+' · t da volta '+(s.t-lapT0(s.lap)).toFixed(2)+' s · t total '+s.t.toFixed(2)+' s · dist. '+s.dist.toFixed(0)+' m';
 gtrail.push([s.ay,s.ax]);if(gtrail.length>40)gtrail.shift();gg.clearRect(0,0,96,96);gg.strokeStyle='rgba(255,255,255,.25)';
 for(const r of[1,2]){gg.beginPath();gg.arc(48,48,r*21,0,2*PI);gg.stroke();}gg.beginPath();gg.moveTo(4,48);gg.lineTo(92,48);gg.moveTo(48,4);gg.lineTo(48,92);gg.stroke();
 gtrail.forEach((p,i)=>{gg.fillStyle='rgba(88,166,255,'+(i/gtrail.length*0.7)+')';gg.fillRect(48-p[0]*21-2,48+p[1]*21-2,4,4);});
 gg.fillStyle='#f0883e';const p=gtrail[gtrail.length-1];gg.fillRect(48-p[0]*21-3,48+p[1]*21-3,6,6);}
// gráficos de traço (velocidade / pedais / ay) com cursor
const tc=$('trace'),stat=document.createElement('canvas');let tw=0,th=0;
function buildTrace(){const dpr=window.devicePixelRatio||1,w=tc.clientWidth,h=tc.clientHeight;if(!w||!h)return;tw=w;th=h;tc.width=stat.width=w*dpr;tc.height=stat.height=h*dpr;
 const g=stat.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,w,h);const X=i=>(F.t[i]-t0)/(t1-t0)*w,smax=Math.max(mx(F.speed),mx(F.vref),1);
 const line=(arr,col,y0,hh,vmn,vmx,dash)=>{g.beginPath();g.strokeStyle=col;g.lineWidth=1.3;g.setLineDash(dash||[]);const st=Math.max(1,Math.floor(N/w));
  for(let i=0;i<N;i+=st){const x=X(i),y=y0+hh-(arr[i]-vmn)/(vmx-vmn)*hh;i?g.lineTo(x,y):g.moveTo(x,y);}g.stroke();g.setLineDash([]);};
 line(F.vref,'#f0883e',2,h*0.55,0,smax,[4,3]);line(F.speed,'#e6edf3',2,h*0.55,0,smax);
 line(F.thr,'#3fb950',h*0.62,h*0.16,0,1);line(F.brk,'#f85149',h*0.62,h*0.16,0,1);line(F.ay,'#58a6ff',h*0.80,h*0.18,-2.5,2.5);
 g.strokeStyle='rgba(255,255,255,.45)';g.setLineDash([3,3]);g.fillStyle='rgba(255,255,255,.7)';g.font='10px system-ui';for(const l of LAPS){const x=(l.t_start-t0)/(t1-t0)*w;if(l.lap>1){g.beginPath();g.moveTo(x,0);g.lineTo(x,h);g.stroke();}g.fillText('V'+l.lap,x+3,h-4);}g.setLineDash([]);
 g.fillStyle='rgba(255,255,255,.5)';g.font='10px system-ui';g.fillText('velocidade / ref. (máx '+Math.round(smax)+' km/h)',4,11);g.fillText('acel./freio',4,h*0.62+9);g.fillText('ay',4,h*0.8+9);}
function drawTrace(){if(!tw)buildTrace();if(!tw)return;const dpr=window.devicePixelRatio||1,g=tc.getContext('2d');g.setTransform(1,0,0,1,0,0);g.clearRect(0,0,tc.width,tc.height);g.drawImage(stat,0,0);
 g.setTransform(dpr,0,0,dpr,0,0);const cx_=(t-t0)/(t1-t0)*tw;g.strokeStyle='#fff';g.lineWidth=1.5;g.beginPath();g.moveTo(cx_,0);g.lineTo(cx_,th);g.stroke();}
function seekFromX(e){const r=tc.getBoundingClientRect();t=t0+clamp((e.clientX-r.left)/r.width,0,1)*(t1-t0);}
tc.onpointerdown=e=>{seekFromX(e);tc.setPointerCapture(e.pointerId);tc.onpointermove=seekFromX;};tc.onpointerup=()=>tc.onpointermove=null;
const seek=$('seek');seek.oninput=()=>{t=t0+seek.value/1000*(t1-t0);};
// controles
$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'⏸':'▶';};
$('rate').onchange=e=>rate=parseFloat(e.target.value);
$('exag').oninput=e=>{exag=parseFloat(e.target.value);$('vexag').textContent=exag+'×';};
$('oTrail').onchange=e=>trail.visible=e.target.checked;$('oSusp').onchange=e=>optSusp=e.target.checked;$('oTire').onchange=e=>optTire=e.target.checked;
function setHeat(on){paintTrack(on?'spd':'asf');const lg=$('legend');if(lg)lg.style.display=on?'':'none';}
$('oHeat').checked=!!D.meta.heatmap;setHeat(!!D.meta.heatmap);$('oHeat').onchange=e=>setHeat(e.target.checked);
window.addEventListener('keydown',e=>{if(e.target.tagName==='SELECT')return;
 if(e.code==='Space'){e.preventDefault();$('play').click();}else if(e.code==='ArrowRight')t=Math.min(t1,t+1);else if(e.code==='ArrowLeft')t=Math.max(t0,t-1);
 else if(e.key==='h'||e.key==='H'){$('oHeat').checked=!$('oHeat').checked;setHeat($('oHeat').checked);}else if(e.key>='1'&&e.key<='6')setCam(cams[e.key-1][0]);else if(e.key===']'||e.key==='['){const o=[...$('rate').options],i=clamp(o.findIndex(x=>x.selected)+(e.key===']'?1:-1),0,o.length-1);$('rate').selectedIndex=i;rate=parseFloat(o[i].value);}});
function resize(){const w=window.innerWidth,h=window.innerHeight;renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();}
window.addEventListener('resize',()=>{resize();tw=0;});resize();setCam('chase');
// ---------------- laço
let last=performance.now();
function frame(now){const dt=Math.min((now-last)/1000,0.1);last=now;
 if(playing){t+=dt*rate;if(t>=t1)t=t0;}
 const s=sample(t);s.t=t;pose(s);updateCamera(dt);hud(s);seek.value=(t-t0)/(t1-t0)*1000;$('t').textContent=t.toFixed(2)+' s';drawTrace();
 renderer.render(scene,camera);requestAnimationFrame(frame);}
requestAnimationFrame(frame);
})();
</script></body></html>
'''


if __name__ == "__main__":
    sys.exit(main())
