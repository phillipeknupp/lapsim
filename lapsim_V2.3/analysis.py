"""
analysis.py
===========
Gera os gráficos de análise do veículo. Cada gráfico vira UM arquivo CSV na pasta de saída
(primeira coluna = eixo X do gráfico). Com png=True, também salva um PNG por gráfico
(requer matplotlib).

Para adicionar um gráfico novo: acrescente um GraphSpec em GRAPHS. As colunas disponíveis
estão em build_columns().
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from lapsim import Envelope, LapResult, SpeedProfile
from hardpoints import build_mass_model, expand_masses, kinematic_summary
from sevendof_core import G, Powertrain, SevenDofVehicle, Tire, VehicleParams, WHEELS, static_summary
from track import Track

W4 = ("fl", "fr", "rl", "rr")


@dataclass
class GraphSpec:
    key: str                       # nome do arquivo (sem extensão)
    title: str
    x: str                         # coluna do eixo X
    groups: Sequence[Sequence[str]]  # cada grupo = um subgráfico (PNG); no CSV tudo vai junto
    xlabel: str = ""
    kind: str = "line"             # "line" | "scatter"


# =============================================================================
# Colunas derivadas (tudo em unidades de engenharia)
# =============================================================================
def build_columns(res: LapResult, track: Track, profile: SpeedProfile) -> Dict[str, np.ndarray]:
    d = res.data
    c: Dict[str, np.ndarray] = {}
    deg, mm = np.degrees, 1000.0
    c["time_s"] = d["t"]
    c["dt_s"] = np.full_like(d["t"], res.dt)                  # passo de tempo entre linhas [s]
    c["distance_m"] = d["distance_m"]                         # distância DENTRO da volta
    c["lap"] = d["lap"] if "lap" in d else np.ones_like(d["t"])
    c["distance_total_m"] = d["distance_total"] if "distance_total" in d else d["distance_m"]
    c["x_m"], c["y_m"] = d["x"], d["y"]
    c["heading_deg"] = deg(d["psi"])                          # direção do carro (guinada absoluta) p/ o visualizador 3D
    c["speed_kmh"], c["speed_ref_kmh"] = d["speed"] * 3.6, d["speed_ref"] * 3.6
    c["speed_error_kmh"] = c["speed_kmh"] - c["speed_ref_kmh"]
    c["throttle_pct"], c["brake_pct"] = 100 * d["throttle"], 100 * d["brake"]
    c["steer_deg"] = deg(d["steer"])
    c["gear"], c["rpm"] = d["gear"], d["rpm"]
    c["ax_g"], c["ay_g"] = d["ax"] / G, d["ay"] / G
    c["yaw_rate_degs"], c["beta_deg"] = deg(d["r"]), deg(d["beta"])
    c["lat_error_m"], c["heading_error_deg"] = d["lat_error"], deg(d["heading_error"])
    c["path_curvature_1pm"] = d["kappa_path"]
    c["drag_n"], c["downforce_n"] = d["drag"], d["downforce"]
    c["heave_mm"], c["pitch_deg"], c["roll_deg"] = d["heave"] * mm, deg(d["pitch"]), deg(d["roll"])
    c["rh_front_mm"], c["rh_rear_mm"] = d["rh_front"] * mm, d["rh_rear"] * mm
    c["steer_torque_nm"] = d["steer_torque"]
    for w in W4:
        c[f"fz_{w}_n"] = d[f"fz_{w}"]
        c[f"fx_{w}_n"], c[f"fy_{w}_n"] = d[f"fx_{w}"], d[f"fy_{w}"]
        c[f"mz_{w}_nm"] = d[f"mz_{w}"]
        c[f"util_{w}"] = d[f"util_{w}"]
        c[f"kappa_{w}"] = d[f"kappa_{w}"]
        c[f"alpha_{w}_deg"] = deg(d[f"alpha_{w}"])
        c[f"camber_{w}_deg"] = deg(d[f"camber_{w}"])
        c[f"travel_{w}_mm"] = d[f"travel_{w}"] * mm
        c[f"omega_{w}_rads"] = d[f"omega_{w}"]                # rotação da roda [rad/s] (animação 3D)
    c["fuel_mass_kg"], c["fuel_flow_gs"] = d["fuel_mass"], d["fuel_flow"]
    dt_ = np.diff(d["t"], prepend=d["t"][0])
    c["fuel_used_g"] = np.cumsum(d["fuel_flow"] * dt_)
    c["steer_wheel_deg"], c["rack_mm"] = deg(d["steer_wheel"]), d["rack"] * mm
    c["brake_pressure_f_bar"], c["brake_pressure_r_bar"] = d["brake_pressure_f"] / 1e5, d["brake_pressure_r"] / 1e5
    for w in W4:
        c[f"brake_torque_{w}_nm"] = d[f"brake_torque_{w}"]
        c[f"wheel_steer_{w}_deg"] = deg(d[f"wheel_steer_{w}"])
        c[f"spring_force_{w}_n"] = d[f"spring_force_{w}"]
    c["long_force_front_n"] = c["fx_fl_n"] + c["fx_fr_n"]
    c["long_force_rear_n"] = c["fx_rl_n"] + c["fx_rr_n"]
    c["fz_total_n"] = sum(c[f"fz_{w}_n"] for w in W4)
    c["front_axle_load_pct"] = 100 * (c["fz_fl_n"] + c["fz_fr_n"]) / c["fz_total_n"]
    c["lat_transfer_front_n"] = 0.5 * (c["fz_fr_n"] - c["fz_fl_n"])
    c["lat_transfer_rear_n"] = 0.5 * (c["fz_rr_n"] - c["fz_rl_n"])
    c["alpha_front_deg"] = 0.5 * (c["alpha_fl_deg"] + c["alpha_fr_deg"])
    c["alpha_rear_deg"] = 0.5 * (c["alpha_rl_deg"] + c["alpha_rr_deg"])
    sgn = np.sign(c["yaw_rate_degs"])
    c["understeer_angle_deg"] = (c["alpha_front_deg"] - c["alpha_rear_deg"]) * sgn
    c["grip_util_max"] = np.max([c[f"util_{w}"] for w in W4], axis=0)
    c["elevation_m"] = np.array([track.at(s)["z"] for s in d["progress"]])
    c["grade_pct"] = 100 * np.tan(d["grade"])
    # referência QSS: tempo acumulado do perfil de velocidade
    qss = np.zeros_like(d["t"])
    t_lap0 = np.zeros_like(d["t"])                              # instante em que cada volta começou
    profs = res.profiles if getattr(res, "profiles", None) else [profile]
    for k, prof in enumerate(profs, start=1):
        m = c["lap"] == k
        if not m.any():
            continue
        vm = np.maximum(0.5 * (prof.v[:-1] + prof.v[1:]), 0.5)
        t_prof = np.concatenate(([0.0], np.cumsum(np.diff(prof.s) / vm)))
        qss[m] = np.interp(np.clip(d["progress"][m], 0, prof.s[-1]), prof.s, t_prof)
        t_lap0[m] = next((l["t_start"] for l in res.laps if l["lap"] == k), 0.0)
    c["qss_time_s"] = qss
    c["lap_time_s"] = c["time_s"] - t_lap0                      # tempo decorrido na volta atual
    c["delta_vs_qss_s"] = c["lap_time_s"] - qss
    return c


# =============================================================================
# Definição dos gráficos de simulação
# =============================================================================
def _w(prefix: str, suffix: str = "") -> List[str]:
    return [f"{prefix}_{w}{suffix}" for w in W4]


GRAPHS: List[GraphSpec] = [
    GraphSpec("01_velocidade_vs_distancia", "Velocidade real vs. referência", "distance_m",
              [["speed_kmh", "speed_ref_kmh"], ["elevation_m"]], "Distância [m]"),
    GraphSpec("02_pedais_esterco_marcha", "Comandos do piloto, marcha e rotação", "distance_m",
              [["throttle_pct", "brake_pct"], ["steer_deg", "steer_wheel_deg"], ["gear"], ["rpm"]],
              "Distância [m]"),
    GraphSpec("03_diagrama_gg", "Diagrama g-g", "ay_g", [["ax_g"]], "ay [g]", "scatter"),
    GraphSpec("04_trajetoria", "Trajetória percorrida (cor = velocidade)", "x_m",
              [["y_m"]], "X [m]", "scatter"),
    GraphSpec("06_aceleracoes_vs_distancia", "Acelerações e guinada", "distance_m",
              [["ax_g", "ay_g"], ["yaw_rate_degs"], ["beta_deg"]], "Distância [m]"),
    GraphSpec("07_cargas_verticais_rodas", "Carga vertical por roda", "distance_m",
              [_w("fz", "_n"), ["fz_total_n"]], "Distância [m]"),
    GraphSpec("08_transferencia_de_carga", "Transferência de carga", "distance_m",
              [["lat_transfer_front_n", "lat_transfer_rear_n"], ["front_axle_load_pct"]],
              "Distância [m]"),
    GraphSpec("09_slip_longitudinal", "Slip longitudinal por roda", "distance_m",
              [_w("kappa")], "Distância [m]"),
    GraphSpec("10_angulo_de_deriva_pneus", "Ângulo de deriva por roda", "distance_m",
              [_w("alpha", "_deg")], "Distância [m]"),
    GraphSpec("11_forcas_dos_pneus", "Forças dos pneus (referencial da roda)", "distance_m",
              [_w("fx", "_n"), _w("fy", "_n")], "Distância [m]"),
    GraphSpec("12_uso_de_atrito_pneus", "Uso do atrito |F|/(mu Fz)", "distance_m",
              [_w("util"), ["grip_util_max"]], "Distância [m]"),
    GraphSpec("13_ride_heave_pitch_roll", "Heave, pitch, roll e altura de rodagem", "distance_m",
              [["heave_mm"], ["pitch_deg"], ["roll_deg"], ["rh_front_mm", "rh_rear_mm"]],
              "Distância [m]"),
    GraphSpec("14_curso_suspensao", "Curso da suspensão (+ = compressão)", "distance_m",
              [_w("travel", "_mm")], "Distância [m]"),
    GraphSpec("15_cambagem", "Cambagem por roda (+ = topo p/ direita)", "distance_m",
              [_w("camber", "_deg")], "Distância [m]"),
    GraphSpec("16_torque_autoalinhante", "Torque auto-alinhante e torque de esterço", "distance_m",
              [_w("mz", "_nm"), ["steer_torque_nm"]], "Distância [m]"),
    GraphSpec("17_aerodinamica", "Arrasto e downforce", "distance_m",
              [["drag_n", "downforce_n"], ["speed_kmh"]], "Distância [m]"),
    GraphSpec("19_dinamica_lateral", "Esterço, guinada e deriva do veículo", "distance_m",
              [["steer_deg"], ["yaw_rate_degs"], ["beta_deg"], ["lat_error_m"]], "Distância [m]"),
    GraphSpec("20_balanco_subesterco", "Balanço (ângulo de subesterço vs ay)", "ay_g",
              [["understeer_angle_deg"], ["alpha_front_deg", "alpha_rear_deg"]], "ay [g]", "scatter"),
    GraphSpec("34_freios_pressao_torque", "Freios: pedal, pressão de linha e torque por roda", "distance_m",
              [["brake_pct"], ["brake_pressure_f_bar", "brake_pressure_r_bar"], _w("brake_torque", "_nm")],
              "Distância [m]"),
    GraphSpec("35_direcao_esterco_por_roda", "Direção: volante, cremalheira e esterço de cada roda", "distance_m",
              [["steer_wheel_deg"], ["rack_mm"], _w("wheel_steer", "_deg")], "Distância [m]"),
    GraphSpec("36_forca_na_mola", "Força na mola por roda", "distance_m",
              [_w("spring_force", "_n")], "Distância [m]"),
    GraphSpec("37_consumo_combustivel", "Combustível: massa restante, vazão e consumo acumulado", "distance_m",
              [["fuel_mass_kg"], ["fuel_flow_gs"], ["fuel_used_g"]], "Distância [m]"),
    GraphSpec("21_delta_tempo_vs_qss", "Diferença de tempo vs. perfil de referência", "distance_m",
              [["delta_vs_qss_s"], ["time_s"]], "Distância [m]"),
]



# =============================================================================
# Diagrama de balanceamento de frenagem (freio ideal x real) e aproveitamento de aderência
# =============================================================================
def brake_balance_tables(car: SevenDofVehicle, speeds=(0.0, 20.0, 35.0)) -> Dict[str, Dict[str, np.ndarray]]:
    """Curva de frenagem ideal (I), linha real do freio, linhas de travamento F/T e de
    desaceleração constante; e a fração de frenagem/atrito requerido por eixo vs. desaceleração."""
    ae, m = car.p.aero, car.mass
    W, L, a, b, h, fb = m * G, car.L, car.a, car.b, car.h, car.fb
    beta = car.bs.force_fraction_front()
    df = lambda v: 0.5 * ae.rho * ae.cl_a * v * v
    dr = lambda v: 0.5 * ae.rho * ae.cd_a * v * v
    mu_grid = np.linspace(0.05, 2.4, 240)
    ff_max = 4500.0
    f_f = np.linspace(0.0, ff_max, 181)
    t1: Dict[str, np.ndarray] = {"front_brake_force_n": f_f}
    for v in speeds:                                   # curva ideal: ambos os eixos no limite, mesmo mu
        a_t = (mu_grid * (W + df(v)) + dr(v)) / m
        fzf = W * b / L + df(v) * fb + m * a_t * h / L
        fzr = W * a / L + df(v) * (1 - fb) - m * a_t * h / L
        t1[f"ideal_rear_force_v{int(v)}_n"] = np.interp(f_f, mu_grid * fzf, mu_grid * fzr, right=np.nan)
    t1["real_rear_force_n"] = f_f * (1.0 - beta) / beta       # linha real (bias constante)
    for mu in (0.8, 1.2, 1.6, 2.0):                    # travamento (v = 0): F = frente, R = traseira
        hl = mu * h / L
        fr = (f_f * (1 - hl) - mu * W * b / L) / hl
        t1[f"front_lock_mu{mu:.1f}_n"] = np.where(fr >= 0, fr, np.nan)
        rr = (mu * W * a / L - hl * f_f) / (1 + hl)
        t1[f"rear_lock_mu{mu:.1f}_n"] = np.where(rr >= 0, rr, np.nan)
    for z in (0.4, 0.8, 1.2, 1.6):                     # desaceleração constante (v = 0)
        fr = m * G * z - f_f
        t1[f"decel_{z:.1f}g_rear_force_n"] = np.where(fr >= 0, fr, np.nan)

    z = np.linspace(0.05, 2.2, 108)
    t2: Dict[str, np.ndarray] = {"decel_g": z}
    for v in (0.0, 30.0):
        fb_tot = np.maximum(m * G * z - dr(v), 0.0)
        fzf = W * b / L + df(v) * fb + m * G * z * h / L
        fzr = W * a / L + df(v) * (1 - fb) - m * G * z * h / L
        ffr, frr = beta * fb_tot, (1 - beta) * fb_tot
        sfx = f"_v{int(v)}"
        t2["ideal_front_fraction_pct" + sfx] = 100 * fzf / (fzf + fzr)
        t2["real_front_fraction_pct" + sfx] = np.full_like(z, 100 * beta)
        t2["mu_required_front" + sfx] = ffr / np.maximum(fzf, 1.0)
        t2["mu_required_rear" + sfx] = frr / np.maximum(fzr, 1.0)
        t2["mu_available_front" + sfx] = np.array([car.tires[0].mu(max(f_ / 2, 1.0))[0] for f_ in fzf])
        t2["mu_available_rear" + sfx] = np.array([car.tires[2].mu(max(f_ / 2, 1.0))[0] for f_ in fzr])
    return {"31_diagrama_balanceamento_frenagem": t1, "32_aproveitamento_aderencia_frenagem": t2}


def kinematics_tables(car: SevenDofVehicle) -> Dict[str, Dict[str, np.ndarray]]:
    """Curvas de cinemática (hardpoints -> cambagem, toe, MR, centro de rolagem, direção)."""
    g = car.geo
    kf, kr = g.kin_front, g.kin_rear
    mm = 1000.0
    out: Dict[str, Dict[str, np.ndarray]] = {}
    jf = kf.j0
    out["40_cinematica_cambagem_vs_curso"] = dict(
        travel_mm=kf.tr * mm, camber_front_sae_deg=-np.degrees(kf.cam[jf]),
        camber_rear_sae_deg=-np.degrees(np.interp(kf.tr, kr.tr, kr.cam[0])))
    out["41_cinematica_toe_vs_curso"] = dict(
        travel_mm=kf.tr * mm, toe_in_front_deg=-np.degrees(kf.ste[jf]),
        toe_in_rear_deg=-np.degrees(np.interp(kf.tr, kr.tr, kr.ste[0])))
    kfr = lambda arr: np.interp(kf.tr, kr.tr, arr)
    out["42_razao_de_movimento_vs_curso"] = dict(
        travel_mm=kf.tr * mm, motion_ratio_front=kf.mr, motion_ratio_rear=kfr(kr.mr),
        spring_compression_front_mm=kf.delta * mm, spring_compression_rear_mm=kfr(kr.delta) * mm,
        wheel_rate_front_npm=car.ks[0] * kf.mr ** 2, wheel_rate_rear_npm=car.ks[2] * kfr(kr.mr) ** 2)
    out["43_centro_de_rolagem_vs_curso"] = dict(
        travel_mm=kf.tr * mm, roll_center_front_mm=kf.dy * kf.ycp * mm,
        roll_center_rear_mm=kfr(kr.dy * kr.ycp) * mm,
        track_change_front_mm=(kf.ycp - kf.ycp[len(kf.tr) // 2]) * mm,
        track_change_rear_mm=kfr(kr.ycp - kr.ycp[len(kr.tr) // 2]) * mm)
    L, h = car.L, car.h
    out["44_anti_dive_squat_vs_curso"] = dict(
        travel_mm=kf.tr * mm, dxcp_dq_front=kf.dx, dxcp_dq_rear=kfr(kr.dx),
        anti_dive_front_pct=100 * kf.dx * L / h, anti_squat_rear_pct=-100 * kfr(kr.dx) * L / h)
    i0 = len(kf.tr) // 2
    dl = kf.ste[:, i0]
    dr_ = -dl[::-1]
    mean = 0.5 * (dl + dr_)
    ack = np.full_like(mean, np.nan)
    for i, dm in enumerate(mean):
        if abs(dm) > 1e-3:
            R = L / math.tan(abs(dm))
            ideal = math.atan(L / (R - g.track_front / 2)) - math.atan(L / (R + g.track_front / 2))
            ack[i] = math.degrees(ideal)
    inner_minus_outer = np.where(mean > 0, np.abs(dl) - np.abs(dr_), np.abs(dr_) - np.abs(dl))
    out["45_direcao_esterco_vs_cremalheira"] = dict(
        rack_mm=kf.racks * mm, steering_wheel_deg=360 * kf.racks / g.rack_per_rev,
        steer_left_deg=np.degrees(dl), steer_right_deg=np.degrees(dr_), steer_mean_deg=np.degrees(mean),
        actual_inner_minus_outer_deg=np.degrees(inner_minus_outer), ackermann_ideal_diff_deg=ack)
    return out


def _hardpoint_rows(car: SevenDofVehicle):
    hp = car.geo.hp
    rows = []
    for tag, hs in (("front", hp.susp_front), ("rear", hp.susp_rear)):
        for name in ("uca_front", "uca_rear", "uca_outer", "lca_front", "lca_rear", "lca_outer", "tie_inner",
                     "tie_outer", "wheel_center", "pushrod_outer", "rocker_pushrod", "rocker_spring",
                     "rocker_axis_a", "rocker_axis_b", "spring_chassis"):
            x, y, z = getattr(hs, name)
            if abs(x) + abs(y) + abs(z) == 0:
                continue
            rows.append((f"{tag}_{name}", "L", x, y, z))
            rows.append((f"{tag}_{name}", "R", x, -y, z))
    return rows


# =============================================================================
# Gráficos estáticos (pista, envelope, motor, pneus, veículo)
# =============================================================================
def _static_tables(track: Track, env: Envelope, profile: SpeedProfile,
                   car: SevenDofVehicle) -> Dict[str, Dict[str, np.ndarray]]:
    p = car.p
    out: Dict[str, Dict[str, np.ndarray]] = {}
    out["05_linha_central_pista"] = dict(s_m=track.s, x_m=track.x, y_m=track.y, z_m=track.z,
                                         heading_deg=np.degrees(track.psi),
                                         curvature_1pm=track.kappa,
                                         radius_m=1.0 / np.maximum(np.abs(track.kappa), 1e-6),
                                         grade_pct=100 * np.tan(track.grade),
                                         speed_ref_kmh=profile.v * 3.6)
    tab = env.table()
    out["22_envelope_desempenho"] = {k: np.array([r[k] for r in tab]) for k in tab[0]}
    pt = Powertrain(p.powertrain)
    rpm = np.linspace(p.powertrain.rpm_table[0], p.powertrain.rpm_table[-1], 80)
    tq = np.array([pt.wot_torque(r) for r in rpm])
    out["23_curva_motor"] = dict(rpm=rpm, torque_nm=tq, power_kw=tq * rpm * 2 * math.pi / 60 / 1000)
    # velocidade por marcha em função do rpm
    out["24_velocidade_por_marcha"] = dict(rpm=rpm, **{
        f"speed_gear{i + 1}_kmh": rpm * 2 * math.pi / 60 / (g * p.powertrain.final_drive)
        * p.tire_rear.radius * 3.6 for i, g in enumerate(p.powertrain.gear_ratios)})

    tire = Tire(p.tire_front)
    loads = (500.0, 1000.0, 1500.0, 2000.0, 3000.0)
    a = np.radians(np.linspace(-15, 15, 121))
    fy = {f"fy_fz{int(z)}_n": np.array([tire.forces(z, 0.0, -math.tan(x), 0.0)[1] for x in a])
          for z in loads}
    out["25_pneu_fy_vs_deriva"] = dict(alpha_deg=np.degrees(a), **fy)
    mz = {f"mz_fz{int(z)}_nm": np.array([tire.forces(z, 0.0, -math.tan(x), 0.0)[2] for x in a])
          for z in loads}
    out["26_pneu_mz_vs_deriva"] = dict(alpha_deg=np.degrees(a), **mz)
    k = np.linspace(-0.4, 0.4, 161)
    fx = {f"fx_fz{int(z)}_n": np.array([tire.forces(z, x, 0.0, 0.0)[0] for x in k]) for z in loads}
    out["27_pneu_fx_vs_slip"] = dict(kappa=k, **fx)
    # elipse de atrito: Fy máx para cada slip longitudinal (Fz = 1000 N)
    ang = np.radians(np.linspace(0, 15, 61))
    ell = {}
    for kap in (0.0, 0.05, 0.10, 0.20):
        ell[f"fy_kappa{kap:.2f}_n"] = np.array([tire.forces(1000.0, kap, -math.tan(x), 0.0)[1]
                                                for x in ang])
        ell[f"fx_kappa{kap:.2f}_n"] = np.array([tire.forces(1000.0, kap, -math.tan(x), 0.0)[0]
                                                for x in ang])
    out["28_pneu_slip_combinado"] = dict(alpha_deg=np.degrees(ang), **ell)
    cam = np.radians(np.linspace(-6, 6, 49))
    thr = {f"fy_empuxo_fz{int(z)}_n": np.array([tire.forces(z, 0.0, tire.p.camber_thrust_ratio * g, g)[1]
                                                for g in cam]) for z in (500.0, 1000.0, 2000.0)}
    peak = np.array([max(tire.forces(1000.0, 0.0, -math.tan(x), g)[1] for x in ang) for g in cam])
    out["29_pneu_cambagem"] = dict(camber_deg=np.degrees(cam), **thr, fy_pico_fz1000_n=peak)
    out.update(brake_balance_tables(car))
    out.update(kinematics_tables(car))
    return out


def _summary_rows(res: LapResult, c: Dict[str, np.ndarray], profile: SpeedProfile,
                  track: Track, env: Envelope) -> List[tuple]:
    L = track.length
    t = c["time_s"]
    gear = c["gear"]
    rows = [
        ("tempo_de_volta", res.lap_time, "s"), ("tempo_referencia_qss", res.qss_time, "s"),
        ("numero_de_voltas", float(max(len(res.laps), 1)), "-"),
        *[row for l in res.laps if len(res.laps) > 1 for row in (
            (f"volta_{l['lap']}_tempo", l["time"], "s"),
            (f"volta_{l['lap']}_v_inicial", l["v_start"] * 3.6, "km/h"),
            (f"volta_{l['lap']}_v_ao_cruzar_largada", l["v_end"] * 3.6, "km/h"))],
        ("passo_piloto_log", res.dt, "s"), ("passo_integracao_configurado", res.dt_int, "s"),
        ("passo_integracao_efetivo", res.substep, "s"), ("subpassos_por_passo", float(res.substeps), "-"),
        ("passos_registrados", float(res.n_steps), "-"),
        ("passos_integracao_total", float(res.n_steps * res.substeps), "-"),
        ("tempo_de_cpu", res.cpu_time, "s"),
        ("combustivel_inicial", res.fuel_start, "kg"), ("combustivel_consumido", res.fuel_used * 1000, "g"),
        ("combustivel_consumido_litros", res.fuel_used / res.fuel_density, "L"),
        ("combustivel_final", res.fuel_end, "kg"),
        ("consumo_por_100km", (res.fuel_used / res.fuel_density) / (L / 1000.0) * 100.0 if L > 0 else float("nan"), "L/100km"),
        ("vazao_combustivel_max", c["fuel_flow_gs"].max(), "g/s"),
        ("volta_completa", float(res.completed), "bool"), ("comprimento_pista", L, "m"),
        ("velocidade_media", L / res.lap_time * 3.6 if res.completed else float("nan"), "km/h"),
        ("velocidade_maxima", c["speed_kmh"].max(), "km/h"),
        ("velocidade_minima", c["speed_kmh"].min(), "km/h"),
        ("velocidade_maxima_teorica_envelope", env.v_top * 3.6, "km/h"),
        ("ax_max_aceleracao", c["ax_g"].max(), "g"), ("ax_max_frenagem", c["ax_g"].min(), "g"),
        ("ay_max_modulo", np.abs(c["ay_g"]).max(), "g"),
        ("roll_max_modulo", np.abs(c["roll_deg"]).max(), "deg"),
        ("pitch_max_nariz_baixo", c["pitch_deg"].max(), "deg"),
        ("pitch_max_nariz_alto", c["pitch_deg"].min(), "deg"),
        ("heave_min", c["heave_mm"].min(), "mm"), ("heave_max", c["heave_mm"].max(), "mm"),
        ("curso_max_compressao", max(c[f"travel_{w}_mm"].max() for w in W4), "mm"),
        ("curso_max_extensao", min(c[f"travel_{w}_mm"].min() for w in W4), "mm"),
        ("carga_vertical_max_roda", max(c[f"fz_{w}_n"].max() for w in W4), "N"),
        ("carga_vertical_min_roda", min(c[f"fz_{w}_n"].min() for w in W4), "N"),
        ("uso_de_atrito_medio", float(np.mean(c["grip_util_max"])), "-"),
        ("beta_max_modulo", np.abs(c["beta_deg"]).max(), "deg"),
        ("esterco_max_modulo", np.abs(c["steer_deg"]).max(), "deg"),
        ("torque_esterco_max_modulo", np.abs(c["steer_torque_nm"]).max(), "N.m"),
        ("erro_lateral_max_modulo", np.abs(c["lat_error_m"]).max(), "m"),
        ("tempo_em_plena_carga", 100 * float(np.mean(c["throttle_pct"] > 95)), "%"),
        ("tempo_freando", 100 * float(np.mean(c["brake_pct"] > 5)), "%"),
        ("trocas_de_marcha", float(np.count_nonzero(np.diff(gear))), "-"),
        ("rpm_max", c["rpm"].max(), "rpm"),
        ("downforce_max", c["downforce_n"].max(), "N"), ("arrasto_max", c["drag_n"].max(), "N"),
        ("pressao_freio_dianteira_max", c["brake_pressure_f_bar"].max(), "bar"),
        ("pressao_freio_traseira_max", c["brake_pressure_r_bar"].max(), "bar"),
        ("torque_freio_dianteiro_max", max(c["brake_torque_fl_nm"].max(), c["brake_torque_fr_nm"].max()), "N.m"),
        ("torque_freio_traseiro_max", max(c["brake_torque_rl_nm"].max(), c["brake_torque_rr_nm"].max()), "N.m"),
        ("slip_frenagem_min_dianteiro", min(c["kappa_fl"].min(), c["kappa_fr"].min()), "-"),
        ("slip_frenagem_min_traseiro", min(c["kappa_rl"].min(), c["kappa_rr"].min()), "-"),
        ("tempo_roda_travando_slip_menor_que_-0.5", 100 * float(np.mean(np.min([c[f"kappa_{w}"] for w in W4], axis=0) < -0.5)), "%"),
        ("angulo_volante_max_modulo", np.abs(c["steer_wheel_deg"]).max(), "deg"),
        ("curso_cremalheira_max_modulo", np.abs(c["rack_mm"]).max(), "mm"),
    ]
    return rows


# =============================================================================
# Escrita
# =============================================================================
def write_csv(path: Path, cols: Dict[str, np.ndarray]) -> None:
    names = list(cols)
    n = len(next(iter(cols.values())))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(names)
        for i in range(n):
            w.writerow([f"{float(cols[k][i]):.6g}" if np.isfinite(cols[k][i]) else ""
                        for k in names])


def write_rows(path: Path, header: Sequence[str], rows: Sequence[Sequence]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for v in r])


def _png(path: Path, spec: GraphSpec, cols: Dict[str, np.ndarray]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ng = len(spec.groups)
    fig, axs = plt.subplots(ng, 1, figsize=(10, 2.6 * ng + 0.8), sharex=(spec.kind == "line"),
                            squeeze=False)
    x = cols[spec.x]
    for ax, grp in zip(axs[:, 0], spec.groups):
        for name in grp:
            if spec.kind == "scatter":
                color = cols.get("speed_kmh") if spec.key == "04_trajetoria" else None
                ax.scatter(x, cols[name], s=3, c=color, cmap="viridis" if color is not None else None,
                           label=name)
            else:
                ax.plot(x, cols[name], lw=1.0, label=name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=4, loc="upper right")
    if spec.key == "04_trajetoria":
        axs[0, 0].set_aspect("equal", adjustable="datalim")
    axs[-1, 0].set_xlabel(spec.xlabel or spec.x)
    fig.suptitle(spec.title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _png_static(path: Path, key: str, cols: Dict[str, np.ndarray]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(cols)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for n in names[1:]:
        ax.plot(cols[names[0]], cols[n], lw=1.0, label=n)
    ax.set_xlabel(names[0])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=3)
    ax.set_title(key)
    if key.startswith("31_"):                       # diagrama de frenagem: recorta os eixos
        ax.set_xlim(0, 4500)
        ax.set_ylim(0, 3000)
        ax.set_ylabel("força de frenagem traseira [N]")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def export_all(res: LapResult, track: Track, profile: SpeedProfile, env: Envelope,
               car: SevenDofVehicle, outdir: str, png: bool = False) -> List[str]:
    """Escreve todos os CSVs (e PNGs) em outdir. Retorna a lista de arquivos criados."""
    params = car.p
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    c = build_columns(res, track, profile)

    for spec in GRAPHS:
        extra = {"04_trajetoria": ["speed_kmh", "lat_error_m"],
                 "03_diagrama_gg": ["speed_kmh"]}.get(spec.key, [])
        head = [spec.x, "time_s", "dt_s"] if spec.kind == "line" else [spec.x, "dt_s"]   # X na 1ª coluna
        names = list(dict.fromkeys(head + [n for g in spec.groups for n in g] + extra))
        write_csv(out / f"{spec.key}.csv", {n: c[n] for n in names})
        written.append(f"{spec.key}.csv")
        if png:
            _png(out / f"{spec.key}.png", spec, c)
            written.append(f"{spec.key}.png")

    for key, cols in _static_tables(track, env, profile, car).items():
        write_csv(out / f"{key}.csv", cols)
        written.append(f"{key}.csv")
        if png:
            _png_static(out / f"{key}.png", key, cols)
            written.append(f"{key}.png")

    with open(out / "30_resumo_estatico_veiculo.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["parametro", "valor", "unidade"])
        for n, v, u in static_summary(car):
            w.writerow([n, f"{v:.6g}", u])
    written.append("30_resumo_estatico_veiculo.csv")

    with open(out / "00_resumo_volta.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metrica", "valor", "unidade"])
        for n, v, u in _summary_rows(res, c, profile, track, env):
            w.writerow([n, f"{float(v):.6g}", u])
    written.append("00_resumo_volta.csv")


    # ---- geometria (hardpoints) e massas
    write_rows(out / "46_hardpoints_posicoes.csv", ["ponto", "lado", "x_m", "y_m", "z_m"], _hardpoint_rows(car))
    written.append("46_hardpoints_posicoes.csv")
    mrows = [(m.name, m.mass, m.pos[0], m.pos[1], m.pos[2], m.corner or "suspensa")
             for m in expand_masses(car.geo.hp)]
    write_rows(out / "47_massas_posicoes.csv", ["massa", "kg", "x_m", "y_m", "z_m", "grupo"], mrows)
    written.append("47_massas_posicoes.csv")
    split = build_mass_model(car.geo.hp).rows                    # divisão suspensa / não suspensa (modelo simplificado)
    if split:
        write_rows(out / "49_divisao_massa_suspensa_nao_suspensa.csv",
                   ["eixo", "componente", "total_dois_lados_kg", "suspensa_kg", "nao_suspensa_kg",
                    "x_m", "y_m", "z_m", "regra"],
                   [(r.axle, r.component, r.total, r.sprung, r.unsprung, r.pos[0], r.pos[1], r.pos[2], r.rule)
                    for r in split])
        written.append("49_divisao_massa_suspensa_nao_suspensa.csv")
    write_rows(out / "48_resumo_cinematica_hardpoints.csv", ["parametro", "valor", "unidade"],
               [(n, float(v), u) for n, v, u in kinematic_summary(car.geo)])
    written.append("48_resumo_cinematica_hardpoints.csv")

    # ---- forças de frenagem realmente usadas na simulação (sobre o diagrama de balanceamento)
    mask = (c["brake_pct"] > 5.0) & (c["speed_kmh"] > 18.0)
    if mask.any():
        sim = dict(front_brake_force_n=-c["long_force_front_n"][mask], rear_brake_force_n=-c["long_force_rear_n"][mask],
                   decel_g=-c["ax_g"][mask], speed_kmh=c["speed_kmh"][mask], brake_pct=c["brake_pct"][mask],
                   time_s=c["time_s"][mask], dt_s=c["dt_s"][mask])
        write_csv(out / "33_forcas_freio_simuladas.csv", sim)
        written.append("33_forcas_freio_simuladas.csv")

    write_csv(out / "99_log_completo.csv", c)                  # todas as colunas, passo a passo
    written.append("99_log_completo.csv")
    return written
