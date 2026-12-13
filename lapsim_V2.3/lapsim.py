"""
lapsim.py
=========
Camada de volta sobre o núcleo de dinâmica (sevendof_core) e a pista (track):

    Envelope      capacidades aproximadas (ponto-massa + aero + motor) usadas só p/ planejar a volta
    SpeedProfile  perfil de velocidade alvo (curvas -> passe de frenagem -> passe de aceleração)
    Driver        piloto em malha fechada: esterço (Stanley + feedforward) e pedais (força)
    run_lap       roda o veículo 7-DOF/ride completo ao longo da pista e devolve os resultados

O perfil de velocidade é apenas a "referência do piloto"; quem calcula a dinâmica real
(e portanto o tempo de volta) é o modelo completo em sevendof_core.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from sevendof_core import (ControlInput, G, RL, FL, Powertrain, RoadState, SevenDofVehicle,
                           Tire, VehicleOutputs, VehicleParams, static_summary)
from track import Track, _wrap


# =============================================================================
# Envelope de desempenho (ponto-massa) — referência para o piloto
# =============================================================================
class Envelope:
    """Capacidades ponto-massa que definem o ALVO do piloto. `grip_factor` (DriverParams) escala o atrito usado
    no perfil de velocidade; grip_lat / grip_brake / grip_accel o refinam por fase (curva, frenagem, aceleração)."""

    def __init__(self, vehicle: SevenDofVehicle, grip_factor: float = 1.0, grip_lat: float = 1.0,
                 grip_brake: float = 1.0, grip_accel: float = 1.0):
        p = vehicle.p
        self.p, self.grip, self.veh = p, grip_factor, vehicle
        self.grip_lat, self.grip_brake, self.grip_accel = grip_lat, grip_brake, grip_accel
        self.m = vehicle.mass
        self.L, self.a, self.b = vehicle.L, vehicle.a, vehicle.b
        self.h, self.fb = vehicle.h, vehicle.fb
        self.pt = Powertrain(p.powertrain)
        self.tf, self.tr = vehicle.tires[0], vehicle.tires[2]
        self.rf = p.powertrain.rear_drive_fraction
        self.r_drv = p.tire_rear.radius if self.rf >= 0.5 else p.tire_front.radius
        self.f_brake_max = vehicle.bs.max_force_total()
        self.v_top = self._top_speed()
        self.v_top_info = self._top_speed_info()

    # ---- aerodinâmica
    def drag(self, v: float) -> float:
        return 0.5 * self.p.aero.rho * self.p.aero.cd_a * v * v

    def downforce(self, v: float) -> float:
        return 0.5 * self.p.aero.rho * self.p.aero.cl_a * v * v

    # ---- aderência
    def mu(self, v: float):
        fz = (self.m * G + self.downforce(v)) / 4.0
        (mxf, myf), (mxr, myr) = self.tf.mu(fz), self.tr.mu(fz)
        return 0.5 * (mxf + mxr) * self.grip, 0.5 * (myf + myr) * self.grip * self.grip_lat

    def ay_max(self, v: float) -> float:
        return self.mu(v)[1] * (self.m * G + self.downforce(v)) / self.m

    def corner_speed(self, kappa: float) -> float:
        k = abs(kappa)
        if k < 1e-6:
            return self.v_top
        v = min(self.v_top, 30.0)
        for _ in range(12):
            mu = self.mu(v)[1]
            kk = mu * self.p.aero.rho * self.p.aero.cl_a / (2.0 * self.m)
            den = k - kk
            v_new = self.v_top if den <= 1e-9 else math.sqrt(mu * G / den)
            v = 0.5 * (v + min(v_new, self.v_top))
        return v

    # ---- motor
    def eng_force(self, v: float) -> float:
        pp = self.p.powertrain
        best = 0.0
        for g in pp.gear_ratios:
            ratio = g * pp.final_drive
            rpm = v / self.r_drv * ratio * 60.0 / (2.0 * math.pi)
            if rpm > pp.rev_limit - 200.0:
                continue
            f = self.pt.wot_torque(max(rpm, pp.launch_rpm)) * ratio * pp.efficiency / self.r_drv
            best = max(best, f)
        return best

    def _top_speed(self) -> float:
        v_top = 5.0
        for v in np.arange(5.0, 120.0, 0.25):
            if self.eng_force(v) > self.drag(v):
                v_top = float(v)
            elif v > v_top + 1.0:
                break
        return v_top

    def _top_speed_info(self) -> Dict[str, object]:
        """Explica o que limita a velocidade máxima: rotação máxima na marcha mais longa ou potência x arrasto."""
        pp, v = self.p.powertrain, self.v_top
        ratio = pp.gear_ratios[-1] * pp.final_drive
        rpm_top = v / self.r_drv * ratio * 60.0 / (2.0 * math.pi)
        rev_cut = pp.rev_limit - 200.0                      # eng_force() descarta marchas acima disto
        v_rev = rev_cut / (ratio * 60.0 / (2.0 * math.pi)) * self.r_drv
        by_rev = self.eng_force(v + 0.25) <= 0.0            # nenhuma marcha entrega força acima de v_top
        return dict(limited_by="rotação máxima na marcha mais longa" if by_rev else "potência x arrasto",
                    by_rev=by_rev, gear=len(pp.gear_ratios), rpm=rpm_top, v_rev_limit=v_rev,
                    rev_cut_rpm=rev_cut, force_n=self.eng_force(v), drag_n=self.drag(v),
                    total_ratio=ratio)

    def top_speed_text(self) -> str:
        i = self.v_top_info
        txt = f"Velocidade máxima teórica: {self.v_top * 3.6:.1f} km/h ({self.v_top:.2f} m/s) — limitada por: {i['limited_by']}"
        if i["by_rev"]:
            txt += (f"\n  {i['gear']}ª marcha (relação total {i['total_ratio']:.2f}) a {i['rpm']:.0f} rpm; o corte de força "
                    f"começa em rev_limit-200 = {i['rev_cut_rpm']:.0f} rpm -> v = {i['v_rev_limit']:.2f} m/s."
                    f"\n  Sobra força motriz ({i['force_n']:.0f} N contra {i['drag_n']:.0f} N de arrasto): para ir mais rápido "
                    f"alongue a última marcha/final_drive ou aumente rev_limit.")
        return txt

    # ---- limites longitudinais (elipse de atrito com a aceleração lateral ay)
    def _ellipse(self, v: float, ay: float) -> float:
        r = min(abs(ay) / max(self.ay_max(v), 1e-6), 0.999)
        return math.sqrt(1.0 - r * r)

    def ax_accel(self, v: float, ay: float, grade: float) -> float:
        D, fe = self.drag(v), self.eng_force(v)
        df = self.downforce(v)
        fb = self.fb
        wf, wr = self.m * G * self.b / self.L + df * fb, self.m * G * self.a / self.L + df * (1 - fb)
        dn = self.m * max((fe - D) / self.m, 0.0) * self.h / self.L
        n_drv = self.rf * (wr + dn) + (1 - self.rf) * (wf - dn)
        tire = self.tr if self.rf >= 0.5 else self.tf
        n_tires = 2 if self.rf in (0.0, 1.0) else 4
        mux = tire.mu(max(n_drv, 1.0) / n_tires)[0] * self.grip * self.grip_accel
        f_t = mux * n_drv * self._ellipse(v, ay)
        return (min(fe, f_t) - D) / self.m - G * math.sin(grade)

    def ax_brake(self, v: float, ay: float, grade: float) -> float:
        """Desaceleração disponível (positiva)."""
        f_grip = self.mu(v)[0] * self.grip_brake * (self.m * G + self.downforce(v)) * self._ellipse(v, ay) * 0.97
        return (min(f_grip, self.f_brake_max) + self.drag(v)) / self.m + G * math.sin(grade)

    def table(self, vmax: Optional[float] = None, n: int = 60):
        """Tabela de capacidades vs velocidade (para gráficos)."""
        vmax = vmax or self.v_top
        rows = []
        for v in np.linspace(1.0, vmax, n):
            rows.append(dict(speed_ms=v, speed_kmh=v * 3.6, ay_max_g=self.ay_max(v) / G,
                             ax_accel_max_g=self.ax_accel(v, 0.0, 0.0) / G,
                             ax_brake_max_g=self.ax_brake(v, 0.0, 0.0) / G,
                             engine_force_n=self.eng_force(v), drag_n=self.drag(v),
                             downforce_n=self.downforce(v)))
        return rows


# =============================================================================
# Perfil de velocidade (passes de frenagem e aceleração)
# =============================================================================
@dataclass
class SpeedProfile:
    s: np.ndarray
    v: np.ndarray
    closed: bool
    length: float
    t_total: float

    def v_at(self, s: float) -> float:
        if self.closed:
            return float(np.interp(s % self.length, self.s, self.v, period=self.length))
        return float(np.interp(s, self.s, self.v))

    def a_at(self, s: float) -> float:
        """dv/dt ao longo da referência [m/s²] = v dv/ds."""
        h = float(self.s[1] - self.s[0]) * 2.0
        return self.v_at(s) * (self.v_at(s + h) - self.v_at(s - h)) / (2 * h)


def build_speed_profile(track: Track, env: Envelope, standing_start: bool = False,
                        v_start: Optional[float] = None, scale: Optional[np.ndarray] = None) -> SpeedProfile:
    """scale (opcional, uma entrada por estação da pista): fator local sobre a velocidade limitada por curva
    (só onde |curvatura| > 1e-3). É o que tune_lap.py aprende; 1 = alvo do envelope sem alteração."""
    ds, closed = track.ds, track.closed and not standing_start
    reps = 3 if closed else 1
    k = np.tile(track.kappa, reps)
    grade = np.tile(track.grade, reps)
    vc = np.array([env.corner_speed(ki) for ki in track.kappa])
    if scale is not None:
        sc = np.clip(np.asarray(scale, float), 0.2, 1.3)
        if len(sc) != len(vc):
            raise ValueError(f"speed_scale tem {len(sc)} pontos; a pista tem {len(vc)}")
        vc = np.where(np.abs(track.kappa) > 1e-3, np.minimum(vc, env.v_top) * sc, vc)
    v = np.tile(vc, reps)
    n = len(v)
    for _ in range(2 if closed else 1):
        for i in range(n - 2, -1, -1):                       # passe de frenagem
            ay = v[i + 1] ** 2 * abs(k[i + 1])
            a = env.ax_brake(v[i + 1], ay, grade[i])
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * max(a, 0.0) * ds))
        if standing_start or v_start is not None:
            v[0] = min(v[0], 0.0 if v_start is None and standing_start else (v_start or 0.0))
        for i in range(n - 1):                               # passe de aceleração
            ay = v[i] ** 2 * abs(k[i])
            a = env.ax_accel(v[i], ay, grade[i])
            v[i + 1] = min(v[i + 1], math.sqrt(max(v[i] ** 2 + 2.0 * a * ds, 0.0)))
    if closed:
        v = v[len(track.s):2 * len(track.s)]
    vm = np.maximum(0.5 * (v[:-1] + v[1:]), 0.5)
    t_total = float(np.sum(ds / vm))
    return SpeedProfile(s=track.s.copy(), v=v.copy(), closed=track.closed and not standing_start,
                        length=track.length, t_total=t_total)


# =============================================================================
# Piloto
# =============================================================================
@dataclass
class DriverParams:
    grip_factor: float = 0.92           # ALVO: fração do limite de aderência (ponto-massa) usada no perfil de velocidade
    grip_lat: float = 1.0               # multiplicador do alvo só em curva (velocidade de curva)
    grip_brake: float = 1.0             # multiplicador do alvo só na frenagem
    grip_accel: float = 1.0             # multiplicador do alvo só na aceleração
    stanley_k: float = 1.5              # ganho do erro lateral [1/s]
    heading_gain: float = 1.0           # ganho do erro de direção (psi_e) em baixa velocidade
    heading_gain_speed: float = 15.0    # [m/s] acima disso o ganho cai como 1/v (evita oscilar em alta velocidade)
    steer_limit: float = 0.40           # [rad] nas rodas
    steer_rate: float = 4.0             # [rad/s]
    steer_tau: float = 0.04             # filtro do esterço [s]
    steer_preview_time: float = 0.12    # [s]
    extra_understeer_deg_per_g: float = 2.0   # feedforward de subesterço sobre a estimativa estática
    k_speed: float = 3.0                # [(m/s²)/(m/s)]
    speed_preview_time: float = 0.15    # [s]
    slip_limit_drive: float = 0.35      # limitador de patinagem (tração)
    slip_limit_brake: float = 0.25      # limitador de travamento
    max_lateral_error: float = 12.0     # aborta a volta se sair mais que isso da linha [m]


class Driver:
    def __init__(self, vehicle: SevenDofVehicle, track: Track, profile: SpeedProfile,
                 env: Envelope, dp: Optional[DriverParams] = None, dt: float = 0.01):
        self.car, self.track, self.profile, self.env = vehicle, track, profile, env
        self.dp, self.dt = dp or DriverParams(), dt
        stat = {n: v for n, v, _ in static_summary(vehicle)}
        self.k_us = math.radians(max(stat["gradiente_subesterco_estimado"], 0.0)
                                 + self.dp.extra_understeer_deg_per_g)       # rad por g
        self.steer = 0.0
        self.s = 0.0
        self.progress = 0.0
        self._s0: Optional[float] = None
        self.info: Dict[str, float] = {}

    def _front_axle(self, out: VehicleOutputs):
        return (out.x + self.car.a * math.cos(out.psi), out.y + self.car.a * math.sin(out.psi))

    def __call__(self, out: VehicleOutputs) -> ControlInput:
        dp, tk, car, env = self.dp, self.track, self.car, self.env
        xf, yf = self._front_axle(out)
        s_new, e = tk.project(xf, yf, None if self._s0 is None else self.s)
        if self._s0 is None:
            if tk.closed:
                s_new %= tk.length            # volta lançada: o carro acabou de cruzar a largada (s ~ L + x -> x)
            self._s0, self.s = s_new, s_new
        ds = s_new - self.s
        if tk.closed:
            ds = (ds + tk.length / 2) % tk.length - tk.length / 2
        self.progress += ds
        self.s = s_new
        v = max(out.u, 0.1)

        # ---------------- esterço: feedforward de curvatura + Stanley
        sp = self.s + v * dp.steer_preview_time
        pth = tk.at(sp)
        k_ff = pth["kappa"]
        delta_ff = math.atan(car.L * k_ff) + self.k_us * (v * v * k_ff / G)
        course = out.psi + out.beta
        psi_e = float(_wrap(tk.at(self.s)["psi"] - course))
        k_psi = dp.heading_gain * min(1.0, dp.heading_gain_speed / max(v, 1.0))
        delta = delta_ff + k_psi * psi_e - math.atan(dp.stanley_k * e / (v + 1.0))
        delta = max(-dp.steer_limit, min(dp.steer_limit, delta))
        a_f = 1.0 - math.exp(-self.dt / dp.steer_tau)            # filtro 1ª ordem (independe de dt)
        change = a_f * (delta - self.steer)
        max_step = dp.steer_rate * self.dt                       # limite de taxa APÓS o filtro
        self.steer += max(-max_step, min(max_step, change))

        # ---------------- pedais: força longitudinal demandada
        s_prev = self.s + v * dp.speed_preview_time
        v_ref = self.profile.v_at(s_prev)
        a_ff = self.profile.a_at(self.s)
        grade = tk.at(self.s)["grade"]
        m = car.mass
        f_dem = (m * (a_ff + dp.k_speed * (v_ref - out.u)) + env.drag(out.u)
                 + m * G * math.sin(grade))
        throttle = brake = 0.0
        if f_dem >= 0.0:
            throttle = min(f_dem / max(env.eng_force(out.u), 1.0), 1.0)
        else:
            brake = min(-f_dem / env.f_brake_max, 1.0)
        # limitadores de patinagem / travamento
        k_drv = max(out.kappa[RL], out.kappa[RL + 1]) if env.rf >= 0.5 else max(out.kappa[FL], out.kappa[FL + 1])
        if throttle > 0.0 and k_drv > dp.slip_limit_drive:
            throttle *= max(1.0 - (k_drv - dp.slip_limit_drive) / dp.slip_limit_drive, 0.2)
        k_min = min(out.kappa)
        if brake > 0.0 and k_min < -dp.slip_limit_brake:
            brake *= max(1.0 - (-k_min - dp.slip_limit_brake) / dp.slip_limit_brake, 0.2)

        self.info = dict(progress=self.progress, lat_error=e, speed_ref=v_ref, kappa_path=k_ff,
                         heading_error=psi_e, grade=grade)
        return ControlInput(steer=self.steer, throttle=throttle, brake=brake, gear=None)


# =============================================================================
# Execução da volta
# =============================================================================
@dataclass
class LapResult:
    lap_time: float
    completed: bool
    qss_time: float
    reason: str
    data: Dict[str, np.ndarray] = field(default_factory=dict)
    dt: float = 0.0                 # passo do piloto/log/saída [s]
    dt_int: float = 0.0             # passo interno de integração configurado [s]
    substeps: int = 1               # subpassos de integração por passo do piloto
    substep: float = 0.0            # passo de integração efetivo = dt / substeps [s]
    n_steps: int = 0                # passos do piloto/log executados
    cpu_time: float = 0.0           # tempo de CPU da simulação [s]
    fuel_start: float = 0.0         # combustível no início da volta [kg]
    fuel_used: float = 0.0          # combustível consumido na volta [kg]
    fuel_density: float = 0.745     # [kg/L]
    laps: list = field(default_factory=list)       # uma entrada por volta: lap, t_start, t_end, time, v_start, v_end [m/s]...
    profiles: list = field(default_factory=list)   # SpeedProfile de cada volta

    @property
    def lap_times(self):
        return [l["time"] for l in self.laps]

    def laps_text(self) -> str:
        if len(self.laps) < 2:
            return ""
        parts = [f"volta {l['lap']}: {l['time']:.3f} s (V inicial {l['v_start'] * 3.6:.1f} km/h -> V ao cruzar a largada "
                 f"{l['v_end'] * 3.6:.1f} km/h)" for l in self.laps]
        return "Voltas emendadas: " + " | ".join(parts)

    @property
    def fuel_end(self) -> float:
        return self.fuel_start - self.fuel_used

    def fuel_text(self) -> str:
        if self.fuel_start <= 0.0 and self.fuel_used <= 0.0:
            return "Combustível: sem tanque definido ([fuel_tank] nos hardpoints)"
        return (f"Combustível: {self.fuel_used * 1000:.0f} g consumidos ({self.fuel_used / self.fuel_density:.3f} L) | "
                f"início {self.fuel_start:.3f} kg -> fim {self.fuel_end:.3f} kg")

    def step_info(self) -> str:
        """Texto curto com os passos de tempo (para o console)."""
        return (f"passo piloto/log {self.dt * 1e3:g} ms | integração interna {self.dt_int * 1e3:g} ms "
                f"(efetivo {self.substep * 1e3:g} ms, {self.substeps} subpassos/passo) | "
                f"{self.n_steps} passos registrados")


def run_lap(vehicle: SevenDofVehicle, track: Track, driver_params: Optional[DriverParams] = None,
            dt: float = 0.01, standing_start: bool = False, max_time: float = 400.0,
            verbose: bool = False, dt_int: Optional[float] = None, speed_scale: Optional[np.ndarray] = None,
            laps: int = 1):
    """Roda `laps` voltas EMENDADAS (uma única simulação contínua; o estado do veículo passa de uma volta à outra).

    Volta 1: de repouso (standing_start) ou com a velocidade inicial do perfil periódico.
    Voltas seguintes: LANÇADAS — o perfil de velocidade da volta n começa com V inicial = V com que o carro
    cruzou a largada no fim da volta n-1 (interpolada no instante do cruzamento).
    dt = passo do piloto/log; dt_int = passo interno (opcional; sobrescreve numerics.dt_max).
    max_time = limite de tempo POR volta. Retorna (LapResult, Envelope, SpeedProfile da última volta);
    res.laps / res.profiles trazem os dados de cada volta (res.lap_time = tempo da última)."""
    if dt_int:
        vehicle.dt_max = float(dt_int)
        vehicle._check_step()
    dp = driver_params or DriverParams()
    laps = max(1, int(laps))
    t_cpu0 = time.time()
    env = Envelope(vehicle, grip_factor=dp.grip_factor, grip_lat=dp.grip_lat, grip_brake=dp.grip_brake,
                   grip_accel=dp.grip_accel)
    profile = build_speed_profile(track, env, standing_start=standing_start, scale=speed_scale)
    profiles = [profile]
    d0 = track.at(0.0)
    v0 = 0.0 if standing_start else float(profile.v[0])
    vehicle.reset(x=d0["x"], y=d0["y"], psi=d0["psi"], speed=v0, yaw_rate=v0 * d0["kappa"])
    driver = Driver(vehicle, track, profile, env, dp, dt)
    k_us = driver.k_us
    vehicle.enable_log(True)
    info_log = []
    out = vehicle.get_outputs()
    lap_idx, lap_t0, lap_v0, lap_fuel0 = 1, 0.0, v0, vehicle.fuel
    prev_prog, prev_t, prev_fuel, prev_u = 0.0, 0.0, vehicle.fuel, out.u
    lap_rec: list = []
    lap_time, reason, done = float("nan"), "tempo máximo atingido", False
    fuel_at_end = None
    next_print = 0.0
    if verbose:
        n_sub = max(1, math.ceil(dt / vehicle.dt_max - 1e-9))
        print(f"  [passo piloto/log {dt * 1e3:g} ms | integração interna {vehicle.dt_max * 1e3:g} ms "
              f"({n_sub} subpassos/passo)]")
    while vehicle.t < max_time * laps:
        ctrl = driver(out)
        info = dict(driver.info)
        info["lap"] = lap_idx
        road = RoadState(grade=info["grade"], bank=0.0)
        out = vehicle.step(ctrl, dt, road)
        info_log.append(info)
        if abs(info["lat_error"]) > dp.max_lateral_error:
            reason = (f"saiu da pista (erro lateral {info['lat_error']:.1f} m em s={driver.s:.0f} m"
                      + (f", volta {lap_idx}" if laps > 1 else "") + ")")
            break
        if info["progress"] >= track.length:
            frac = (track.length - prev_prog) / max(info["progress"] - prev_prog, 1e-9)
            t_cross = prev_t + frac * (out.t - prev_t)
            fuel_cross = prev_fuel + frac * (vehicle.fuel - prev_fuel)
            v_cross = prev_u + frac * (out.u - prev_u)               # V ao cruzar a largada
            lap_rec.append(dict(lap=lap_idx, t_start=lap_t0, t_end=t_cross, time=t_cross - lap_t0, v_start=lap_v0,
                                v_end=v_cross, fuel_used=max(lap_fuel0 - fuel_cross, 0.0)))
            if lap_idx >= laps:
                lap_time, fuel_at_end = t_cross - lap_t0, fuel_cross
                reason = "volta completa" if laps == 1 else f"{laps} voltas completas"
                done = True
                break
            # ---- emenda: volta lançada com V inicial = V ao cruzar a largada (mesmo estado do veículo, sem reset)
            overshoot = info["progress"] - track.length
            lap_idx += 1
            profile = build_speed_profile(track, env, standing_start=True, v_start=v_cross, scale=speed_scale)
            profiles.append(profile)
            driver = Driver(vehicle, track, profile, env, dp, dt)
            driver.k_us = k_us                                       # mesmo ajuste de subesterço da volta 1
            driver.progress = overshoot
            lap_t0, lap_v0, lap_fuel0 = t_cross, v_cross, fuel_cross
            prev_prog, prev_t, prev_fuel, prev_u = overshoot, out.t, vehicle.fuel, out.u
            continue
        prev_prog, prev_t, prev_fuel, prev_u = info["progress"], out.t, vehicle.fuel, out.u
        if verbose and out.t >= next_print:
            print(f"  t={out.t:6.1f} s  volta {lap_idx}  s={info['progress']:7.1f} m  v={out.speed * 3.6:5.1f} km/h")
            next_print += 1.0
    data = vehicle.results()
    for key in info_log[0]:
        data[key] = np.array([row[key] for row in info_log])
    data["distance_m"] = data["progress"]                            # distância DENTRO da volta
    data["distance_total"] = data["progress"] + (data["lap"] - 1) * track.length
    substeps = max(1, math.ceil(dt / vehicle.dt_max - 1e-9))
    fuel_end = vehicle.fuel if fuel_at_end is None else fuel_at_end
    fuel_start, fuel_density = vehicle.fuel0, vehicle.p.fuel.density
    vehicle.refresh_mass()          # relatórios estáticos pós-volta usam o tanque cheio (estado dinâmico intacto)
    return (LapResult(lap_time, done, profile.t_total, reason, data, dt=dt, dt_int=vehicle.dt_max,
                      substeps=substeps, substep=dt / substeps, n_steps=len(info_log),
                      cpu_time=time.time() - t_cpu0, fuel_start=fuel_start,
                      fuel_used=max(fuel_start - fuel_end, 0.0), fuel_density=fuel_density,
                      laps=lap_rec, profiles=profiles), env, profile)


# =============================================================================
# Alvo do piloto em arquivo: [driver] de um .toml + escala local de velocidade (tune_lap.py)
# =============================================================================
def load_driver(path: Optional[str]) -> Tuple[DriverParams, Optional[str]]:
    """Lê a tabela [driver] de um .toml (vehicle_config.toml ou o tuned_driver.toml gerado por tune_lap.py).
    Devolve (DriverParams, caminho do CSV de escala local ou None). Chaves desconhecidas dão erro."""
    dp = DriverParams()
    if path is None or not Path(path).exists():
        return dp, None
    try:
        import tomllib
    except ModuleNotFoundError:                          # Python < 3.11
        import tomli as tomllib                          # pip install tomli
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    d = dict(data.get("driver", {}))
    scale_file = d.pop("speed_scale_file", None)
    valid = set(DriverParams.__dataclass_fields__)
    if set(d) - valid:
        raise ValueError(f"{path}: chaves desconhecidas em [driver]: {sorted(set(d) - valid)} (válidas: {sorted(valid)})")
    for k, v in d.items():
        setattr(dp, k, float(v))
    return dp, (str(Path(path).parent / scale_file) if scale_file else None)


def load_speed_scale(path: str, track: Track) -> np.ndarray:
    """CSV (s_m, scale) -> escala nas estações da pista (interpolada; periódica se a pista é fechada)."""
    a = np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8-sig")
    if track.closed:
        return np.interp(track.s, a["s_m"], a["scale"], period=track.length)
    return np.interp(track.s, a["s_m"], a["scale"])


def save_speed_scale(path, track: Track, scale: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("s_m,scale\n")
        for si, sc in zip(track.s, scale):
            fh.write(f"{si:.2f},{sc:.4f}\n")
