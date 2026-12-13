"""
sevendof_core.py  (v3)
======================
Núcleo de dinâmica veicular para simulador de lap time.

Graus de liberdade mecânicos (14)
    Base 7-DOF   u, v, r  +  w_fl, w_fr, w_rl, w_rr (rotação das rodas)
    Ride (+7)    z, theta, phi (heave, pitch, roll)  +  zu_fl..zu_rr (movimento vertical das rodas)
Estados auxiliares: X, Y, psi, 8 estados de relaxation do pneu e 2 pressões de freio (linha F/T).

GEOMETRIA POR HARDPOINTS (hardpoints.py; o arquivo .toml é informado na linha de comando, nunca fixo no código)
    massas posicionadas  -> massa, CG, inércias Ix/Iy/Iz, carga estática por roda
    suspensão duplo A    -> cambagem, toe (bump steer), curso, razão de movimento da mola,
                            jacking (centro de rolagem) e anti-dive/anti-squat por trabalho virtual
    direção              -> esterço de cada roda a partir da cremalheira (Ackermann real)
    carroceria           -> balanço aerodinâmico pelo centro de pressão, altura do arrasto

MASSAS: modelo simplificado (hardpoints.py) — suspensão por eixo (divisão suspensa/não suspensa calculada),
    massa suspensa do corpo, 4 massas de correção de CG/inércia e combustível. O combustível é consumido
    durante a volta (BSFC x potência do motor, com corte em desaceleração) e a massa, o CG e as inércias do
    veículo são recalculados conforme o tanque esvazia.

FREIOS: pedal -> cilindros mestres (balance bar) -> pressões de linha F/T (com atraso hidráulico)
    -> torque por roda (pinça, pastilha, disco) -> dinâmica de rotação de CADA roda + slip do pneu.

Convenção (ISO 8855): x à frente, y à esquerda, z para cima. guinada/esterço + = esquerda,
pitch + = nariz para baixo, roll + = lado direito para baixo, curso + = compressão.

Passo de tempo: step(ctrl, dt) subdivide em passos internos <= dt_max (configurável em
[numerics] dt_max, no construtor, ou em tempo de execução: vehicle.dt_max = ...).

Uso mínimo
    from sevendof_core import SevenDofVehicle, ControlInput, load_vehicle_params
    car = SevenDofVehicle(load_vehicle_params(CONFIG_TOML, HARDPOINTS_TOML), dt_max=0.001)   # caminhos vêm da linha de comando
    car.reset(speed=15.0)
    out = car.step(ControlInput(steer=0.02, throttle=0.5), dt=0.01)
"""
from __future__ import annotations

import bisect
import copy
import json
import math
import warnings
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from hardpoints import Hardpoints, Geometry, MassProps, build_geometry, load_hardpoints

G = 9.80665
FL, FR, RL, RR = 0, 1, 2, 3
WHEELS = ("fl", "fr", "rl", "rr")
SIDE = (1.0, -1.0, 1.0, -1.0)          # +1 = roda esquerda, -1 = direita
N_STATES = 34


# =============================================================================
# Parâmetros (todos configuráveis via arquivo; valores = carro leve tipo fórmula)
# =============================================================================
@dataclass
class TireParams:
    radius: float = 0.2286              # raio efetivo de rolamento [m]
    inertia: float = 0.35               # roda + pneu + cubo [kg m²]
    mu_x: float = 1.5                   # pico de atrito longitudinal em fz_nom
    mu_y: float = 1.5                   # pico de atrito lateral em fz_nom
    load_sens_x: float = -0.12          # variação relativa de mu por (Fz/Fz_nom - 1)
    load_sens_y: float = -0.15
    fz_nom: float = 1000.0              # carga nominal [N]
    peak_slip_ratio: float = 0.12       # slip longitudinal no pico [-]
    peak_slip_angle_deg: float = 8.0    # ângulo de deriva no pico [deg]
    shape_c: float = 1.4                # forma MF (queda pós-pico)
    shape_e: float = -1.0               # curvatura MF
    rolling_coeff: float = 0.015        # resistência ao rolamento
    vertical_stiffness: float = 85000.0 # rigidez vertical [N/m]
    vertical_damping: float = 300.0     # amortecimento vertical [N s/m]
    relaxation_length_x: float = 0.10   # [m] (<= 0 desliga)
    relaxation_length_y: float = 0.40   # [m] (<= 0 desliga)
    camber_thrust_ratio: float = 0.10   # slip lateral equivalente por rad de cambagem
    camber_opt_deg: float = 3.0         # cambagem "útil" ótima [deg]
    camber_sens: float = 15.0           # curvatura do pico de mu_y vs cambagem [1/rad²]
    pneumatic_trail: float = 0.035      # trail pneumático com slip -> 0 [m]


@dataclass
class SuspensionParams:
    """Ajustes (setup) do eixo. A geometria vem dos hardpoints."""
    spring_rate: float = 28000.0        # rigidez da mola [N/m] (no eixo da mola; roda = k * MR²)
    damper_bump: float = 1200.0         # amortecimento em compressão [N s/m] (no amortecedor)
    damper_rebound: float = 2400.0      # amortecimento em extensão [N s/m]
    arb_rate: float = 4000.0            # barra anti-rolagem (rigidez de rolagem do eixo) [N m/rad]
    static_camber_deg: float = -2.5     # cambagem estática (SAE: negativo = topo p/ dentro) [deg]
    static_toe_deg: float = 0.0         # convergência estática (+ = toe-in, por roda) [deg]


def _susp_rear() -> SuspensionParams:
    return SuspensionParams(spring_rate=39000.0, damper_bump=1650.0, damper_rebound=3450.0,
                            arb_rate=3000.0, static_camber_deg=-1.5, static_toe_deg=0.0)


@dataclass
class AeroParams:
    rho: float = 1.2                    # densidade do ar [kg/m³]
    cd_a: float = 1.0                   # Cd * A [m²]
    cl_a: float = 2.0                   # -Cl * A (downforce positivo) [m²]
    # balanço dianteiro/traseiro e altura do arrasto: vêm do centro de pressão (hardpoints)


@dataclass
class BrakeParams:
    """Sistema de freio hidráulico com balance bar (frenagem por roda)."""
    pedal_force_max: float = 500.0      # força no pedal com brake = 1 [N]
    pedal_ratio: float = 4.2            # relação do pedal (força nos cilindros mestres / força no pedal)
    bias_front: float = 0.72            # fração da força que a balance bar envia ao cilindro dianteiro
    master_cyl_dia_front: float = 0.01905   # diâmetro do cilindro mestre dianteiro [m]
    master_cyl_dia_rear: float = 0.0159
    caliper_piston_dia_front: float = 0.0254  # diâmetro de cada pistão [m]
    caliper_piston_dia_rear: float = 0.022
    caliper_pistons_front: float = 2.0  # pistões em UM lado da pinça (frente)
    caliper_pistons_rear: float = 2.0
    pad_friction: float = 0.45          # coeficiente de atrito pastilha/disco
    rotor_radius_front: float = 0.085   # raio efetivo do disco [m]
    rotor_radius_rear: float = 0.085
    pushout_pressure: float = 3.0e5     # pressão de recuo das pastilhas [Pa]
    line_time_constant: float = 0.03    # atraso hidráulico da linha [s]


@dataclass
class PowertrainParams:
    rpm_table: Tuple[float, ...] = (1500, 3000, 5000, 7000, 8500, 10000, 11500, 13000, 14000)
    torque_table: Tuple[float, ...] = (35, 42, 49, 55, 58, 56, 51, 43, 35)   # WOT [N m]
    idle_rpm: float = 1800.0
    launch_rpm: float = 6000.0          # rpm efetivo mínimo (embreagem patinando)
    rev_limit: float = 13500.0
    engine_brake_torque: float = 12.0   # arrasto do motor em rev_limit [N m]
    engine_inertia: float = 0.05        # motor + volante + embreagem [kg m²]
    gear_ratios: Tuple[float, ...] = (5.8, 4.2, 3.4, 2.8, 2.45, 2.2)   # primária * câmbio
    final_drive: float = 3.5
    efficiency: float = 0.92
    rear_drive_fraction: float = 1.0    # 1 = traseira, 0 = dianteira, 0..1 = AWD
    upshift_rpm: float = 12500.0
    downshift_rpm: float = 7500.0
    shift_time: float = 0.05            # corte de torque na troca [s]
    diff_preload: float = 20.0          # [N m]  (aberto: preload = ramps = 0)
    diff_power_ramp: float = 0.3
    diff_coast_ramp: float = 0.3
    diff_stiffness: float = 100.0       # [N m s/rad]


@dataclass
class FuelParams:
    """Consumo de combustível. A massa inicial e a posição do tanque vêm do arquivo de hardpoints ([fuel_tank])."""
    bsfc: float = 300.0                 # consumo específico à plena carga [g/kWh] (potência no volante)
    part_load_penalty: float = 0.35     # aumento relativo do bsfc a carga parcial: bsfc * (1 + k * (1 - carga))
    idle_flow: float = 0.30             # vazão básica com injeção ativa (marcha lenta, embreagem, trocas) [g/s]
    dfco_rpm: float = 3500.0            # acima desta rotação, com acelerador ~0, a injeção é cortada (0 g/s)
    dfco_throttle: float = 0.02         # abertura abaixo da qual vale o corte de injeção
    density: float = 0.745              # densidade do combustível [kg/L] (só p/ relatórios em litros)


@dataclass
class NumericsParams:
    dt_max: float = 1e-3                # passo máximo interno do RK4 [s]
    v_min: float = 3.0                  # regularização do slip em baixa velocidade [m/s]
    w_eps: float = 2.0                  # suavização do sinal da rotação (freio/rolamento) [rad/s]
    relax_min_speed: float = 4.0        # velocidade mínima usada na relaxation [m/s]


@dataclass
class VehicleParams:
    """Parâmetros de projeto/ajuste. Geometria e massas vêm do arquivo de hardpoints."""
    extra_yaw_inertia: float = 0.0      # inércia de guinada adicional (não modelada pelas massas) [kg m²]
    tire_front: TireParams = field(default_factory=TireParams)
    tire_rear: TireParams = field(default_factory=TireParams)
    susp_front: SuspensionParams = field(default_factory=SuspensionParams)
    susp_rear: SuspensionParams = field(default_factory=_susp_rear)
    aero: AeroParams = field(default_factory=AeroParams)
    brakes: BrakeParams = field(default_factory=BrakeParams)
    powertrain: PowertrainParams = field(default_factory=PowertrainParams)
    fuel: FuelParams = field(default_factory=FuelParams)
    numerics: NumericsParams = field(default_factory=NumericsParams)
    hardpoints: Optional[Hardpoints] = None     # preenchido por load_vehicle_params


# --------------------------------------------------------------------------- arquivo de config
def _apply(base, data: Dict, path: str = ""):
    """Aplica um dict (do TOML/JSON) sobre um dataclass, validando chaves e tipos."""
    unknown = set(data) - {f.name for f in fields(base)}
    if unknown or "hardpoints" in data:
        bad = sorted(unknown | ({"hardpoints"} & set(data)))
        raise ValueError(f"Chaves desconhecidas/inválidas em [{path or 'raiz'}]: {bad}"
                         + (" (use hardpoints_file)" if "hardpoints" in data else ""))
    changes = {}
    for k, val in data.items():
        cur = getattr(base, k)
        sub = f"{path}.{k}" if path else k
        if is_dataclass(cur):
            if not isinstance(val, dict):
                raise ValueError(f"[{sub}] deve ser uma tabela")
            changes[k] = _apply(cur, val, sub)
        elif isinstance(cur, tuple):
            changes[k] = tuple(float(a) for a in val)
        elif isinstance(cur, bool):
            changes[k] = bool(val)
        elif isinstance(cur, str):
            changes[k] = str(val)
        elif isinstance(cur, int):
            changes[k] = int(val)
        else:
            changes[k] = float(val)
    return replace(base, **changes)


def load_vehicle_params(path: str, hardpoints_path: str) -> VehicleParams:
    """Lê a configuração do veículo (.toml/.json) e o arquivo de hardpoints. AMBOS os caminhos vêm da linha de
    comando (--vehicle / --hardpoints): o código não tem nenhum arquivo padrão. Chaves desconhecidas dão erro."""
    if not path or not hardpoints_path:
        raise ValueError("informe --vehicle (configuração do veículo) e --hardpoints (hardpoints) na linha de comando")
    params = VehicleParams()
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        try:
            import tomllib
        except ModuleNotFoundError:              # Python < 3.11
            import tomli as tomllib              # pip install tomli
        with open(p, "rb") as fh:
            data = tomllib.load(fh)
    data = {k: v for k, v in data.items() if k != "driver"}          # [driver] é lido por lapsim.load_driver
    if "hardpoints_file" in data:
        import warnings
        warnings.warn(f"{path}: 'hardpoints_file' é ignorado — o arquivo de hardpoints vem de --hardpoints", stacklevel=2)
        data.pop("hardpoints_file")
    params = _apply(params, data)
    params.hardpoints = load_hardpoints(hardpoints_path)
    params.hardpoints_path = str(Path(hardpoints_path).resolve())   # p/ o manifesto da volta
    params.config_path = str(p.resolve())
    return params


# =============================================================================
# Entradas / saídas
# =============================================================================
@dataclass
class ControlInput:
    steer: float = 0.0                  # ângulo médio das rodas dianteiras [rad], + = esquerda
    throttle: float = 0.0               # 0..1
    brake: float = 0.0                  # 0..1
    gear: Optional[int] = None          # None = automático; 0 = neutro; 1..N = marcha fixa


@dataclass
class RoadState:
    grade: float = 0.0                  # inclinação longitudinal [rad], + = subida
    bank: float = 0.0                   # banking [rad], + = lado esquerdo mais alto


@dataclass
class VehicleOutputs:
    t: float
    x: float
    y: float
    psi: float
    u: float
    v: float
    r: float
    speed: float
    beta: float
    ax: float                           # aceleração específica (acelerômetro) no CG [m/s²]
    ay: float
    gear: int
    rpm: float
    steer: float                        # esterço médio comandado das rodas [rad]
    throttle: float
    brake: float                        # pedal 0..1
    drag: float                         # [N]
    downforce: float                    # [N]
    heave: float                        # [m]  (+ = sobe)
    pitch: float                        # [rad] (+ = nariz para baixo)
    roll: float                         # [rad] (+ = lado direito para baixo)
    rh_front: float                     # variação de altura do eixo dianteiro [m]
    rh_rear: float
    rack: float                         # deslocamento da cremalheira [m]
    steer_wheel: float                  # ângulo do volante [rad]
    steer_torque: float                 # soma dos momentos no pino-mestre dianteiros [N m]
    brake_pressure_f: float             # pressão de linha dianteira [Pa]
    brake_pressure_r: float
    omega: Tuple[float, ...]            # rotação das rodas [rad/s]
    fz: Tuple[float, ...]               # carga vertical [N]
    fx: Tuple[float, ...]               # força longitudinal (ref. da roda) [N]
    fy: Tuple[float, ...]               # força lateral (ref. da roda) [N]
    mz: Tuple[float, ...]               # torque auto-alinhante [N m]
    util: Tuple[float, ...]             # uso do atrito |F|/(mu Fz) [-]
    kappa: Tuple[float, ...]            # slip longitudinal cinemático [-]
    alpha: Tuple[float, ...]            # deriva cinemática [rad] (+ gera Fy > 0)
    camber: Tuple[float, ...]           # inclinação da roda vs. solo [rad] (+ topo p/ direita)
    travel: Tuple[float, ...]           # curso da suspensão [m] (+ compressão)
    wheel_steer: Tuple[float, ...]      # ângulo de esterço de cada roda (hardpoints) [rad]
    brake_torque: Tuple[float, ...]     # torque de freio por roda [N m]
    spring_force: Tuple[float, ...]     # força na mola [N]
    fuel_mass: float = 0.0              # combustível restante [kg]
    fuel_flow: float = 0.0              # vazão de combustível [g/s]

    @property
    def ax_g(self) -> float:
        return self.ax / G

    @property
    def ay_g(self) -> float:
        return self.ay / G

    def to_dict(self) -> Dict[str, float]:
        d: Dict[str, float] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, tuple):
                for name, vi in zip(WHEELS, val):
                    d[f"{f.name}_{name}"] = vi
            else:
                d[f.name] = val
        return d


# =============================================================================
# Pneu
# =============================================================================
class Tire:
    """Magic Formula normalizada. Slip combinado: Fx/mu_x e Fy/mu_y compartilham f(s),
    s = |(Bx*kappa, By*tan(alpha))|  ->  elipse de atrito."""

    def __init__(self, p: TireParams):
        self.p = p
        self.c, self.e = p.shape_c, p.shape_e
        s = np.linspace(0.01, 20.0, 4000)
        f = np.sin(self.c * np.arctan(s - self.e * (s - np.arctan(s))))
        s_peak = float(s[int(np.argmax(f))])
        self.tan_pk = math.tan(math.radians(p.peak_slip_angle_deg))
        self.bx = s_peak / p.peak_slip_ratio
        self.by = s_peak / self.tan_pk
        self.gopt = math.radians(p.camber_opt_deg)

    def mu(self, fz: float) -> Tuple[float, float]:
        p = self.p
        dz = fz / p.fz_nom - 1.0
        return (max(p.mu_x * (1.0 + p.load_sens_x * dz), 0.3 * p.mu_x),
                max(p.mu_y * (1.0 + p.load_sens_y * dz), 0.3 * p.mu_y))

    def forces(self, fz: float, kappa: float, tan_a: float, gamma: float = 0.0
               ) -> Tuple[float, float, float, float]:
        """tan_a = tan(deriva) (+ = roda escorrega p/ esquerda); gamma = inclinação [rad].
        Retorna (Fx, Fy, Mz, uso_do_atrito) no referencial da roda."""
        if fz <= 1.0:
            return 0.0, 0.0, 0.0, 0.0
        p = self.p
        mux, muy = self.mu(fz)
        h = gamma * math.tanh(100.0 * tan_a)                 # cambagem "útil" (a favor da Fy)
        muy *= max(1.0 + p.camber_sens * (2.0 * h * self.gopt - h * h), 0.5)
        kx, ky = self.bx * kappa, self.by * tan_a
        s = math.hypot(kx, ky)
        if s < 1e-9:
            return 0.0, 0.0, 0.0, 0.0
        f = math.sin(self.c * math.atan(s - self.e * (s - math.atan(s))))
        fx = mux * fz * f * kx / s
        fy = -muy * fz * f * ky / s
        x = abs(tan_a) / self.tan_pk                          # trail cai a ~0 no pico de Fy
        mz = -p.pneumatic_trail * math.cos(0.5 * math.pi * min(x, 1.2)) * fy
        return fx, fy, mz, f

    def lateral_stiffness(self, fz: float) -> float:
        """Rigidez de deriva [N/rad] em Fz (pequenos ângulos, sem cambagem)."""
        return self.by * self.c * self.mu(fz)[1] * fz


# =============================================================================
# Powertrain (motor + câmbio + diferencial)
# =============================================================================
class Powertrain:
    def __init__(self, pp: PowertrainParams, fuel: Optional[FuelParams] = None):
        self.p = pp
        self.fuel = fuel
        self.gear = 0
        self.shift_timer = 0.0

    def ratio(self, gear: Optional[int] = None) -> float:
        g = self.gear if gear is None else gear
        return 0.0 if g < 1 else self.p.gear_ratios[g - 1] * self.p.final_drive

    @property
    def engaged(self) -> bool:
        return self.gear >= 1 and self.shift_timer <= 0.0

    def engine_rpm(self, w) -> float:
        rf = self.p.rear_drive_fraction
        w_ref = rf * 0.5 * (w[RL] + w[RR]) + (1.0 - rf) * 0.5 * (w[FL] + w[FR])
        return max(w_ref, 0.0) * self.ratio() * 60.0 / (2.0 * math.pi)

    def best_gear(self, speed: float, radius: float) -> int:
        pp = self.p
        for g in range(len(pp.gear_ratios), 0, -1):
            rpm = speed / radius * pp.gear_ratios[g - 1] * pp.final_drive * 60.0 / (2.0 * math.pi)
            if rpm >= pp.downshift_rpm:
                return g
        return 1

    def wot_torque(self, rpm: float) -> float:
        x, y = self.p.rpm_table, self.p.torque_table
        if rpm <= x[0]:
            return y[0]
        if rpm >= x[-1]:
            return y[-1]
        i = bisect.bisect_right(x, rpm)
        t = (rpm - x[i - 1]) / (x[i] - x[i - 1])
        return y[i - 1] + t * (y[i] - y[i - 1])

    def update_gear(self, rpm: float, dt: float, request: Optional[int]) -> None:
        pp = self.p
        n = len(pp.gear_ratios)
        if self.shift_timer > 0.0:
            self.shift_timer = max(0.0, self.shift_timer - dt)
        if request is None:
            target = max(self.gear, 1)
            if self.gear >= 1:
                if rpm > pp.upshift_rpm and self.gear < n:
                    target = self.gear + 1
                elif rpm < pp.downshift_rpm and self.gear > 1:
                    target = self.gear - 1
        else:
            target = int(min(max(request, 0), n))
        if target != self.gear and self.shift_timer <= 0.0:
            self.gear = target
            self.shift_timer = pp.shift_time if target >= 1 else 0.0

    def fuel_flow(self, w, throttle: float) -> float:
        """Vazão mássica de combustível [kg/s] no estado atual.

            vazão = idle_flow + bsfc * P_volante * (1 + k_parcial * (1 - carga))
        P_volante = torque líquido (mesmo da dinâmica) x rotação; carga = acelerador x limitador de rotação.
        Em desaceleração (acelerador ~0 e rpm > dfco_rpm) a injeção é cortada: vazão = 0.
        """
        fp, pp = self.fuel, self.p
        if fp is None:
            return 0.0
        rpm = self.engine_rpm(w)
        if self.gear >= 1 and throttle <= fp.dfco_throttle and rpm >= fp.dfco_rpm:
            return 0.0
        flow = fp.idle_flow * 1e-3
        if self.engaged and throttle > 0.0:
            rpm_e = max(rpm, pp.launch_rpm)
            wot = self.wot_torque(rpm_e)
            drag = pp.engine_brake_torque * min(rpm_e / pp.rev_limit, 1.0) if rpm >= pp.idle_rpm else 0.0
            lim = min(max((pp.rev_limit - rpm) / 300.0, 0.0), 1.0)
            load = throttle * lim
            t_net = load * (wot + drag) - drag
            if t_net > 0.0:
                p_w = t_net * rpm_e * 2.0 * math.pi / 60.0
                flow += fp.bsfc * p_w / 3.6e9 * (1.0 + fp.part_load_penalty * (1.0 - load))
        return flow

    def _diff(self, t_axle: float, wl: float, wr: float) -> Tuple[float, float]:
        pp = self.p
        ramp = pp.diff_power_ramp if t_axle >= 0.0 else pp.diff_coast_ramp
        cap = pp.diff_preload + ramp * abs(t_axle)
        bias = max(-cap, min(cap, pp.diff_stiffness * (wl - wr)))
        return 0.5 * t_axle - bias, 0.5 * t_axle + bias

    def torques(self, w, throttle: float):
        """(T[4] torque por roda, rpm do motor, I_refletida[4])."""
        pp = self.p
        T = [0.0, 0.0, 0.0, 0.0]
        I_ref = [0.0, 0.0, 0.0, 0.0]
        rpm = self.engine_rpm(w)
        if not self.engaged:
            return T, rpm, I_ref
        ratio = self.ratio()
        rpm_e = max(rpm, pp.launch_rpm)
        wot = self.wot_torque(rpm_e)
        drag = pp.engine_brake_torque * min(rpm_e / pp.rev_limit, 1.0) if rpm >= pp.idle_rpm else 0.0
        lim = min(max((pp.rev_limit - rpm) / 300.0, 0.0), 1.0)
        t_eng = throttle * lim * (wot + drag) - drag
        t_in = t_eng * ratio * pp.efficiency
        rf = pp.rear_drive_fraction
        T[RL], T[RR] = self._diff(rf * t_in, w[RL], w[RR])
        T[FL], T[FR] = self._diff((1.0 - rf) * t_in, w[FL], w[FR])
        blend = min(max((rpm - pp.launch_rpm) / 500.0, 0.0), 1.0)
        j = pp.engine_inertia * ratio * ratio * blend * 0.5
        I_ref[RL] = I_ref[RR] = j * rf
        I_ref[FL] = I_ref[FR] = j * (1.0 - rf)
        return T, rpm, I_ref


# =============================================================================
# Sistema de freio (pedal -> pressão -> torque por roda)
# =============================================================================
class BrakeSystem:
    def __init__(self, bp: BrakeParams, r_front: float, r_rear: float):
        self.p, self.r_f, self.r_r = bp, r_front, r_rear
        self.a_mc_f = math.pi / 4 * bp.master_cyl_dia_front ** 2
        self.a_mc_r = math.pi / 4 * bp.master_cyl_dia_rear ** 2
        a_cf = bp.caliper_pistons_front * math.pi / 4 * bp.caliper_piston_dia_front ** 2
        a_cr = bp.caliper_pistons_rear * math.pi / 4 * bp.caliper_piston_dia_rear ** 2
        # torque por roda por Pa de pressão: 2 pastilhas * mu * (P * A_pistões) * r_efetivo
        self.k_f = 2.0 * bp.pad_friction * a_cf * bp.rotor_radius_front
        self.k_r = 2.0 * bp.pad_friction * a_cr * bp.rotor_radius_rear

    def target_pressures(self, brake: float) -> Tuple[float, float]:
        bp = self.p
        f = brake * bp.pedal_force_max * bp.pedal_ratio            # força nos cilindros mestres
        pf = f * bp.bias_front / self.a_mc_f - bp.pushout_pressure
        pr = f * (1.0 - bp.bias_front) / self.a_mc_r - bp.pushout_pressure
        return max(pf, 0.0), max(pr, 0.0)

    def wheel_torques(self, pf: float, pr: float) -> Tuple[float, float, float, float]:
        return (self.k_f * pf, self.k_f * pf, self.k_r * pr, self.k_r * pr)

    def max_force_total(self) -> float:
        """Força total de frenagem nos 4 pneus com pedal = 1 (regime permanente) [N]."""
        pf, pr = self.target_pressures(1.0)
        return 2.0 * (self.k_f * pf / self.r_f + self.k_r * pr / self.r_r)

    def force_fraction_front(self) -> float:
        """Fração da força de frenagem no eixo dianteiro (constante da linha de freio real)."""
        pf, pr = self.target_pressures(1.0)
        ff, fr = self.k_f * pf / self.r_f, self.k_r * pr / self.r_r
        return ff / (ff + fr)


# =============================================================================
# Veículo
# =============================================================================
class SevenDofVehicle:
    """
    Vetor de estados x (34):
      0-5   X, Y, psi, u, v, r              6-9    w_fl..w_rr
      10-15 z, theta, phi, z', theta', phi'  16-19  zu (4)    20-23 zu' (4)
      24-27 kappa_dyn (4)   28-31 tan(alpha)_dyn (4)   <- relaxation
      32-33 pressão de linha dianteira / traseira [Pa]
    Estado discreto: marcha, timer de troca, tempo, RoadState.
    """

    def __init__(self, params: Optional[VehicleParams] = None, dt_max: Optional[float] = None):
        self.p = params or VehicleParams()
        p = self.p
        nm = p.numerics
        self.dt_max = float(dt_max) if dt_max else nm.dt_max
        self.v_min, self.w_eps, self.v_relax = nm.v_min, nm.w_eps, nm.relax_min_speed
        hp = p.hardpoints
        if hp is None:
            raise ValueError("VehicleParams.hardpoints vazio: use load_vehicle_params(config, hardpoints)")
        tf, tr = Tire(p.tire_front), Tire(p.tire_rear)
        self.tires = (tf, tf, tr, tr)
        sf, sr = p.susp_front, p.susp_rear
        self.geo: Geometry = build_geometry(hp, tf.p.radius, tr.p.radius, sf.static_camber_deg,
                                            sf.static_toe_deg, sr.static_camber_deg, sr.static_toe_deg)
        g = self.geo
        self.mass_model = g.mass_model
        self.fuel0 = self.mass_model.fuel_mass0           # combustível no início da volta [kg]
        self.fuel = self.fuel0                            # combustível restante [kg]
        self.fuel_flow = 0.0                              # vazão atual [kg/s]
        self._fuel_applied = self.fuel0                   # combustível usado no último cálculo de massas
        self.fb = g.front_balance
        self.xw, self.yw = g.xw, g.yw
        self.lk = g.lookups
        self.sp = (sf, sf, sr, sr)
        self.rad = tuple(t.p.radius for t in self.tires)
        self.iw = tuple(t.p.inertia for t in self.tires)
        self.bs = BrakeSystem(p.brakes, tf.p.radius, tr.p.radius)
        self.cbrk = (self.bs.k_f, self.bs.k_f, self.bs.k_r, self.bs.k_r)
        self.ks = tuple(s.spring_rate for s in self.sp)
        self.cbump = tuple(s.damper_bump for s in self.sp)
        self.creb = tuple(s.damper_rebound for s in self.sp)
        self.ktv = tuple(t.p.vertical_stiffness for t in self.tires)
        self.ctv = tuple(t.p.vertical_damping for t in self.tires)
        # massa total, CG, inércias, cargas estáticas, massas não suspensas (com o combustível inicial)
        self._apply_mass(g.mp)
        # pré-carga da mola (fixa: ajuste de montagem com o tanque cheio)
        self.dpre = tuple(self.fst[i] / (self.ks[i] * self.lk[i].query(0.0, 0.0)[1]) for i in range(4))
        self._fdev = []                                  # F_dev(curso) por eixo (p/ equilíbrio aero)
        for i, kin in ((0, g.kin_front), (2, g.kin_rear)):
            fd = self.ks[i] * (kin.delta + self.dpre[i]) * kin.mr - self.fst[i]
            self._fdev.append((fd, kin.tr))
        self.kgam = tuple(t.p.camber_thrust_ratio for t in self.tires)
        self.sxl = tuple(t.p.relaxation_length_x for t in self.tires)
        self.syl = tuple(t.p.relaxation_length_y for t in self.tires)
        self.mech_trail = g.mech_trail
        self.pt = Powertrain(p.powertrain, p.fuel)
        self.log_enabled = False
        self._log: List[Dict[str, float]] = []
        self._rack_cache = (None, 0.0)
        self._check_step()
        self.reset()

    # ------------------------------------------------------------------ massas (variam com o combustível)
    def _apply_mass(self, mp: MassProps) -> None:
        """Recalcula tudo o que depende da massa/CG/inércia: a, b, h, posições das rodas relativas ao CG,
        inércias, cargas estáticas por roda e pré-carga estática das molas (fst)."""
        g = self.geo
        cg = mp.cg
        self.mass, self.m_s = mp.mass, mp.mass_sprung
        self.h = cg[2]
        cpf, cpr = g.cp_front, g.cp_rear
        self.a, self.b = cpf[0] - cg[0], cg[0] - cpr[0]
        self.L = self.a + self.b
        self.xw = (self.a, self.a, -self.b, -self.b)
        self.yw = (cpf[1] - cg[1], -cpf[1] - cg[1], cpr[1] - cg[1], -cpr[1] - cg[1])
        self.iz = mp.izz + self.p.extra_yaw_inertia
        self.ix_s, self.iy_s = mp.ixx_sprung, mp.iyy_sprung
        self.m_u = (mp.m_unsprung["fl"], mp.m_unsprung["fr"], mp.m_unsprung["rl"], mp.m_unsprung["rr"])
        w = self.mass * G
        ycg = cg[1]
        ff, fr = w * self.b / self.L, w * self.a / self.L
        self.fz_st = (ff * (0.5 + ycg / g.track_front), ff * (0.5 - ycg / g.track_front),
                      fr * (0.5 + ycg / g.track_rear), fr * (0.5 - ycg / g.track_rear))
        self.fst = tuple(self.fz_st[i] - self.m_u[i] * G for i in range(4))

    def refresh_mass(self, fuel: Optional[float] = None) -> None:
        """Aplica as propriedades de massa para `fuel` kg de combustível (padrão: tanque inicial) sem
        mexer no estado dinâmico nem no combustível restante. Usado p/ relatórios estáticos pós-volta."""
        self._apply_mass(self.mass_model.props(self.fuel0 if fuel is None else fuel))
        self._fuel_applied = self.fuel0 if fuel is None else float(fuel)

    FUEL_REFRESH_KG = 5e-4          # recalcula massa/CG/inércia a cada 0,5 g de combustível queimado

    def _check_step(self) -> None:
        """Avisa se o passo interno é grande demais p/ a rigidez da dinâmica das rodas."""
        t = self.tires[0]
        cK = t.bx * t.c * t.p.mu_x * 1.5 * max(self.fz_st)
        lam = cK * self.rad[0] ** 2 / (min(self.iw) * self.v_min)
        self.dt_stable = 2.7 / lam
        if self.dt_max > self.dt_stable:
            warnings.warn(f"dt_max={self.dt_max * 1e3:.2f} ms pode ser instável (limite estimado "
                          f"~{self.dt_stable * 1e3:.2f} ms); reduza o passo interno ou aumente v_min.")

    # ------------------------------------------------------------------ estado
    def _ride_equilibrium(self, speed: float):
        """Equilíbrio estático de heave/pitch/curso/unsprung com a downforce na velocidade dada."""
        ae = self.p.aero
        df = 0.5 * ae.rho * ae.cl_a * speed * speed
        ff, fr = self.fb * df, (1.0 - self.fb) * df
        trf = float(np.interp(0.5 * ff, self._fdev[0][0], self._fdev[0][1]))
        trr = float(np.interp(0.5 * fr, self._fdev[1][0], self._fdev[1][1]))
        zuf, zur = -0.5 * ff / self.ktv[0], -0.5 * fr / self.ktv[2]
        th = ((zur - trr) - (zuf - trf)) / self.L
        z = (zuf - trf) + th * self.a
        return z, th, zuf, zur, trf, trr

    def reset(self, x: float = 0.0, y: float = 0.0, psi: float = 0.0, speed: float = 0.0,
              yaw_rate: float = 0.0, gear: Optional[int] = None) -> None:
        self.fuel, self.fuel_flow = self.fuel0, 0.0          # tanque cheio
        self.refresh_mass()
        s = np.zeros(N_STATES)
        s[0:6] = (x, y, psi, speed, 0.0, yaw_rate)
        s[6:8] = speed / self.rad[0]
        s[8:10] = speed / self.rad[2]
        z, th, zuf, zur, trf, trr = self._ride_equilibrium(speed)
        s[10], s[11] = z, th
        s[16:18], s[18:20] = zuf, zur
        for i in range(4):                       # relaxation já no regime (empuxo de cambagem estático)
            cam = self.lk[i].query(trf if i < 2 else trr, 0.0)[4]
            s[28 + i] = self.kgam[i] * cam
        self.x = s
        self.t = 0.0
        self.road = RoadState()
        self.pt.shift_timer = 0.0
        self.pt.gear = self.pt.best_gear(speed, self.rad[2]) if gear is None else int(gear)
        self._last_ctrl = ControlInput()
        self._log = []

    def get_state(self) -> Dict:
        return dict(x=self.x.copy(), t=self.t, gear=self.pt.gear, shift_timer=self.pt.shift_timer,
                    ctrl=copy.copy(self._last_ctrl), road=copy.copy(self.road), fuel=self.fuel)

    def set_state(self, s: Dict) -> None:
        self.x = np.array(s["x"], dtype=float)
        self.t = s["t"]
        self.pt.gear, self.pt.shift_timer = s["gear"], s["shift_timer"]
        self._last_ctrl = copy.copy(s["ctrl"])
        self.road = copy.copy(s["road"])
        self.fuel = float(s.get("fuel", self.fuel0))
        self.refresh_mass(self.fuel)

    def clone(self) -> "SevenDofVehicle":
        return copy.deepcopy(self)

    def _rack(self, steer: float) -> float:
        if self._rack_cache[0] != steer:
            self._rack_cache = (steer, self.geo.rack_from_steer(steer))
        return self._rack_cache[1]

    # ------------------------------------------------------------------ dinâmica
    def _dynamics(self, x, c: ControlInput):
        """Equações de movimento completas. Retorna (dx, diagnóstico)."""
        p, ae = self.p, self.p.aero
        m, h, g = self.mass, self.h, self.geo
        (X, Y, psi, u, v, r, w0, w1, w2, w3, z, th, ph, zdot, thdot, phdot,
         zu0, zu1, zu2, zu3, zv0, zv1, zv2, zv3,
         kd0, kd1, kd2, kd3, ad0, ad1, ad2, ad3, pf, pr) = x.tolist()
        w = (w0, w1, w2, w3)
        zu = (zu0, zu1, zu2, zu3)
        zv = (zv0, zv1, zv2, zv3)
        kdyn = (kd0, kd1, kd2, kd3)
        adyn = (ad0, ad1, ad2, ad3)

        # --- aerodinâmica (balanço pelo centro de pressão)
        q = 0.5 * ae.rho * u * u
        drag = ae.cd_a * q * (1.0 if u >= 0.0 else -1.0)
        df = ae.cl_a * q
        dff, dfr = df * self.fb, df * (1.0 - self.fb)

        # --- suspensão por hardpoints: curso, mola (razão de movimento), camber, esterço
        rack = self._rack(c.steer)
        tr, fs, mrr, dyc, dxc, cam, stw, spf = ([0.0] * 4 for _ in range(8))
        for i in range(4):
            xi, yi = self.xw[i], self.yw[i]
            tri = zu[i] - (z - th * xi + ph * yi)
            trd = zv[i] - (zdot - thdot * xi + phdot * yi)
            d, mr_, dy_, dx_, ca_, st_ = self.lk[i].query(tri, rack)
            spf[i] = self.ks[i] * (d + self.dpre[i])
            cdp = self.cbump[i] if trd > 0.0 else self.creb[i]
            fs[i] = spf[i] * mr_ - self.fst[i] + cdp * mr_ * mr_ * trd
            tr[i], mrr[i], dyc[i], dxc[i], cam[i], stw[i] = tri, mr_, dy_, dx_, ca_, st_
        for iL, iR, kA, t_ax in ((0, 1, p.susp_front.arb_rate, g.track_front),
                                 (2, 3, p.susp_rear.arb_rate, g.track_rear)):
            fa = kA * (tr[iL] - tr[iR]) / (t_ax * t_ax)
            fs[iL] += fa
            fs[iR] -= fa

        # --- freios: pressão de linha -> torque por roda
        tq, rpm, i_ref = self.pt.torques(w, c.throttle)
        pf_t, pr_t = self.bs.target_pressures(c.brake)
        tau_b = p.brakes.line_time_constant
        dpf, dpr = (pf_t - pf) / tau_b, (pr_t - pr) / tau_b
        pmax = max(pf, 0.0), max(pr, 0.0)

        # --- pneus
        fxb, fyb, fz, dw = [0.0] * 4, [0.0] * 4, [0.0] * 4, [0.0] * 4
        dk, da = [0.0] * 4, [0.0] * 4
        fxw_l, fyw_l, mz_l, ut_l = [0.0] * 4, [0.0] * 4, [0.0] * 4, [0.0] * 4
        kap_l, alp_l, gam_l, tb_l = [0.0] * 4, [0.0] * 4, [0.0] * 4, [0.0] * 4
        mz_yaw = 0.0
        eps = self.w_eps
        for i in range(4):
            xi, yi = self.xw[i], self.yw[i]
            tire = self.tires[i]
            fzi = max(0.0, self.fz_st[i] - self.ktv[i] * zu[i] - self.ctv[i] * zv[i])
            gam = cam[i] + ph                                          # cambagem vs. solo
            vx, vy = u - r * yi, v + r * xi
            cd, sd = math.cos(stw[i]), math.sin(stw[i])
            vxw, vyw = vx * cd + vy * sd, -vx * sd + vy * cd
            den = max(abs(vxw), self.v_min)
            Rw = self.rad[i]
            kap_ss = (w[i] * Rw - vxw) / den
            tan_ss = vyw / den
            tan_c = tan_ss + self.kgam[i] * gam
            veff = max(abs(vxw), self.v_relax)
            if self.sxl[i] > 0.0:
                ke = kdyn[i]
                dk[i] = veff / self.sxl[i] * (kap_ss - ke)
            else:
                ke = kap_ss
            if self.syl[i] > 0.0:
                ae_ = adyn[i]
                da[i] = veff / self.syl[i] * (tan_c - ae_)
            else:
                ae_ = tan_c
            fxw, fyw, mzi, util = tire.forces(fzi, ke, ae_, gam)
            fxb[i] = fxw * cd - fyw * sd
            fyb[i] = fxw * sd + fyw * cd
            mz_yaw += xi * fyb[i] - yi * fxb[i] + mzi
            t_brk = self.cbrk[i] * pmax[0 if i < 2 else 1] * math.tanh(w[i] / eps)
            t_rr = tire.p.rolling_coeff * fzi * Rw * math.tanh(w[i] / eps)
            dw[i] = (tq[i] - t_brk - t_rr - fxw * Rw) / (self.iw[i] + i_ref[i])
            fz[i] = fzi
            fxw_l[i], fyw_l[i], mz_l[i], ut_l[i], tb_l[i] = fxw, fyw, mzi, util, t_brk
            kap_l[i], alp_l[i], gam_l[i] = kap_ss, -math.atan(tan_ss), gam

        # --- jacking por trabalho virtual: Fz_link = -(Fy dy_cp/dq + Fx dx_cp/dq)
        fbv = [fs[i] - (fyb[i] * dyc[i] + fxb[i] * dxc[i]) for i in range(4)]

        # --- massa suspensa: heave, pitch, roll
        sum_fx, sum_fy = sum(fxb), sum(fyb)
        zdd = (sum(fbv) - df) / self.m_s
        my = (-h * sum_fx - (g.drag_height - h) * drag
              - sum(self.xw[i] * fbv[i] for i in range(4)) + self.a * dff - self.b * dfr)
        mx = h * sum_fy + sum(self.yw[i] * fbv[i] for i in range(4))
        thdd, phdd = my / self.iy_s, mx / self.ix_s

        # --- massas não suspensas
        zvdot = [(-fbv[i] + fz[i] - self.fz_st[i]) / self.m_u[i] for i in range(4)]

        # --- plano
        ax_s = (sum_fx - drag) / m
        ay_s = sum_fy / m
        gx = -G * math.sin(self.road.grade)
        gy = -G * math.sin(self.road.bank)
        cp, sp_ = math.cos(psi), math.sin(psi)
        dx = np.array([u * cp - v * sp_, u * sp_ + v * cp, r,
                       ax_s + gx + v * r, ay_s + gy - u * r, mz_yaw / self.iz,
                       dw[0], dw[1], dw[2], dw[3],
                       zdot, thdot, phdot, zdd, thdd, phdd,
                       zv0, zv1, zv2, zv3, zvdot[0], zvdot[1], zvdot[2], zvdot[3],
                       dk[0], dk[1], dk[2], dk[3], da[0], da[1], da[2], da[3], dpf, dpr])
        diag = (ax_s, ay_s, fz, fxw_l, fyw_l, mz_l, ut_l, kap_l, alp_l, gam_l, tr, rpm, drag, df,
                rack, stw, tb_l, spf)
        return dx, diag

    # --------------------------------------------------------------- integração
    def _substep(self, c: ControlInput, h: float) -> None:
        self.pt.update_gear(self.pt.engine_rpm(self.x[6:10]), h, c.gear)
        x = self.x
        k1, _ = self._dynamics(x, c)
        k2, _ = self._dynamics(x + 0.5 * h * k1, c)
        k3, _ = self._dynamics(x + 0.5 * h * k2, c)
        k4, _ = self._dynamics(x + h * k3, c)
        self.x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.t += h

    def step(self, ctrl: ControlInput, dt: float, road: Optional[RoadState] = None,
             dt_max: Optional[float] = None) -> VehicleOutputs:
        """Avança dt segundos em passos internos <= dt_max (argumento > self.dt_max > config)."""
        if road is not None:
            self.road = road
        c = replace(ctrl, throttle=min(max(ctrl.throttle, 0.0), 1.0),
                    brake=min(max(ctrl.brake, 0.0), 1.0))
        if self.fuel0 > 0.0 and self.fuel <= 0.0:
            c = replace(c, throttle=0.0)                    # tanque vazio: sem injeção
        limit = float(dt_max) if dt_max else self.dt_max
        n = max(1, math.ceil(dt / limit - 1e-9))
        h = dt / n
        for _ in range(n):
            self._substep(c, h)
        self._last_ctrl = c
        # consumo de combustível (a vazão varia devagar: integra por passo do piloto) e massas quase estáticas
        self.fuel_flow = self.pt.fuel_flow(self.x[6:10], c.throttle)
        if self.fuel0 > 0.0:
            self.fuel = max(self.fuel - self.fuel_flow * dt, 0.0)
            if abs(self.fuel - self._fuel_applied) >= self.FUEL_REFRESH_KG or self.fuel <= 0.0:
                self.refresh_mass(self.fuel)
        out = self.get_outputs()
        if self.log_enabled:
            self._log.append(out.to_dict())
        return out

    def derivatives(self, x, ctrl: ControlInput) -> np.ndarray:
        """dx/dt (34) para um estado arbitrário — p/ integradores externos ou linearização."""
        return self._dynamics(np.asarray(x, dtype=float), ctrl)[0]

    # ------------------------------------------------------------------ saídas
    def get_outputs(self) -> VehicleOutputs:
        c = self._last_ctrl
        _, d = self._dynamics(self.x, c)
        ax, ay, fz, fxw, fyw, mz, ut, kap, alp, gam, tr, rpm, drag, df, rack, stw, tb, spf = d
        X, Y, psi, u, v, r = self.x[:6].tolist()
        z, th, ph = self.x[10:13].tolist()
        steer_tq = sum(mz[i] - self.mech_trail * fyw[i] for i in (0, 1))
        return VehicleOutputs(
            t=self.t, x=X, y=Y, psi=psi, u=u, v=v, r=r, speed=math.hypot(u, v),
            beta=math.atan2(v, max(abs(u), 1e-3)), ax=ax, ay=ay,
            gear=self.pt.gear, rpm=rpm, steer=c.steer, throttle=c.throttle, brake=c.brake,
            drag=drag, downforce=df, heave=z, pitch=th, roll=ph,
            rh_front=z - th * self.a, rh_rear=z + th * self.b, rack=rack,
            steer_wheel=rack / self.geo.rack_per_rev * 2.0 * math.pi, steer_torque=steer_tq,
            brake_pressure_f=float(self.x[32]), brake_pressure_r=float(self.x[33]),
            omega=tuple(self.x[6:10].tolist()), fz=tuple(fz), fx=tuple(fxw), fy=tuple(fyw),
            mz=tuple(mz), util=tuple(ut), kappa=tuple(kap), alpha=tuple(alp),
            camber=tuple(gam), travel=tuple(tr), wheel_steer=tuple(stw),
            brake_torque=tuple(tb), spring_force=tuple(spf),
            fuel_mass=self.fuel, fuel_flow=self.fuel_flow * 1000.0)

    # ------------------------------------------------------------- log / execução
    def enable_log(self, on: bool = True, clear: bool = True) -> None:
        self.log_enabled = on
        if clear:
            self._log = []

    def results(self) -> Dict[str, np.ndarray]:
        if not self._log:
            return {}
        return {k: np.array([row[k] for row in self._log]) for k in self._log[0]}

    def run(self, controller: Callable[[VehicleOutputs], ControlInput], t_end: float,
            dt: float = 0.01, stop: Optional[Callable[[VehicleOutputs], bool]] = None
            ) -> Dict[str, np.ndarray]:
        self.enable_log(True)
        out = self.get_outputs()
        while self.t < t_end - 1e-12:
            out = self.step(controller(out), dt)
            if stop is not None and stop(out):
                break
        return self.results()


# =============================================================================
# Análise estática (frequências, gradientes, rigidez) — usada nos relatórios
# =============================================================================
def static_summary(car: SevenDofVehicle) -> List[Tuple[str, float, str]]:
    p, g = car.p, car.geo
    sf, sr = p.susp_front, p.susp_rear
    m, h, a, b, L = car.mass, car.h, car.a, car.b, car.L
    kf = car.ks[0] * car.lk[0].query(0.0, 0.0)[1] ** 2            # taxa na roda = k * MR²
    kr = car.ks[2] * car.lk[2].query(0.0, 0.0)[1] ** 2
    hf = g.kin_front.static()["roll_center_height_m"]
    hr = g.kin_rear.static()["roll_center_height_m"]
    h_ra = hf + (hr - hf) * a / L
    k_rf = kf * g.track_front ** 2 / 2 + sf.arb_rate
    k_rr = kr * g.track_rear ** 2 / 2 + sr.arb_rate
    ktf, ktr = p.tire_front.vertical_stiffness, p.tire_rear.vertical_stiffness
    kt_rf, kt_rr = ktf * g.track_front ** 2 / 2, ktr * g.track_rear ** 2 / 2
    k_rf_eff, k_rr_eff = k_rf * kt_rf / (k_rf + kt_rf), k_rr * kt_rr / (k_rr + kt_rr)
    k_pitch = 2 * kf * a * a + 2 * kr * b * b
    mf, mr_ = car.m_s * b / L / 2, car.m_s * a / L / 2
    keq_f, keq_r = kf * ktf / (kf + ktf), kr * ktr / (kr + ktr)
    zeta = lambda s, k, mc: 0.25 * (s.damper_bump + s.damper_rebound) / math.sqrt(k * mc) * 1.0
    f2 = lambda k, mm: math.sqrt(k / mm) / (2 * math.pi)
    caf = 2 * car.tires[0].lateral_stiffness(car.fz_st[0])
    car_ = 2 * car.tires[2].lateral_stiffness(car.fz_st[2])
    k_us = m * G * b / L / caf - m * G * a / L / car_
    bf = car.bs.force_fraction_front()
    return [
        ("massa_total", m, "kg"), ("massa_suspensa", car.m_s, "kg"),
        ("massa_combustivel_inicial", car.fuel0, "kg"),
        ("carga_estatica_dianteira", m * G * b / L, "N"), ("carga_estatica_traseira", m * G * a / L, "N"),
        ("altura_centro_rolagem_no_CG", h_ra, "m"),
        ("taxa_na_roda_dianteira", kf, "N/m"), ("taxa_na_roda_traseira", kr, "N/m"),
        ("rigidez_rolagem_dianteira", k_rf, "N.m/rad"), ("rigidez_rolagem_traseira", k_rr, "N.m/rad"),
        ("distribuicao_rigidez_rolagem_dianteira", k_rf / (k_rf + k_rr) * 100, "%"),
        ("gradiente_rolagem_estimado", m * G * (h - h_ra) / (k_rf_eff + k_rr_eff) * 180 / math.pi, "deg/g"),
        ("rigidez_arfagem", k_pitch, "N.m/rad"),
        ("gradiente_arfagem", m * G * h / k_pitch * 180 / math.pi, "deg/g"),
        ("frequencia_ride_dianteira", f2(keq_f, mf), "Hz"), ("frequencia_ride_traseira", f2(keq_r, mr_), "Hz"),
        ("razao_amortecimento_dianteira", zeta(sf, kf, mf) * lk_mr2(car, 0), "-"),
        ("razao_amortecimento_traseira", zeta(sr, kr, mr_) * lk_mr2(car, 2), "-"),
        ("frequencia_wheel_hop_dianteira", f2(kf + ktf, car.m_u[0]), "Hz"),
        ("frequencia_wheel_hop_traseira", f2(kr + ktr, car.m_u[2]), "Hz"),
        ("rigidez_deriva_eixo_dianteiro", caf, "N/rad"), ("rigidez_deriva_eixo_traseiro", car_, "N/rad"),
        ("gradiente_subesterco_estimado", k_us * 180 / math.pi, "deg/g"),
        ("frenagem_fracao_dianteira_real", 100 * bf, "%"),
        ("frenagem_forca_maxima_total", car.bs.max_force_total(), "N"),
        ("frenagem_desaceleracao_maxima_pedal", car.bs.max_force_total() / (m * G), "g"),
    ]


def lk_mr2(car: SevenDofVehicle, i: int) -> float:
    """Fator MR² usado para levar o amortecimento do amortecedor à roda."""
    return car.lk[i].query(0.0, 0.0)[1] ** 2
