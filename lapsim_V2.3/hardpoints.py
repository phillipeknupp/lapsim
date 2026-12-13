"""
hardpoints.py
=============
Toda a geometria do veículo vem de HARDPOINTS (pontos 3D) lidos de um arquivo TOML:

    - modelo de massas           -> massa total, CG, inércias (Ix, Iy, Iz), carga estática por eixo
                                    (entrada simplificada: ver "Modelo de massas" abaixo)
    - suspensão duplo A (esq.)   -> cambagem, toe, curso, razão de movimento, centro de rolagem,
                                    anti-dive/anti-squat, variação de bitola (por resolução 3D)
    - direção (cremalheira)      -> ângulo de esterço de cada roda (Ackermann real + bump steer)
    - carroceria                 -> centro de pressão aerodinâmico (balanço de downforce), altura do arrasto

Sistema de coordenadas (ISO 8855): origem NO SOLO, sob o centro da roda dianteira (eixo dianteiro),
x para frente, y para a esquerda, z para cima [m]. Informe os pontos do lado ESQUERDO (y > 0);
o lado direito é o espelho (y -> -y).

Cinemática: a manga de eixo é um corpo rígido definido por 3 pontos (rótula inferior LBJ, rótula
superior UBJ, ponto externo da barra de direção TRO). Para cada ângulo do braço inferior, UBJ e TRO são
obtidos por interseção de esferas (comprimentos dos braços/barra constantes). A roda (centro, eixo)
acompanha a manga. O acionamento da mola pode ser direto (braço -> mola) ou push-rod + rocker.
As curvas são tabeladas (curso x cremalheira) e consultadas em tempo de simulação.

Modelo de massas (entrada simplificada; posições, inércias e divisão suspensa/não suspensa são CALCULADAS)
    [mass_susp_front] / [mass_susp_rear]  massa de cada componente da suspensão do eixo (soma dos DOIS lados).
        Cada componente é posicionado pelos hardpoints do próprio eixo e dividido em parcela suspensa e não
        suspensa por equilíbrio estático (momento da gravidade em torno do eixo de articulação do braço):
            roda/pneu, manga/cubo, freio, outros ........ 100 % não suspensos
            braços superior/inferior (duas pernas) ....... fração suspensa = 1 - l(CG)/l(rótula externa)
            barra de direção, push-rod, mola/amortecedor . metade em cada ponta; a ponta presa a um braço
                                                           segue a razão de alavanca do ponto no braço
            rocker ....................................... 100 % suspenso
    [sprung_body]        massa suspensa do veículo SEM as suspensões e SEM combustível (+ posição do CG).
    [correction_masses]  quatro massas pontuais (frente, trás, lado do piloto, lado do carona) que corrigem
                         CG e inércias; só as massas são obrigatórias (posições têm padrão).
    [fuel_tank]          massa de combustível no início da volta (o consumo é calculado em sevendof_core).
    O formato antigo ([[mass]] com posição/inércia de cada massa) continua aceito; não misture os dois.

Princípio do trabalho virtual: a força vertical que as barras transmitem à carroceria por força
longitudinal/lateral do pneu é  Fz_link = -(Fy * dy_cp/dq + Fx * dx_cp/dq),  com q = curso da roda e
cp = ponto de contato. Isso dá, de uma vez só, o jacking do centro de rolagem e o anti-dive/anti-squat.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Vec = Tuple[float, float, float]
G = 9.80665


# =============================================================================
# Estruturas de dados
# =============================================================================
@dataclass
class MassPoint:
    name: str
    mass: float                               # [kg]
    pos: Vec                                  # (x, y, z) [m]
    corner: str = ""                          # "" = massa suspensa; "fl","fr","rl","rr" = não suspensa
    symmetric: bool = False                   # cria a imagem espelhada (y -> -y) com a MESMA massa
    inertia: Vec = (0.0, 0.0, 0.0)            # inércia própria (Ixx, Iyy, Izz) em torno do próprio CG


@dataclass
class SuspensionHP:
    steerable: bool = False
    uca_front: Vec = (0, 0, 0)                # pivô interno dianteiro do braço superior
    uca_rear: Vec = (0, 0, 0)
    uca_outer: Vec = (0, 0, 0)                # rótula superior (UBJ)
    lca_front: Vec = (0, 0, 0)                # pivô interno dianteiro do braço inferior
    lca_rear: Vec = (0, 0, 0)
    lca_outer: Vec = (0, 0, 0)                # rótula inferior (LBJ)
    tie_inner: Vec = (0, 0, 0)                # ponto interno da barra de direção (cremalheira / chassi)
    tie_outer: Vec = (0, 0, 0)                # ponto externo (manga)
    wheel_center: Vec = (0, 0, 0)
    actuation: str = "pushrod"                # "pushrod" | "direct"
    pushrod_on: str = "lca"                   # braço onde o push-rod se fixa: "lca" | "uca"
    pushrod_outer: Vec = (0, 0, 0)            # ponto no braço (pushrod) / ponto no braço p/ mola (direct)
    rocker_pushrod: Vec = (0, 0, 0)
    rocker_spring: Vec = (0, 0, 0)
    rocker_axis_a: Vec = (0, 0, 0)
    rocker_axis_b: Vec = (0, 0, 0)
    spring_chassis: Vec = (0, 0, 0)           # extremidade da mola/amortecedor no chassi


@dataclass
class BodyHP:
    aero_center: Vec = (-0.95, 0.0, 0.45)     # centro de pressão da downforce
    drag_height: float = 0.35                 # altura de aplicação do arrasto [m]


@dataclass
class SteeringHP:
    rack_travel_per_rev: float = 0.094        # curso da cremalheira por volta do volante [m/rev]
    rack_limit: float = 0.045                 # curso máximo da cremalheira para cada lado [m]


@dataclass
class SuspMasses:
    """Massa de cada componente da suspensão de UM eixo, somando os DOIS lados [kg]."""
    wheel_tire: float = 0.0                   # roda + pneu                       (100 % não suspensa)
    upright_hub: float = 0.0                  # manga de eixo + cubo + rolamentos (100 % não suspensa)
    brake: float = 0.0                        # disco + pinça                     (100 % não suspensa)
    other_unsprung: float = 0.0               # semi-eixo, coroa/cubo de corrente etc. (100 % não suspensa)
    uca: float = 0.0                          # braço superior (as duas pernas)
    lca: float = 0.0                          # braço inferior (as duas pernas)
    tie_rod: float = 0.0                      # barra de direção / convergência
    pushrod: float = 0.0                      # push-rod (só actuation = "pushrod")
    rocker: float = 0.0                       # rocker/bellcrank (só actuation = "pushrod")
    spring_damper: float = 0.0                # mola + amortecedor


@dataclass
class SprungBody:
    """Massa suspensa do veículo sem as suspensões e sem combustível."""
    mass: float = 0.0
    cg: Vec = (0.0, 0.0, 0.0)                 # posição do CG dessa massa [m]
    size: Optional[Vec] = None                # (comprimento, largura, altura) p/ a inércia (padrão: caixa dos pivôs)
    inertia: Optional[Vec] = None             # (Ixx, Iyy, Izz) próprios [kg m²]; sobrepõe `size`


@dataclass
class CorrectionMasses:
    """Quatro massas pontuais para corrigir CG e inércias. Posições: padrão calculado (ver mass_defaults)."""
    front: float = 0.0
    rear: float = 0.0
    driver_side: float = 0.0                  # lado do piloto  (esquerdo, y > 0)
    passenger_side: float = 0.0               # lado do carona  (direito,  y < 0)
    front_pos: Optional[Vec] = None
    rear_pos: Optional[Vec] = None
    driver_side_pos: Optional[Vec] = None
    passenger_side_pos: Optional[Vec] = None


@dataclass
class FuelTank:
    mass: float = 0.0                         # combustível no início da volta [kg]
    position: Optional[Vec] = None            # CG do combustível [m] (padrão: CG da massa suspensa)


@dataclass
class Hardpoints:
    masses: List[MassPoint] = field(default_factory=list)     # formato ANTIGO ([[mass]])
    body: BodyHP = field(default_factory=BodyHP)
    steering: SteeringHP = field(default_factory=SteeringHP)
    susp_front: SuspensionHP = field(default_factory=SuspensionHP)
    susp_rear: SuspensionHP = field(default_factory=SuspensionHP)
    mass_susp_front: SuspMasses = field(default_factory=SuspMasses)
    mass_susp_rear: SuspMasses = field(default_factory=SuspMasses)
    sprung_body: Optional[SprungBody] = None                  # presente => modelo simplificado
    correction: CorrectionMasses = field(default_factory=CorrectionMasses)
    fuel_tank: FuelTank = field(default_factory=FuelTank)


# =============================================================================
# Leitura do arquivo
# =============================================================================
def _vec(val, where: str) -> Vec:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{where}: esperado [x, y, z], recebido {val!r}")
    return tuple(float(a) for a in val)                       # type: ignore[return-value]


def _fill(obj, data: Dict, where: str):
    names = {f for f in obj.__dataclass_fields__}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"Chaves desconhecidas em [{where}]: {sorted(unknown)}")
    for k, v in data.items():
        cur = getattr(obj, k)
        if isinstance(cur, tuple) and len(cur) == 3:
            setattr(obj, k, _vec(v, f"{where}.{k}"))
        elif isinstance(cur, bool):
            setattr(obj, k, bool(v))
        elif isinstance(cur, str):
            setattr(obj, k, str(v))
        else:
            setattr(obj, k, float(v))
    return obj


def load_hardpoints(path: str) -> Hardpoints:
    """Lê o arquivo de hardpoints. O caminho é SEMPRE informado pela linha de comando (--hardpoints): não há padrão."""
    if not path:
        raise ValueError("informe o arquivo de hardpoints pela linha de comando (--hardpoints ARQUIVO.toml)")
    p = Path(path)
    try:
        import tomllib
    except ModuleNotFoundError:                               # Python < 3.11
        import tomli as tomllib                               # pip install tomli
    with open(p, "rb") as fh:
        d = tomllib.load(fh)
    hp = Hardpoints()
    new_sections = {"mass_susp_front", "mass_susp_rear", "sprung_body", "correction_masses", "fuel_tank"}
    allowed = {"mass", "body", "steering", "susp_front", "susp_rear"} | new_sections
    if set(d) - allowed:
        raise ValueError(f"{p}: seções desconhecidas {sorted(set(d) - allowed)}")
    if "mass" in d and (new_sections & set(d)):
        raise ValueError(f"{p}: use [[mass]] (formato antigo) OU [mass_susp_*]/[sprung_body]/[correction_masses]/"
                         f"[fuel_tank] (formato simplificado), não os dois: as massas seriam contadas duas vezes")
    _load_simple_masses(hp, d, str(p))
    for i, m in enumerate(d.get("mass", [])):
        if "position" not in m:
            raise ValueError(f"{p}: [[mass]] #{i + 1} sem 'position'")
        hp.masses.append(MassPoint(
            name=str(m.get("name", f"massa{i + 1}")), mass=float(m["mass"]),
            pos=_vec(m["position"], f"mass[{i}].position"), corner=str(m.get("corner", "")),
            symmetric=bool(m.get("symmetric", False)),
            inertia=_vec(m.get("inertia", [0, 0, 0]), f"mass[{i}].inertia")))
    _fill(hp.body, d.get("body", {}), "body")
    _fill(hp.steering, d.get("steering", {}), "steering")
    _fill(hp.susp_front, d.get("susp_front", {}), "susp_front")
    _fill(hp.susp_rear, d.get("susp_rear", {}), "susp_rear")
    hp.susp_front.steerable = True
    hp.susp_rear.steerable = False
    return hp


def _opt_vec(data: Dict, key: str, where: str) -> Optional[Vec]:
    return _vec(data[key], f"{where}.{key}") if key in data else None


def _nonneg(obj, names: Sequence[str], where: str) -> None:
    for n in names:
        if getattr(obj, n) < 0.0:
            raise ValueError(f"[{where}] {n} = {getattr(obj, n)}: a massa não pode ser negativa")


def _load_simple_masses(hp: Hardpoints, d: Dict, where: str) -> None:
    """Lê as seções do modelo de massas simplificado (se existirem)."""
    for key, attr in (("mass_susp_front", hp.mass_susp_front), ("mass_susp_rear", hp.mass_susp_rear)):
        data = d.get(key, {})
        unknown = set(data) - set(attr.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{where}: chaves desconhecidas em [{key}]: {sorted(unknown)} "
                             f"(válidas: {sorted(attr.__dataclass_fields__)})")
        for k, v in data.items():
            setattr(attr, k, float(v))
        _nonneg(attr, list(attr.__dataclass_fields__), key)
    if "sprung_body" in d:
        data = d["sprung_body"]
        unknown = set(data) - {"mass", "cg", "size", "inertia"}
        if unknown:
            raise ValueError(f"{where}: chaves desconhecidas em [sprung_body]: {sorted(unknown)}")
        if "mass" not in data or "cg" not in data:
            raise ValueError(f"{where}: [sprung_body] exige 'mass' e 'cg' (posição do CG [x, y, z])")
        hp.sprung_body = SprungBody(mass=float(data["mass"]), cg=_vec(data["cg"], "sprung_body.cg"),
                                    size=_opt_vec(data, "size", "sprung_body"),
                                    inertia=_opt_vec(data, "inertia", "sprung_body"))
        if hp.sprung_body.mass <= 0.0:
            raise ValueError(f"{where}: [sprung_body] mass deve ser > 0")
    if "correction_masses" in d:
        data = d["correction_masses"]
        names = ("front", "rear", "driver_side", "passenger_side")
        valid = set(names) | {n + "_pos" for n in names}
        unknown = set(data) - valid
        if unknown:
            raise ValueError(f"{where}: chaves desconhecidas em [correction_masses]: {sorted(unknown)}")
        c = hp.correction
        for n in names:
            setattr(c, n, float(data.get(n, 0.0)))
            setattr(c, n + "_pos", _opt_vec(data, n + "_pos", "correction_masses"))
        _nonneg(c, names, "correction_masses")
    if "fuel_tank" in d:
        data = d["fuel_tank"]
        unknown = set(data) - {"mass", "position"}
        if unknown:
            raise ValueError(f"{where}: chaves desconhecidas em [fuel_tank]: {sorted(unknown)}")
        hp.fuel_tank = FuelTank(mass=float(data.get("mass", 0.0)), position=_opt_vec(data, "position", "fuel_tank"))
        _nonneg(hp.fuel_tank, ["mass"], "fuel_tank")


# =============================================================================
# Propriedades de massa
# =============================================================================
CORNERS = ("fl", "fr", "rl", "rr")
_MIRROR = {"fl": "fr", "fr": "fl", "rl": "rr", "rr": "rl", "": ""}


def _nz(v: Sequence[float]) -> bool:
    """True se o ponto foi informado (a origem [0,0,0] marca 'não usado')."""
    return abs(v[0]) + abs(v[1]) + abs(v[2]) > 0.0


def _expand(points: Sequence[MassPoint]) -> List[MassPoint]:
    out = []
    for m in points:
        if m.corner not in CORNERS + ("",):
            raise ValueError(f"massa '{m.name}': corner inválido '{m.corner}'")
        out.append(m)
        if m.symmetric:
            out.append(MassPoint(m.name + "_esp", m.mass, (m.pos[0], -m.pos[1], m.pos[2]),
                                 _MIRROR[m.corner], False, m.inertia))
    return out


@dataclass
class SplitRow:
    """Resultado da divisão de um componente de suspensão (total dos DOIS lados)."""
    axle: str                                  # "diant" | "tras"
    component: str
    total: float                               # [kg]
    sprung: float
    unsprung: float
    pos: Vec                                   # CG do componente (lado esquerdo) [m]
    rule: str                                  # como foi dividido


# ----------------------------------------------------------------------------- suspensão por eixo
def _rod_inertia(m: float, a: np.ndarray, b: np.ndarray) -> Vec:
    """Barra delgada uniforme entre a e b: (Ixx, Iyy, Izz) próprios no referencial global."""
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return (0.0, 0.0, 0.0)
    u = d / L
    k = m * L * L / 12.0
    return (k * (1.0 - u[0] ** 2), k * (1.0 - u[1] ** 2), k * (1.0 - u[2] ** 2))


def _susp_mass_points(hs: SuspensionHP, sm: SuspMasses, axle: str, corner: str
                      ) -> Tuple[List[MassPoint], List[SplitRow]]:
    """Posiciona e divide (suspensa/não suspensa) os componentes de UM eixo a partir dos hardpoints.

    Trabalha com o lado esquerdo e UM lado de massa (metade do total do eixo); o lado direito é o espelho.
    A fração não suspensa de uma massa em p presa a um braço articulado no eixo (a_in -> b_in) e apoiado na
    rótula externa `out` é a razão dos braços de alavanca da gravidade em torno do eixo do braço:
            f_ns = l(p) / l(out),   l(q) = distância horizontal de q ao plano vertical que contém o eixo
    (equilíbrio estático de um corpo articulado: a rótula externa — e portanto a manga/roda — carrega f_ns).
    """
    P = lambda v: np.array(v, float)
    pts: List[MassPoint] = []
    rows: List[SplitRow] = []
    act = hs.actuation
    if act not in ("pushrod", "direct"):
        raise ValueError(f"actuation inválido: {act}")
    if act == "direct" and (sm.pushrod > 0.0 or sm.rocker > 0.0):
        raise ValueError(f"[mass_susp_{axle}] pushrod/rocker informados, mas a suspensão {axle} é 'direct' "
                         f"(sem push-rod nem rocker): zere essas massas")

    def need(comp: str, *names: str) -> None:
        miss = [n for n in names if not _nz(getattr(hs, n))]
        if miss:
            raise ValueError(f"[mass_susp_{axle}] {comp} = {getattr(sm, comp)} kg, mas faltam os hardpoints "
                             f"{miss} em [susp_{'front' if axle == 'diant' else 'rear'}]")

    def lever(arm: str):
        """(função l(p), rótula externa) do braço 'uca' | 'lca'."""
        a, b, out = P(getattr(hs, arm + "_front")), P(getattr(hs, arm + "_rear")), P(getattr(hs, arm + "_outer"))
        k = (b - a) / np.linalg.norm(b - a)
        l = lambda q: float(k[0] * (q[1] - a[1]) - k[1] * (q[0] - a[0]))
        lo = l(out)
        if abs(lo) < 1e-6:
            return (lambda q: 0.5), out
        return (lambda q: min(max(l(q) / lo, 0.0), 1.0)), out

    def emit(comp: str, m_side: float, pos, f_uns: float, inertia: Vec, rule: str):
        """Cria o par (parte suspensa, parte não suspensa) no mesmo ponto (m_side = massa de UM lado)."""
        pos = tuple(float(v) for v in pos)
        for suffix, frac, cr in (("susp", 1.0 - f_uns, ""), ("nsusp", f_uns, corner)):
            if frac * m_side > 0.0:
                pts.append(MassPoint(f"{axle}_{comp}_{suffix}", frac * m_side, pos, cr, True,
                                     tuple(frac * i for i in inertia)))     # type: ignore[arg-type]
        rows.append(SplitRow(axle, comp, 2 * m_side, 2 * m_side * (1.0 - f_uns), 2 * m_side * f_uns, pos, rule))

    def emit_multi(comp: str, parts, rule: str):
        """parts = [(massa, pos, f_uns, inércia)]; uma única linha de resumo."""
        tot = sum(p[0] for p in parts)
        for i, (m, pos, f, ine) in enumerate(parts):
            for suffix, frac, cr in (("susp", 1.0 - f, ""), ("nsusp", f, corner)):
                if frac * m > 0.0:
                    pts.append(MassPoint(f"{axle}_{comp}{i + 1}_{suffix}", frac * m,
                                         tuple(float(v) for v in pos), cr, True,
                                         tuple(frac * x for x in ine)))   # type: ignore[arg-type]
        cg = sum(p[0] * np.array(p[1]) for p in parts) / tot
        uns = sum(p[0] * p[2] for p in parts)
        rows.append(SplitRow(axle, comp, 2 * tot, 2 * (tot - uns), 2 * uns, tuple(float(v) for v in cg), rule))

    # ---- 100 % não suspensos, no centro da roda / manga
    wc = P(hs.wheel_center)
    for comp in ("wheel_tire", "brake", "other_unsprung"):
        m = getattr(sm, comp) / 2.0
        if m > 0.0:
            need(comp, "wheel_center")
            emit(comp, m, wc, 1.0, (0.0, 0.0, 0.0), "100 % não suspensa (centro da roda)")
    if sm.upright_hub > 0.0:
        need("upright_hub", "wheel_center", "lca_outer", "uca_outer", "tie_outer")
        cgu = (P(hs.lca_outer) + P(hs.uca_outer) + P(hs.tie_outer) + wc) / 4.0
        emit("upright_hub", sm.upright_hub / 2.0, cgu, 1.0, (0.0, 0.0, 0.0), "100 % não suspensa (manga)")

    # ---- braços em A (duas pernas uniformes; massa ∝ comprimento; CG no meio de cada perna)
    for comp in ("uca", "lca"):
        m = getattr(sm, comp) / 2.0
        if m <= 0.0:
            continue
        need(comp, comp + "_front", comp + "_rear", comp + "_outer")
        lv, out = lever(comp)
        legs = [(P(getattr(hs, comp + "_front")), out), (P(getattr(hs, comp + "_rear")), out)]
        lens = [float(np.linalg.norm(b - a)) for a, b in legs]
        parts = []
        for (a, b), L in zip(legs, lens):
            mid = 0.5 * (a + b)
            parts.append((m * L / sum(lens), mid, lv(mid), _rod_inertia(m * L / sum(lens), a, b)))
        emit_multi(comp, parts, "duas pernas; fração não suspensa = l(CG)/l(rótula externa)")

    # ---- barra de direção: ponta externa na manga (não suspensa), ponta interna na cremalheira (suspensa)
    if sm.tie_rod > 0.0:
        need("tie_rod", "tie_inner", "tie_outer")
        a, b = P(hs.tie_inner), P(hs.tie_outer)
        m = sm.tie_rod / 2.0
        emit("tie_rod", m, 0.5 * (a + b), 0.5, _rod_inertia(m, a, b), "barra bi-articulada: 50 % em cada ponta")

    # ---- mola/amortecedor e push-rod: ponta no braço segue a razão de alavanca do ponto no braço
    arm = hs.pushrod_on if hs.pushrod_on in ("lca", "uca") else "lca"
    if act == "pushrod":
        if sm.pushrod > 0.0:
            need("pushrod", "pushrod_outer", "rocker_pushrod", arm + "_front", arm + "_rear", arm + "_outer")
            lv, _ = lever(arm)
            a, b = P(hs.pushrod_outer), P(hs.rocker_pushrod)
            m = sm.pushrod / 2.0
            emit("pushrod", m, 0.5 * (a + b), 0.5 * lv(a), _rod_inertia(m, a, b),
                 f"50 % na ponta do rocker (suspensa) + 50 % na ponta do braço ({arm.upper()}) x razão de alavanca")
        if sm.rocker > 0.0:
            need("rocker", "rocker_pushrod", "rocker_spring", "rocker_axis_a", "rocker_axis_b")
            cgr = (P(hs.rocker_pushrod) + P(hs.rocker_spring) + 0.5 * (P(hs.rocker_axis_a) + P(hs.rocker_axis_b))) / 3.0
            emit("rocker", sm.rocker / 2.0, cgr, 0.0, (0.0, 0.0, 0.0), "100 % suspenso (articulado no chassi)")
        if sm.spring_damper > 0.0:
            need("spring_damper", "rocker_spring", "spring_chassis")
            a, b = P(hs.rocker_spring), P(hs.spring_chassis)
            m = sm.spring_damper / 2.0
            emit("spring_damper", m, 0.5 * (a + b), 0.0, _rod_inertia(m, a, b),
                 "entre rocker e chassi: 100 % suspenso")
    else:
        if sm.spring_damper > 0.0:
            need("spring_damper", "pushrod_outer", "spring_chassis", arm + "_front", arm + "_rear", arm + "_outer")
            lv, _ = lever(arm)
            a, b = P(hs.pushrod_outer), P(hs.spring_chassis)
            m = sm.spring_damper / 2.0
            emit("spring_damper", m, 0.5 * (a + b), 0.5 * lv(a), _rod_inertia(m, a, b),
                 f"direto: 50 % no chassi (suspensa) + 50 % no braço ({arm.upper()}) x razão de alavanca")
    return pts, rows


# ----------------------------------------------------------------------------- corpo, correções, combustível
def chassis_box(hp: Hardpoints) -> Vec:
    """(comprimento, largura, altura) do volume que contém os pivôs internos das duas suspensões."""
    pts = []
    for hs in (hp.susp_front, hp.susp_rear):
        for n in ("uca_front", "uca_rear", "lca_front", "lca_rear", "tie_inner", "spring_chassis",
                  "rocker_axis_a", "rocker_axis_b", "rocker_pushrod", "rocker_spring"):
            v = getattr(hs, n)
            if _nz(v):
                pts.append(v)
    if not pts:
        raise ValueError("sem hardpoints internos para estimar a caixa do chassi: informe sprung_body.size")
    a = np.array(pts, float)
    return (float(np.ptp(a[:, 0])), float(2.0 * np.abs(a[:, 1]).max()), float(np.ptp(a[:, 2])))


def correction_positions(hp: Hardpoints) -> Dict[str, Vec]:
    """Posições das 4 massas de correção (padrão calculado quando não informadas)."""
    sb, c = hp.sprung_body, hp.correction
    x_f, x_r = hp.susp_front.wheel_center[0], hp.susp_rear.wheel_center[0]
    cx, cz = sb.cg[0], sb.cg[2]
    default = dict(front=(x_f + 0.60, 0.0, cz), rear=(x_r - 0.40, 0.0, cz),
                   driver_side=(cx, +0.35, cz), passenger_side=(cx, -0.35, cz))
    return {n: (getattr(c, n + "_pos") or default[n]) for n in default}


def build_mass_points(hp: Hardpoints) -> Tuple[List[MassPoint], List[SplitRow], Dict[str, object]]:
    """Pontos de massa SEM combustível (modelo simplificado), linhas de resumo e informações auxiliares."""
    pts: List[MassPoint] = []
    rows: List[SplitRow] = []
    for axle, hs, sm, corner in (("diant", hp.susp_front, hp.mass_susp_front, "fl"),
                                 ("tras", hp.susp_rear, hp.mass_susp_rear, "rl")):
        p, r = _susp_mass_points(hs, sm, axle, corner)
        pts += p
        rows += r
    sb = hp.sprung_body
    size = sb.size or chassis_box(hp)
    if sb.inertia is not None:
        ine, ine_src = sb.inertia, "informada"
    else:
        L, W, H = size
        k = sb.mass / 12.0
        ine = (k * (W * W + H * H), k * (L * L + H * H), k * (L * L + W * W))
        ine_src = "caixa homogênea " + ("(size informado)" if sb.size else "(caixa dos pivôs internos)")
    pts.append(MassPoint("massa_suspensa_corpo", sb.mass, sb.cg, "", False, ine))
    pos = correction_positions(hp)
    for n, label in (("front", "correcao_frente"), ("rear", "correcao_tras"),
                     ("driver_side", "correcao_lado_piloto"), ("passenger_side", "correcao_lado_carona")):
        m = getattr(hp.correction, n)
        if m > 0.0:
            pts.append(MassPoint(label, m, pos[n], "", False, (0.0, 0.0, 0.0)))
    info = dict(body_size=size, body_inertia=ine, body_inertia_source=ine_src, correction_pos=pos)
    return pts, rows, info


# ----------------------------------------------------------------------------- propriedades
@dataclass
class MassProps:
    mass: float
    mass_sprung: float
    cg: Tuple[float, float, float]
    ixx: float                      # inércias do conjunto em torno do CG TOTAL [kg m²]
    iyy: float
    izz: float
    ixx_sprung: float               # só massa suspensa, em torno do CG total
    iyy_sprung: float
    m_unsprung: Dict[str, float]
    cg_sprung: Tuple[float, float, float]
    fuel: float = 0.0               # massa de combustível incluída [kg]


class MassModel:
    """Conjunto de massas (sem combustível) + tanque. `props(fuel)` devolve massa, CG e inércias para
    QUALQUER massa de combustível em O(1) (somas pré-calculadas) — usado a cada passo durante a volta."""

    def __init__(self, points: Sequence[MassPoint], fuel_mass: float = 0.0,
                 fuel_pos: Vec = (0.0, 0.0, 0.0), rows: Optional[List[SplitRow]] = None,
                 info: Optional[Dict[str, object]] = None):
        self.points = _expand(points)
        if not self.points:
            raise ValueError("nenhuma massa definida")
        self.fuel_mass0, self.fuel_pos = float(fuel_mass), tuple(float(v) for v in fuel_pos)
        self.rows, self.info = rows or [], info or {}
        self.m_unsprung = {c: sum(p.mass for p in self.points if p.corner == c) for c in CORNERS}
        if min(self.m_unsprung.values()) <= 0:
            raise ValueError(f"defina massa não suspensa (corner) para as 4 rodas: {self.m_unsprung}")
        self._sums = {k: self._acc([p for p in self.points if sel(p)])
                      for k, sel in (("all", lambda p: True), ("s", lambda p: p.corner == ""))}
        if self._sums["s"][0] <= 0.0:
            raise ValueError("a massa suspensa deve ser > 0")

    @staticmethod
    def _acc(sel: Sequence[MassPoint]):
        m = np.array([p.mass for p in sel], float)
        pos = np.array([p.pos for p in sel], float).reshape(-1, 3)
        own = np.array([p.inertia for p in sel], float).reshape(-1, 3)
        return float(m.sum()), (m[:, None] * pos).sum(axis=0), (m[:, None] * pos * pos).sum(axis=0), own.sum(axis=0)

    def all_points(self, fuel: Optional[float] = None) -> List[MassPoint]:
        f = self.fuel_mass0 if fuel is None else fuel
        return self.points + ([MassPoint("combustivel", f, self.fuel_pos)] if f > 0.0 else [])

    def props(self, fuel: Optional[float] = None) -> MassProps:
        f = self.fuel_mass0 if fuel is None else max(float(fuel), 0.0)
        fp = np.array(self.fuel_pos, float)
        m_a, s_a, q_a, o_a = self._sums["all"]
        m_s, s_s, q_s, o_s = self._sums["s"]
        m_a, s_a, q_a = m_a + f, s_a + f * fp, q_a + f * fp * fp          # combustível é massa suspensa
        m_s, s_s, q_s = m_s + f, s_s + f * fp, q_s + f * fp * fp
        cg = s_a / m_a
        c2 = cg * cg

        def tensor(m, q, own, shift):                  # soma m*|p - c|² por eixo, em torno de `cg`
            qq = q - 2.0 * cg * shift + m * c2
            return (qq[1] + qq[2] + own[0], qq[0] + qq[2] + own[1], qq[0] + qq[1] + own[2])

        ix, iy, iz = tensor(m_a, q_a, o_a, s_a)
        ixs, iys, _ = tensor(m_s, q_s, o_s, s_s)
        return MassProps(float(m_a), float(m_s), tuple(float(v) for v in cg), float(ix), float(iy), float(iz),
                         float(ixs), float(iys), dict(self.m_unsprung), tuple(float(v) for v in s_s / m_s), f)


def build_mass_model(hp: Hardpoints) -> MassModel:
    """Modelo simplificado se [sprung_body] existir; senão o formato antigo ([[mass]])."""
    if hp.sprung_body is None:
        if not hp.masses:
            raise ValueError("nenhuma massa definida: use [sprung_body] (+ [mass_susp_*]) ou [[mass]]")
        for m in hp.masses:
            if m.corner not in CORNERS + ("",):
                raise ValueError(f"massa '{m.name}': corner inválido '{m.corner}'")
        return MassModel(hp.masses)
    pts, rows, info = build_mass_points(hp)
    fpos = hp.fuel_tank.position or hp.sprung_body.cg
    return MassModel(pts, hp.fuel_tank.mass, fpos, rows, info)


def expand_masses(hp: Hardpoints) -> List[MassPoint]:
    """Todas as massas (espelhos incluídos, combustível inicial incluído) — para tabelas e conferência."""
    return build_mass_model(hp).all_points()


def mass_properties(hp: Hardpoints, fuel: Optional[float] = None) -> MassProps:
    return build_mass_model(hp).props(fuel)


def mass_report(hp: Hardpoints, fuel: Optional[float] = None) -> str:
    """Relatório legível do modelo de massas (para ajustar as massas de correção)."""
    mm = build_mass_model(hp)
    mp = mm.props(fuel)
    L = []
    if hp.sprung_body is not None:
        L.append("SUSPENSÃO — divisão suspensa / não suspensa (total dos dois lados)")
        L.append(f"  {'eixo':<6}{'componente':<16}{'total':>8}{'suspensa':>10}{'não susp.':>11}   regra")
        for r in mm.rows:
            L.append(f"  {r.axle:<6}{r.component:<16}{r.total:8.3f}{r.sprung:10.3f}{r.unsprung:11.3f}   {r.rule}")
        for ax in ("diant", "tras"):
            rr = [r for r in mm.rows if r.axle == ax]
            L.append(f"  {ax:<6}{'TOTAL':<16}{sum(r.total for r in rr):8.3f}{sum(r.sprung for r in rr):10.3f}"
                     f"{sum(r.unsprung for r in rr):11.3f}")
        b = hp.sprung_body
        L.append("")
        L.append(f"CORPO (massa suspensa sem suspensões, sem combustível): {b.mass:.2f} kg  CG = "
                 f"({b.cg[0]:+.3f}, {b.cg[1]:+.3f}, {b.cg[2]:+.3f}) m")
        sz = mm.info["body_size"]
        ine = mm.info["body_inertia"]
        L.append(f"  inércia própria Ixx/Iyy/Izz = {ine[0]:.2f} / {ine[1]:.2f} / {ine[2]:.2f} kg·m²  "
                 f"[{mm.info['body_inertia_source']}; caixa {sz[0]:.2f} x {sz[1]:.2f} x {sz[2]:.2f} m]")
        L.append("MASSAS DE CORREÇÃO")
        pos = mm.info["correction_pos"]
        for n, nm in (("front", "frente"), ("rear", "trás"), ("driver_side", "lado do piloto (esq.)"),
                      ("passenger_side", "lado do carona (dir.)")):
            p = pos[n]
            L.append(f"  {nm:<24}{getattr(hp.correction, n):7.2f} kg  em ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) m"
                     + ("" if getattr(hp.correction, n + "_pos") else "  [posição padrão]"))
        fp = mm.fuel_pos
        L.append(f"COMBUSTÍVEL no início: {mm.fuel_mass0 if fuel is None else fuel:.2f} kg  em "
                 f"({fp[0]:+.3f}, {fp[1]:+.3f}, {fp[2]:+.3f}) m" + ("" if hp.fuel_tank.position else "  [CG do corpo]"))
        L.append("")
    x_f, x_r = hp.susp_front.wheel_center[0], hp.susp_rear.wheel_center[0]
    wb = x_f - x_r
    L.append("RESULTADO")
    L.append(f"  massa total {mp.mass:.2f} kg | suspensa {mp.mass_sprung:.2f} kg | não suspensa "
             + " / ".join(f"{c.upper()} {mp.m_unsprung[c]:.2f}" for c in CORNERS) + " kg")
    L.append(f"  CG = ({mp.cg[0]:+.4f}, {mp.cg[1]:+.4f}, {mp.cg[2]:.4f}) m | distribuição de peso dianteira "
             f"≈ {100 * (mp.cg[0] - x_r) / wb:.1f} % (entre-eixos {wb:.3f} m)")
    L.append(f"  Ixx = {mp.ixx:.2f} | Iyy = {mp.iyy:.2f} | Izz = {mp.izz:.2f} kg·m²  (em torno do CG total)")
    return "\n".join(L)


# =============================================================================
# Utilidades geométricas
# =============================================================================
def _unit(v):
    return v / np.linalg.norm(v)


def _rot(p, a, b, ang):
    """Gira o ponto p em torno do eixo a->b pelo ângulo ang (Rodrigues)."""
    k = _unit(b - a)
    v = p - a
    c, s = math.cos(ang), math.sin(ang)
    return a + v * c + np.cross(k, v) * s + k * np.dot(k, v) * (1.0 - c)


def _rot_many(p, a, b, angs):
    k = _unit(b - a)
    v = p - a
    c, s = np.cos(angs)[:, None], np.sin(angs)[:, None]
    return a + v * c + np.cross(k, v) * s + k * np.dot(k, v) * (1.0 - c)


def _angle_about(p0, p1, a, b):
    k = _unit(b - a)
    u0 = (p0 - a) - k * np.dot(p0 - a, k)
    u1 = (p1 - a) - k * np.dot(p1 - a, k)
    return math.atan2(np.dot(k, np.cross(u0, u1)), np.dot(u0, u1))


def _trilat(c1, c2, c3, r1, r2, r3, ref):
    """Interseção de 3 esferas; devolve a solução mais próxima de ref (ou None)."""
    ex = c2 - c1
    d = np.linalg.norm(ex)
    ex = ex / d
    t = c3 - c1
    i = np.dot(ex, t)
    ey = t - i * ex
    j = np.linalg.norm(ey)
    ey = ey / j
    ez = np.cross(ex, ey)
    x = (r1 * r1 - r2 * r2 + d * d) / (2 * d)
    y = (r1 * r1 - r3 * r3 + i * i + j * j) / (2 * j) - i / j * x
    z2 = r1 * r1 - x * x - y * y
    if z2 < 0:
        return None
    z = math.sqrt(z2)
    base = c1 + x * ex + y * ey
    p1, p2 = base + z * ez, base - z * ez
    return p1 if np.linalg.norm(p1 - ref) < np.linalg.norm(p2 - ref) else p2


# =============================================================================
# Cinemática de UM canto (lado esquerdo)
# =============================================================================
class CornerKin:
    """Resolve a suspensão esquerda e tabela as curvas em função do curso (tr) e da cremalheira."""

    def __init__(self, hp: SuspensionHP, radius: float, camber_deg: float, toe_in_deg: float,
                 racks: Sequence[float], tr_max: float = 0.060, n_tr: int = 49):
        P = lambda name: np.array(getattr(hp, name), float)
        self.hp, self.R = hp, radius
        self.uf, self.ur, self.ub = P("uca_front"), P("uca_rear"), P("uca_outer")
        self.lf, self.lr, self.lb = P("lca_front"), P("lca_rear"), P("lca_outer")
        self.ti, self.to, self.wc0 = P("tie_inner"), P("tie_outer"), P("wheel_center")
        self.l_u1, self.l_u2 = np.linalg.norm(self.ub - self.uf), np.linalg.norm(self.ub - self.ur)
        self.d_ul = np.linalg.norm(self.ub - self.lb)
        self.d_ut = np.linalg.norm(self.ub - self.to)
        self.d_lt = np.linalg.norm(self.lb - self.to)
        self.l_tr = np.linalg.norm(self.to - self.ti)
        # eixo da roda estático (cambagem SAE -> inclinação gx; toe-in positivo)
        gx, dl = math.radians(-camber_deg), math.radians(-toe_in_deg)
        a0 = np.array([-math.sin(dl) * math.cos(gx), math.cos(dl) * math.cos(gx), math.sin(gx)])
        E0 = self._frame(self.lb, self.ub, self.to)
        self.wc_loc, self.a_loc = E0 @ (self.wc0 - self.lb), E0 @ a0
        self.racks = np.array(racks, float)
        self.steerable = hp.steerable and len(racks) > 1
        self.spring = None
        if hp.actuation == "pushrod":
            self.pr0, self.Q0, self.S0 = P("pushrod_outer"), P("rocker_pushrod"), P("rocker_spring")
            self.ra, self.rb = P("rocker_axis_a"), P("rocker_axis_b")
            self.l_pr = np.linalg.norm(self.pr0 - self.Q0)
        elif hp.actuation == "direct":
            self.sp0 = P("pushrod_outer")
        else:
            raise ValueError(f"actuation inválido: {hp.actuation}")
        self.sc = P("spring_chassis")
        self._build(tr_max, n_tr)

    # ---------------------------------------------------------------- manga
    @staticmethod
    def _frame(lbj, ubj, tro):
        e1 = _unit(ubj - lbj)
        e3 = _unit(np.cross(e1, tro - lbj))
        e2 = np.cross(e3, e1)
        return np.vstack([e1, e2, e3])

    def _pose(self, th, rack, ref_u, ref_t):
        lbj = _rot(self.lb, self.lf, self.lr, th)
        ubj = _trilat(self.uf, self.ur, lbj, self.l_u1, self.l_u2, self.d_ul, ref_u)
        if ubj is None:
            return None
        tri = self.ti + np.array([0.0, rack, 0.0])
        tro = _trilat(ubj, lbj, tri, self.d_ut, self.d_lt, self.l_tr, ref_t)
        if tro is None:
            return None
        E = self._frame(lbj, ubj, tro)
        wc = lbj + E.T @ self.wc_loc
        a = E.T @ self.a_loc
        d = np.array([0.0, 0.0, -1.0]) + a[2] * a                 # "para baixo" no plano da roda
        n = _unit(d)
        cp = wc + self.R * n
        return dict(lbj=lbj, ubj=ubj, tro=tro, wc=wc, a=a, cp=cp,
                    camber=math.asin(max(-1, min(1, a[2]))), steer=math.atan2(-a[0], a[1]))

    def _spring_len(self, th, pose, phi_prev):
        """Comprimento da mola/amortecedor. Retorna (L, phi)."""
        if self.hp.actuation == "direct":
            sp = _rot(self.sp0, self.lf, self.lr, th)
            return float(np.linalg.norm(sp - self.sc)), 0.0
        if self.hp.pushrod_on == "lca":
            pr = _rot(self.pr0, self.lf, self.lr, th)
        else:
            tu = _angle_about(self.ub, pose["ubj"], self.uf, self.ur)
            pr = _rot(self.pr0, self.uf, self.ur, tu)
        phs = np.linspace(phi_prev - 0.15, phi_prev + 0.15, 61)
        f = np.linalg.norm(pr - _rot_many(self.Q0, self.ra, self.rb, phs), axis=1) - self.l_pr
        idx = np.where(f[:-1] * f[1:] <= 0)[0]
        if len(idx) == 0:
            return float("nan"), phi_prev
        k = idx[np.argmin(np.abs(phs[idx] - phi_prev))]
        lo, hi, flo = phs[k], phs[k + 1], f[k]
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            fm = np.linalg.norm(pr - _rot(self.Q0, self.ra, self.rb, mid)) - self.l_pr
            if flo * fm <= 0:
                hi = mid
            else:
                lo, flo = mid, fm
        phi = 0.5 * (lo + hi)
        return float(np.linalg.norm(_rot(self.S0, self.ra, self.rb, phi) - self.sc)), phi

    # ---------------------------------------------------------------- varredura
    def _sweep(self, rack, with_spring, tr_lim):
        rows = []
        dth = 0.004
        for sgn in (1, -1):
            ref_u, ref_t, phi = self.ub, self.to, 0.0
            for k in range(0 if sgn == 1 else 1, 400):
                th = sgn * k * dth
                pose = self._pose(th, rack, ref_u, ref_t)
                if pose is None:
                    break
                ref_u, ref_t = pose["ubj"], pose["tro"]
                L = float("nan")
                if with_spring:
                    L, phi = self._spring_len(th, pose, phi)
                tr = pose["wc"][2] - self.wc0[2]
                rows.append((tr, pose["camber"], pose["steer"], pose["cp"][0], pose["cp"][1], L))
                if abs(tr) > tr_lim:
                    break
        a = np.array(sorted(rows))
        return a

    def _build(self, tr_max, n_tr):
        tr_lim = tr_max * 1.15
        sw = {}
        for r in (self.racks if self.steerable else [0.0]):
            sw[float(r)] = self._sweep(r, abs(r) < 1e-12, tr_lim)
        s0 = sw[0.0] if 0.0 in sw else self._sweep(0.0, True, tr_lim)
        lo = max(a[0, 0] for a in sw.values())
        hi = min(a[-1, 0] for a in sw.values())
        tmax = min(-lo, hi, tr_max)
        if tmax < 0.025:
            raise ValueError(f"suspensão com curso utilizável de apenas {tmax * 1000:.0f} mm: "
                             "verifique os hardpoints (braços/push-rod/rocker em interferência)")
        self.tr = np.linspace(-tmax, tmax, n_tr)
        itp = lambda a, c: np.interp(self.tr, a[:, 0], a[:, c])
        self.cam = np.array([itp(sw[float(r)], 1) for r in (self.racks if self.steerable else [0.0])])
        self.ste = np.array([itp(sw[float(r)], 2) for r in (self.racks if self.steerable else [0.0])])
        j0 = int(np.argmin(np.abs(self.racks))) if self.steerable else 0
        self.xcp, self.ycp = itp(s0, 3), itp(s0, 4)
        L = itp(s0, 5)
        if np.isnan(L).any():
            raise ValueError("mola/rocker sem solução em parte do curso (verifique push-rod e rocker)")
        i0 = n_tr // 2
        self.delta = L[i0] - L                                    # compressão da mola (+ em bump)
        self.mr = np.gradient(self.delta, self.tr)                # razão de movimento
        self.dy = np.gradient(self.ycp, self.tr)                  # d(y_cp)/dq
        self.dx = np.gradient(self.xcp, self.tr)                  # d(x_cp)/dq
        self.j0 = j0
        self.pose0 = self._pose(0.0, 0.0, self.ub, self.to)

    # ---------------------------------------------------------------- resumo estático
    def static(self) -> Dict[str, float]:
        p, i0, j0 = self.pose0, len(self.tr) // 2, self.j0
        k = p["ubj"] - p["lbj"]
        caster = math.degrees(math.atan2(-k[0], k[2]))
        kpi = math.degrees(math.atan2(-k[1], k[2]))
        s = -p["lbj"][2] / k[2]
        gnd = p["lbj"] + s * k
        cp = p["cp"]
        d = np.gradient(self.cam[j0], self.tr)[i0]
        bs = np.gradient(self.ste[j0], self.tr)[i0]
        return dict(
            caster_deg=caster, kpi_deg=kpi, scrub_radius_m=float(cp[1] - gnd[1]),
            mechanical_trail_m=float(gnd[0] - cp[0]), camber_deg=math.degrees(-p["camber"]),
            toe_in_deg=math.degrees(-p["steer"]), motion_ratio=float(self.mr[i0]),
            camber_gain_deg_per_m=math.degrees(d), bump_steer_deg_per_m=math.degrees(bs),
            track_change_mm_per_m=float(self.dy[i0] * 1000.0), roll_center_height_m=float(self.dy[i0] * cp[1]),
            dxcp_dq=float(self.dx[i0]), contact_patch=tuple(float(v) for v in cp),
            wheel_center=tuple(float(v) for v in p["wc"]), travel_range_m=float(self.tr[-1]))


# =============================================================================
# Consulta rápida em tempo de simulação
# =============================================================================
class CornerLookup:
    """Interpola as tabelas de um canto. side = +1 (esquerda) ou -1 (direita, espelho)."""

    def __init__(self, k: CornerKin, side: float):
        self.side = side
        self.t0, self.n = float(k.tr[0]), len(k.tr)
        self.inv = 1.0 / float(k.tr[1] - k.tr[0])
        self.delta, self.mr = k.delta.tolist(), k.mr.tolist()
        self.dy, self.dx = k.dy.tolist(), k.dx.tolist()
        self.slope_end = (float(k.delta[-1] - k.delta[-2]) * self.inv,
                          float(k.delta[1] - k.delta[0]) * self.inv)
        self.cam, self.ste = k.cam.tolist(), k.ste.tolist()
        self.nr = len(k.racks)
        self.r0 = float(k.racks[0])
        self.rinv = 1.0 / float(k.racks[1] - k.racks[0]) if self.nr > 1 else 0.0

    def query(self, tr: float, rack: float):
        """-> (delta, mr, dycp, dxcp, camber_rel, steer)"""
        f = (tr - self.t0) * self.inv
        n1 = self.n - 1
        extra = 0.0
        if f < 0.0:
            extra, f = f / self.inv * self.slope_end[1], 0.0
        elif f > n1:
            extra, f = (f - n1) / self.inv * self.slope_end[0], float(n1)
        i = int(f)
        if i >= n1:
            i = n1 - 1
        t = f - i
        i1 = i + 1
        d = self.delta[i] + t * (self.delta[i1] - self.delta[i]) + extra
        mr = self.mr[i] + t * (self.mr[i1] - self.mr[i])
        dy = self.dy[i] + t * (self.dy[i1] - self.dy[i])
        dx = self.dx[i] + t * (self.dx[i1] - self.dx[i])
        sd = self.side
        if self.nr == 1:
            cam, ste = self.cam[0], self.ste[0]
            c = cam[i] + t * (cam[i1] - cam[i])
            s = ste[i] + t * (ste[i1] - ste[i])
        else:
            g = (sd * rack - self.r0) * self.rinv
            g = 0.0 if g < 0.0 else (self.nr - 1.0 if g > self.nr - 1.0 else g)
            j = int(g)
            if j >= self.nr - 1:
                j = self.nr - 2
            u = g - j
            c0, c1, s0, s1 = self.cam[j], self.cam[j + 1], self.ste[j], self.ste[j + 1]
            ca = c0[i] + t * (c0[i1] - c0[i])
            cb = c1[i] + t * (c1[i1] - c1[i])
            sa = s0[i] + t * (s0[i1] - s0[i])
            sb = s1[i] + t * (s1[i1] - s1[i])
            c = ca + u * (cb - ca)
            s = sa + u * (sb - sa)
        return d, mr, sd * dy, dx, sd * c, sd * s


# =============================================================================
# Geometria completa do veículo
# =============================================================================
@dataclass
class Geometry:
    hp: Hardpoints
    mp: MassProps
    kin_front: CornerKin
    kin_rear: CornerKin
    a: float                        # CG -> eixo dianteiro [m]
    b: float                        # CG -> eixo traseiro [m]
    track_front: float
    track_rear: float
    cg: Tuple[float, float, float]
    xw: Tuple[float, ...]           # posição (x, y) dos pontos de contato relativa ao CG
    yw: Tuple[float, ...]
    front_balance: float            # fração da downforce no eixo dianteiro
    drag_height: float
    mech_trail: float
    lookups: Tuple[CornerLookup, ...]
    rack_grid: np.ndarray
    steer_mean: np.ndarray          # esterço médio das rodas (rad) para cada posição da cremalheira
    rack_per_rev: float
    rack_limit: float
    mass_model: Optional[MassModel] = None          # massas (para recalcular CG/inércia com o combustível)
    cp_front: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # pontos de contato estáticos (esq.)
    cp_rear: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def rack_from_steer(self, steer: float) -> float:
        """Posição da cremalheira que produz o esterço médio (rad) pedido (curso estático)."""
        return float(np.interp(steer, self.steer_mean, self.rack_grid))


def build_geometry(hp: Hardpoints, radius_front: float, radius_rear: float,
                   camber_front: float, toe_front: float, camber_rear: float,
                   toe_rear: float) -> Geometry:
    model = build_mass_model(hp)
    mp = model.props()                                          # tanque cheio
    rl = hp.steering.rack_limit
    racks = np.linspace(-rl, rl, 9)
    kf = CornerKin(hp.susp_front, radius_front, camber_front, toe_front, racks)
    kr = CornerKin(hp.susp_rear, radius_rear, camber_rear, toe_rear, [0.0])
    sf, sr = kf.static(), kr.static()
    cg = np.array(mp.cg)
    cpf, cpr = np.array(sf["contact_patch"]), np.array(sr["contact_patch"])
    a = float(cpf[0] - cg[0])
    b = float(cg[0] - cpr[0])
    if a <= 0 or b <= 0:
        raise ValueError(f"CG fora do entre-eixos (a={a:.3f}, b={b:.3f}): verifique x das massas/rodas")
    t_f, t_r = 2 * float(cpf[1]), 2 * float(cpr[1])
    xw = (a, a, -b, -b)
    yw = (cpf[1] - cg[1], -cpf[1] - cg[1], cpr[1] - cg[1], -cpr[1] - cg[1])
    xc = hp.body.aero_center[0]
    fb = min(max((xc - cpr[0]) / (cpf[0] - cpr[0]), 0.0), 1.0)
    # esterço médio vs cremalheira (curso estático): delta_R(r) = -delta_L(-r)
    j0 = kf.j0
    i0 = len(kf.tr) // 2
    dl = kf.ste[:, i0]                                          # esquerda, para cada rack
    dr = -dl[::-1]                                              # direita (espelho)
    mean = 0.5 * (dl + dr)
    order = np.argsort(mean)
    lookups = (CornerLookup(kf, 1.0), CornerLookup(kf, -1.0),
               CornerLookup(kr, 1.0), CornerLookup(kr, -1.0))
    return Geometry(hp, mp, kf, kr, a, b, t_f, t_r, tuple(cg), xw, yw, fb, hp.body.drag_height,
                    sf["mechanical_trail_m"], lookups, racks[order], mean[order],
                    hp.steering.rack_travel_per_rev, rl, model,
                    tuple(float(v) for v in cpf), tuple(float(v) for v in cpr))


def kinematic_summary(geo: Geometry) -> List[Tuple[str, float, str]]:
    """Resumo estático da geometria (hardpoints -> parâmetros de projeto)."""
    mp = geo.mp
    rows: List[Tuple[str, float, str]] = [
        ("massa_total", mp.mass, "kg"), ("massa_suspensa", mp.mass_sprung, "kg"),
        ("massa_nao_suspensa_total", sum(mp.m_unsprung.values()), "kg"),
        ("massa_combustivel_inicial", mp.fuel, "kg"),
        ("cg_x_a_partir_do_eixo_dianteiro", geo.cg[0], "m"), ("cg_y", geo.cg[1], "m"),
        ("cg_altura", geo.cg[2], "m"), ("distancia_cg_eixo_dianteiro_a", geo.a, "m"),
        ("distancia_cg_eixo_traseiro_b", geo.b, "m"), ("entre_eixos", geo.a + geo.b, "m"),
        ("distribuicao_peso_dianteira", 100 * geo.b / (geo.a + geo.b), "%"),
        ("bitola_dianteira", geo.track_front, "m"), ("bitola_traseira", geo.track_rear, "m"),
        ("inercia_roll_Ixx_total", mp.ixx, "kg.m2"), ("inercia_pitch_Iyy_total", mp.iyy, "kg.m2"),
        ("inercia_guinada_Izz_total", mp.izz, "kg.m2"),
        ("inercia_roll_massa_suspensa", mp.ixx_sprung, "kg.m2"),
        ("inercia_pitch_massa_suspensa", mp.iyy_sprung, "kg.m2"),
        ("balanco_aero_dianteiro", 100 * geo.front_balance, "%"),
    ]
    for tag, k in (("diant", geo.kin_front), ("tras", geo.kin_rear)):
        s = k.static()
        names = {
            "caster_deg": ("caster", "deg"), "kpi_deg": ("KPI", "deg"),
            "scrub_radius_m": ("raio_de_scrub", "m"), "mechanical_trail_m": ("trail_mecanico", "m"),
            "camber_deg": ("cambagem_estatica_SAE", "deg"), "toe_in_deg": ("toe_in_estatico", "deg"),
            "motion_ratio": ("razao_de_movimento_mola", "-"),
            "camber_gain_deg_per_m": ("ganho_cambagem_negativa_em_compressao", "deg/m"),
            "bump_steer_deg_per_m": ("bump_steer_toe_out_em_compressao", "deg/m"),
            "track_change_mm_per_m": ("variacao_de_bitola_por_curso", "mm/m"),
            "roll_center_height_m": ("altura_centro_de_rolagem", "m"),
            "dxcp_dq": ("d_xcp_dq", "-")}
        for key, (nm, un) in names.items():
            rows.append((f"{nm}_{tag}", s[key], un))
    # anti-dive / anti-squat (%): fração da transferência longitudinal pelas barras
    h, L = geo.cg[2], geo.a + geo.b
    rows.append(("anti_dive_dianteiro", 100 * geo.kin_front.static()["dxcp_dq"] * L / h, "%"))
    rows.append(("anti_squat_traseiro", -100 * geo.kin_rear.static()["dxcp_dq"] * L / h, "%"))
    # direção
    i = int(np.argmin(np.abs(geo.rack_grid - 0.5 * geo.rack_limit)))
    r = geo.rack_grid[i]
    dm = geo.steer_mean[i]
    if abs(dm) > 1e-4:
        kf = geo.kin_front
        i0 = len(kf.tr) // 2
        j = int(np.argmin(np.abs(kf.racks - r)))
        dl = kf.ste[j, i0]
        dr = -kf.ste[len(kf.racks) - 1 - j, i0]
        inner, outer = (dl, dr) if dm > 0 else (dr, dl)
        R = L / math.tan(abs(dm))
        ideal = math.atan(L / (R - geo.track_front / 2)) - math.atan(L / (R + geo.track_front / 2))
        rows.append(("ganho_de_esterço_medio", math.degrees(dm) / (r * 1000), "deg/mm"))
        rows.append(("ackermann_percentual", 100 * (abs(inner) - abs(outer)) / ideal, "%"))
        rows.append(("relacao_de_direcao_volante_roda", 360 * 0 + (r / geo.rack_per_rev * 360)
                     / math.degrees(abs(dm)), "-"))
    return rows


def main(argv=None) -> int:
    """python hardpoints.py meus_hardpoints.toml [--fuel kg]  ->  relatório do modelo de massas."""
    import argparse
    ap = argparse.ArgumentParser(description="Relatório do modelo de massas (divisão suspensa/não suspensa, CG, inércias)")
    ap.add_argument("hardpoints", help="arquivo de hardpoints (.toml)")
    ap.add_argument("--fuel", type=float, default=None, help="massa de combustível a considerar [kg] (padrão: a do arquivo)")
    a = ap.parse_args(argv)
    hp = load_hardpoints(a.hardpoints)
    print(mass_report(hp, a.fuel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
