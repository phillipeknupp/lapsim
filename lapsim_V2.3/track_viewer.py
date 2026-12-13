#!/usr/bin/env python3
"""
track_viewer.py — visualização interativa do circuito a partir do CSV da pista.

Dois modos (escolhidos ao executar):
    --mode 2d   mapa 2D (vista de topo) com checkboxes de mapa de calor e da largada
    --mode 3d   renderização 3D da pista com ELEVAÇÃO e LARGURA (gire/zoom com o mouse)
Sem --mode, o programa pergunta qual usar.

Checkboxes (os mapas de calor são exclusivos entre si; desmarcando todos a pista fica cinza):
    Elevação | Velocidade teórica | Força de frenagem teórica     +     Largada | Racing line teórica

Racing line teórica (racing_line.py): linha de curvatura mínima com compromisso de comprimento,
restrita à largura da pista menos a largura do carro; o compromisso é escolhido pelo menor tempo de
volta teórico. Ela é colorida pelo mesmo mapa de calor (com os valores calculados NA racing line) e
tem sua própria caixa de informações (desvio da linha central, distância à borda, raio).

Ao passar o cursor sobre a pista (ou sobre a racing line) aparece uma caixa com: coordenadas X/Y/Z
em relação à origem, distância da origem (ao longo da pista e em linha reta), elevação (e greide/
largura) e o dado do mapa de calor selecionado.

A velocidade/frenagem teóricas vêm do perfil de velocidade quase-estacionário do simulador
(lapsim.py + --vehicle + --hardpoints, informados na linha de comando):
    força de frenagem = -(m a + arrasto + m g sen(greide)),  a = v dv/ds, só onde > 0.

SAÍDAS — tudo o que o viewer gera vai para a pasta de saída (padrão: output/, mude com --out):
    viewer_<pista>_<modo>.png            imagem da janela (gravada a cada execução; --save NOME muda o nome)
    viewer_<pista>_linha_central.csv     linha central: distância, X/Y/Z, largura, raio, greide, velocidade/frenagem teóricas
    viewer_<pista>_racing_line.csv       racing line teórica (formato da pista + desvio, raio, velocidade, frenagem)
    viewer_<pista>_resumo.txt            resumo: pista, veículo, velocidade máxima teórica, racing line, backend, arquivos
    Nomes simples em --save/--export-rl caem em --out; caminhos com pasta (ou absolutos) são respeitados.
    --no-export desliga as gravações automáticas (CSV/TXT/PNG) — exceto a imagem quando não há janela.
    O botão "salvar" da janela também abre em --out.

BACKEND (janela): o programa tenta, em ordem, Qt (PyQt6/PyQt5/PySide), Tk, GTK e Wx. Sem nenhum deles (ou sem
display gráfico: SSH/servidor), usa o navegador (backend WebAgg, requer `pip install tornado`); sem isso, grava a
imagem e explica como instalar. Force com --backend {auto,qt,tk,gtk,wx,web,agg}; em servidor use
`--backend web --host 0.0.0.0` e abra http://<ip-do-servidor>:8988 em outro computador.

Os arquivos são SEMPRE informados na linha de comando: --track (obrigatório) e, para o perfil teórico de
velocidade/frenagem, --vehicle e --hardpoints (ou --no-sim). Saída padrão: output/track_viewer/.

Exemplos
    python track_viewer.py --mode 2d --track minha_pista.csv --no-sim
    python track_viewer.py --mode 3d --track minha_pista.csv --vehicle vehicle_config.toml --hardpoints meus_hardpoints.toml --width 4 --z-exag 8
    python track_viewer.py --mode 3d --track minha_pista.csv --vehicle ... --hardpoints ... --backend web   # 3D no navegador
    python track_viewer.py --mode 2d --track minha_pista.csv --vehicle ... --hardpoints ... --select velocidade --save pista.png --hover-at 300
    python track_viewer.py --mode 3d --track minha_pista.csv --no-sim --width 5 --car-width 1.5 --out resultados
    python track_viewer.py --mode 2d --track minha_pista.csv --no-sim --no-rl                        # sem racing line
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from racing_line import RacingLine, compute_racing_line  # noqa: E402
from track import Track  # noqa: E402

G = 9.80665
M: Optional[SimpleNamespace] = None          # matplotlib (carregado após escolher o backend)


_NON_INTERACTIVE = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template", "module://matplotlib_inline.backend_inline"}
_GUI_ORDER = {"darwin": ("MacOSX", "QtAgg", "TkAgg", "GTK4Agg", "GTK3Agg", "WxAgg"),
              "win32": ("QtAgg", "TkAgg", "WxAgg"),
              "linux": ("QtAgg", "TkAgg", "GTK4Agg", "GTK3Agg", "WxAgg")}
_BACKEND_CHOICES = {"qt": ("QtAgg",), "tk": ("TkAgg",), "gtk": ("GTK4Agg", "GTK3Agg"), "wx": ("WxAgg",),
                    "web": ("webagg",), "agg": ("Agg",)}
INSTALL_HELP = """  Para abrir a janela do viewer instale UMA das opções:
    1) Tk (mais simples no Ubuntu/Debian):   sudo apt install python3-tk
    2) Qt (qualquer sistema):                pip install PyQt6      (Ubuntu 22.04+: sudo apt install libxcb-cursor0)
    3) No navegador (também em servidor/SSH): pip install tornado
         python track_viewer.py --mode 3d --backend web            -> abre http://127.0.0.1:8988
         python track_viewer.py --mode 3d --backend web --host 0.0.0.0   -> acessível por outro PC da rede"""


def _has_display() -> bool:
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def _is_interactive(name: str) -> bool:
    return name.lower() not in _NON_INTERACTIVE


def _try_backend(plt, name: str) -> Optional[str]:
    """Tenta ativar o backend; devolve None se OK ou o motivo da falha."""
    try:
        plt.switch_backend(name)
        return None
    except Exception as exc:                                              # noqa: BLE001
        return f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"


def _load_matplotlib(headless: bool, backend: str = "auto", host: Optional[str] = None,
                     port: Optional[int] = None, out_dir: Optional[Path] = None) -> None:
    """Importa o matplotlib escolhendo o backend: janela (Qt/Tk/GTK/Wx) -> navegador (WebAgg) -> Agg.

    M.backend = nome do backend ativo; M.interactive = abre janela/navegador; M.backend_log = diagnóstico."""
    global M
    import matplotlib
    log: List[str] = []
    if headless or backend == "agg":
        matplotlib.use("Agg")
    elif os.environ.get("MPLBACKEND") and backend == "auto":
        log.append(f"usando MPLBACKEND={os.environ['MPLBACKEND']}")
    if host:
        matplotlib.rcParams["webagg.address"] = host
    if port:
        matplotlib.rcParams["webagg.port"] = int(port)
    if out_dir is not None:
        matplotlib.rcParams["savefig.directory"] = str(out_dir)        # botão/tecla "salvar" abre em output/
    import matplotlib.pyplot as plt
    if not headless and backend != "agg":
        if backend == "auto" and not os.environ.get("MPLBACKEND"):
            tried: List[str] = []
            if _has_display():
                for name in _GUI_ORDER.get(sys.platform if sys.platform in _GUI_ORDER else "linux"):
                    why = _try_backend(plt, name)
                    if why is None:
                        log.append(f"janela: {name}")
                        break
                    tried.append(f"{name} ({why})")
            else:
                log.append("sem display gráfico (DISPLAY/WAYLAND_DISPLAY vazios: SSH/servidor?)")
            if not _is_interactive(plt.get_backend()):
                why = _try_backend(plt, "webagg")
                if why is None:
                    log.append("navegador: WebAgg")
                else:
                    log += [f"janela indisponível: {t}" for t in tried[:4]] + [f"WebAgg indisponível: {why}"]
                    _try_backend(plt, "Agg")
        elif backend != "auto":
            ok = False
            for name in _BACKEND_CHOICES[backend]:
                why = _try_backend(plt, name)
                if why is None:
                    log.append(f"backend {name} (--backend {backend})")
                    ok = True
                    break
                log.append(f"{name} indisponível: {why}")
            if not ok:
                _try_backend(plt, "Agg")
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.transforms import IdentityTransform
    from matplotlib.widgets import CheckButtons
    from mpl_toolkits.mplot3d import Axes3D, proj3d  # noqa: F401
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from matplotlib import cm
    name = matplotlib.get_backend()
    M = SimpleNamespace(plt=plt, LineCollection=LineCollection, Normalize=Normalize, Line2D=Line2D,
                        IdentityTransform=IdentityTransform, CheckButtons=CheckButtons,
                        proj3d=proj3d, Poly3DCollection=Poly3DCollection, Line3DCollection=Line3DCollection, cm=cm,
                        backend=name, interactive=_is_interactive(name), backend_log=log)


# =============================================================================
# Camadas de dados (mapas de calor)
# =============================================================================
@dataclass
class Layer:
    key: str
    label: str
    values: Optional[np.ndarray]                  # um valor por ponto da linha central
    unit: str
    cmap: str
    text: Optional[Callable[[int], str]] = None   # texto do tooltip (índice -> linha)
    note: str = ""
    decel_g: Optional[np.ndarray] = None          # (só frenagem) desaceleração [g] p/ exportação

    @property
    def available(self) -> bool:
        return self.values is not None


@dataclass
class Sim:
    car: object
    env: object
    profile: object
    profile_fn: Callable


def build_sim(track: Track, args) -> Optional[Sim]:
    """Veículo + envelope + perfil de velocidade teórico da linha central (ou None)."""
    if args.no_sim:
        return None
    try:
        from lapsim import Envelope, build_speed_profile
        from sevendof_core import SevenDofVehicle, load_vehicle_params
        car = SevenDofVehicle(load_vehicle_params(args.vehicle, args.hardpoints))
        env = Envelope(car, grip_factor=args.grip)
        prof = build_speed_profile(track, env, standing_start=args.standing_start)
        return Sim(car, env, prof, build_speed_profile)
    except Exception as exc:                                             # noqa: BLE001
        print(f"[aviso] velocidade/frenagem teóricas indisponíveis: {type(exc).__name__}: {exc}")
        return None


def theory_arrays(trk: Track, sim: Sim, prof, standing: bool):
    """(velocidade [km/h], força de frenagem [N], desaceleração [g]) ao longo de uma pista/linha."""
    v = np.asarray(prof.v, float)
    ds = trk.ds
    if trk.closed and not standing:
        dv = (np.roll(v, -1) - np.roll(v, 1)) / (2 * ds)
    else:
        dv = np.gradient(v, ds)
    a = v * dv                                                           # dv/dt ao longo da referência
    drag = np.array([sim.env.drag(x) for x in v])
    m = sim.car.mass
    f_brake = np.clip(-(m * a + drag + m * G * np.sin(trk.grade)), 0.0, None)
    return v * 3.6, f_brake, np.clip(-a / G, 0.0, None)


def make_layers(trk: Track, arrays, suffix: str = "", note: str = "") -> Dict[str, Layer]:
    z = trk.z
    layers: Dict[str, Layer] = {"elevacao": Layer(
        "elevacao", "Elevação", z, "m", "terrain", lambda i: f"Elevação{suffix}: {z[i]:.2f} m")}
    if arrays is not None:
        speed, brake, dec = arrays
        layers["velocidade"] = Layer(
            "velocidade", "Velocidade teórica", speed, "km/h", "turbo",
            lambda i: f"Velocidade teórica{suffix}: {speed[i]:.1f} km/h ({speed[i] / 3.6:.1f} m/s)")
        layers["frenagem"] = Layer(
            "frenagem", "Força de frenagem teórica", brake, "N", "YlOrRd",
            lambda i: (f"Força de frenagem teórica{suffix}: {brake[i]:.0f} N ({dec[i]:.2f} g)"
                       if brake[i] > 1.0 else f"Força de frenagem teórica{suffix}: 0 N (sem frenagem)"),
            decel_g=dec)
    for key, label in (("velocidade", "Velocidade teórica"), ("frenagem", "Força de frenagem teórica")):
        if key not in layers:
            layers[key] = Layer(key, label, None, "", "viridis", note=note or "desativado (--no-sim)")
    return layers


def build_layers(track: Track, args, sim: Optional[Sim]) -> Dict[str, Layer]:
    arrays = theory_arrays(track, sim, sim.profile, args.standing_start) if sim else None
    return make_layers(track, arrays, note="" if sim else "simulador indisponível")


@dataclass
class RLData:
    line: RacingLine
    layers: Dict[str, Layer]
    offset: np.ndarray          # desvio da linha central [m] (+ esquerda)
    edge: np.ndarray            # distância do eixo da linha até a borda da pista [m]
    radius: np.ndarray          # raio de curvatura [m]


def build_rl(track: Track, args, sim: Optional[Sim], width_default: float) -> Optional[RLData]:
    if args.no_rl:
        return None
    car_w = args.car_width
    if car_w is None:
        g = sim.car.geo if sim else None
        car_w = (max(g.track_front, g.track_rear) + 0.20) if g else 1.4          # bitola + largura do pneu
    ev = None
    weights = (0.0,)
    if sim:
        ev = lambda t: sim.profile_fn(t, sim.env, standing_start=args.standing_start).t_total
        weights = (args.rl_weight,) if args.rl_weight is not None else (0.0, 2e-4, 1e-3, 5e-3, 2e-2)
    elif args.rl_weight is not None:
        weights = (args.rl_weight,)
    line = compute_racing_line(track, car_width=car_w, default_width=width_default, weights=weights,
                               evaluate=ev, verbose=False)
    rt = line.track
    s_c, off = line.project_onto(track)
    wc = track.width if track.width is not None else np.full_like(track.s, np.nan)
    wc = np.where(np.isfinite(wc), wc, width_default)
    w_at = (np.interp(s_c % track.length, track.s, wc, period=track.length) if track.closed
            else np.interp(s_c, track.s, wc))
    arrays = None
    if sim:
        prof = sim.profile_fn(rt, sim.env, standing_start=args.standing_start)
        arrays = theory_arrays(rt, sim, prof, args.standing_start)
    layers = make_layers(rt, arrays, suffix=" (racing line)", note="simulador indisponível")
    radius = 1.0 / np.maximum(np.abs(rt.kappa), 1e-5)
    return RLData(line, layers, off, 0.5 * w_at - np.abs(off), radius)


# =============================================================================
# Caixa de informações (tooltip) com blit
# =============================================================================
class Overlay:
    def __init__(self, fig):
        self.fig, self.canvas = fig, fig.canvas
        self.marker = M.Line2D([0], [0], marker="o", ms=11, mfc="none", mec="black", mew=2.2, ls="",
                               transform=M.IdentityTransform(), animated=True, visible=False, zorder=99)
        fig.add_artist(self.marker)
        self.text = fig.text(0, 0, "", transform=M.IdentityTransform(), family="monospace", fontsize=9,
                             ha="left", va="bottom", multialignment="left", animated=True, visible=False,
                             zorder=100,
                             bbox=dict(boxstyle="round,pad=0.5", fc="#fffde7", ec="0.25", alpha=0.97))
        self.bg = None
        self.canvas.mpl_connect("draw_event", self._on_draw)

    def _on_draw(self, _ev=None):
        self.bg = self.canvas.copy_from_bbox(self.fig.bbox)
        self._draw_animated()

    def _draw_animated(self):
        if self.marker.get_visible():
            self.fig.draw_artist(self.marker)
        if self.text.get_visible():
            self.fig.draw_artist(self.text)

    def refresh(self):
        if self.bg is None or not getattr(self.canvas, "supports_blit", False):
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self.bg)
        self._draw_animated()
        self.canvas.blit(self.fig.bbox)

    def show(self, x, y, msg, px, py):
        w, h = self.fig.canvas.get_width_height()
        right = x > 0.55 * w
        top = y > 0.60 * h
        self.text.set_ha("right" if right else "left")
        self.text.set_va("top" if top else "bottom")
        self.text.set_position((x + (-18 if right else 18), y + (-18 if top else 18)))
        self.text.set_text(msg)
        self.text.set_visible(True)
        self.marker.set_data([px], [py])
        self.marker.set_visible(True)
        self.refresh()

    def hide(self):
        if self.text.get_visible() or self.marker.get_visible():
            self.text.set_visible(False)
            self.marker.set_visible(False)
            self.refresh()

    def freeze(self):
        """Torna os artistas estáticos (para salvar imagem com o tooltip visível)."""
        self.text.set_animated(False)
        self.marker.set_animated(False)


# =============================================================================
# Visualizador
# =============================================================================
class Viewer:
    HEAT = ("elevacao", "velocidade", "frenagem")
    LIGHT = np.array([0.88, 0.88, 0.90, 1.0])

    def __init__(self, track: Track, layers: Dict[str, Layer], mode: str, width_default: float,
                 origin: str, zexag: float, show_start: bool, initial: Optional[str], name: str,
                 rl: Optional[RLData] = None, show_rl: bool = True):
        self.t, self.layers, self.mode, self.name = track, layers, mode, name
        n = len(track.s)
        o = (track.x[0], track.y[0], track.z[0]) if origin == "start" else (0.0, 0.0, 0.0)
        self.origin_txt = "1º ponto do CSV (largada)" if origin == "start" else "(0, 0, 0) do CSV"
        self.X, self.Y, self.Z = track.x - o[0], track.y - o[1], track.z - o[2]
        w = track.width if track.width is not None else np.full(n, np.nan)
        self.w_from_csv = bool(np.isfinite(w).any())
        self.W = np.where(np.isfinite(w), w, width_default)
        self.n, self.closed = n, track.closed
        self.m = n if self.closed else n - 1
        self.i0 = np.arange(self.m)
        self.i1 = (self.i0 + 1) % n
        self.nx, self.ny = -np.sin(track.psi), np.cos(track.psi)
        # --- racing line
        self.rl = rl
        self.show_rl = bool(show_rl and rl is not None)
        if rl is not None:
            rt = rl.line.track
            self.XR, self.YR, self.ZR = rt.x - o[0], rt.y - o[1], rt.z - o[2]
            self.nr = len(rt.s)
            self.mr = self.nr if rt.closed else self.nr - 1
            self.r0 = np.arange(self.mr)
            self.r1 = (self.r0 + 1) % self.nr
        self.sel: Optional[str] = initial if initial in self.HEAT and layers[initial].available else None
        self.show_start = show_start
        self.zexag_req = zexag
        self._busy = False
        self.thr = 12.0 if mode == "2d" else 16.0
        self._build()

    # ---------------------------------------------------------------- construção
    def _build(self):
        plt = M.plt
        self.fig = plt.figure(figsize=(13.5, 8.2))
        try:
            self.fig.canvas.manager.set_window_title(f"Circuito — {self.name} ({self.mode.upper()})")
        except Exception:                                                # noqa: BLE001
            pass
        (self._build_2d if self.mode == "2d" else self._build_3d)()
        self.cax = self.fig.add_axes([0.925, 0.12, 0.016, 0.74])
        self._build_widgets()
        self.overlay = Overlay(self.fig)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_move)
        self.fig.canvas.mpl_connect("axes_leave_event", lambda e: self.overlay.hide())
        self._apply()

    def _segment_values(self, v: np.ndarray, i0=None, i1=None) -> np.ndarray:
        i0 = self.i0 if i0 is None else i0
        i1 = self.i1 if i1 is None else i1
        return 0.5 * (v[i0] + v[i1])

    def _start_geometry(self):
        t, w0 = self.t, self.W[0]
        half = max(1.6 * w0, 9.0) / 2
        return t, np.array([self.X[0], self.Y[0]]), half

    def _build_2d(self):
        ax = self.ax = self.fig.add_axes([0.27, 0.08, 0.62, 0.84])
        pts = np.column_stack([self.X, self.Y])
        segs = np.stack([pts[self.i0], pts[self.i1]], axis=1)
        self.border = M.LineCollection(segs, colors="black", linewidths=10, capstyle="round", zorder=2)
        self.coll = M.LineCollection(segs, linewidths=6.5, capstyle="round", zorder=3)
        ax.add_collection(self.border)
        ax.add_collection(self.coll)
        if self.rl is not None:
            pr = np.column_stack([self.XR, self.YR])
            sr = np.stack([pr[self.r0], pr[self.r1]], axis=1)
            self.rl_border = M.LineCollection(sr, colors="black", linewidths=4.6, capstyle="round", zorder=4)
            self.rl_coll = M.LineCollection(sr, linewidths=2.6, capstyle="round", zorder=5)
            ax.add_collection(self.rl_border)
            ax.add_collection(self.rl_coll)
        pad = 0.05 * max(np.ptp(self.X), np.ptp(self.Y))
        ax.update_datalim([(self.X.min() - pad, self.Y.min() - pad), (self.X.max() + pad, self.Y.max() + pad)])
        ax.autoscale_view(tight=True)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("X em relação à origem [m]")
        ax.set_ylabel("Y em relação à origem [m]")
        ax.grid(alpha=0.3)
        ax.plot([0], [0], marker="+", color="gray", ms=10, zorder=1)           # origem
        # --- largada
        t, p0, half = self._start_geometry()
        tv, nv = np.array([math.cos(t.psi[0]), math.sin(t.psi[0])]), np.array([self.nx[0], self.ny[0]])
        a, b = p0 + nv * half, p0 - nv * half
        l1, = ax.plot([a[0], b[0]], [a[1], b[1]], color="black", lw=5, solid_capstyle="butt", zorder=8)
        l2, = ax.plot([a[0], b[0]], [a[1], b[1]], color="white", lw=2.5, ls=(0, (2.5, 2.5)), zorder=9)
        arr = ax.annotate("", xy=p0 + tv * 22, xytext=p0, zorder=9,
                          arrowprops=dict(arrowstyle="-|>", color="black", lw=2.5, mutation_scale=18))
        lab = ax.annotate("LARGADA", xy=p0, xytext=(-62, 26), textcoords="offset points", fontsize=10,
                          weight="bold", zorder=10, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black"),
                          arrowprops=dict(arrowstyle="-", color="black"))
        self.start_artists = [l1, l2, arr, lab]

    def _build_3d(self):
        ax = self.ax = self.fig.add_axes([0.19, 0.02, 0.66, 0.90], projection="3d")
        ax.computed_zorder = False                                         # usa o zorder de cada artista
        hw = 0.5 * self.W
        L = np.column_stack([self.X + self.nx * hw, self.Y + self.ny * hw, self.Z])
        R = np.column_stack([self.X - self.nx * hw, self.Y - self.ny * hw, self.Z])
        verts = np.stack([L[self.i0], R[self.i0], R[self.i1], L[self.i1]], axis=1)
        self.coll = M.Poly3DCollection(verts, linewidths=0.4, zorder=1)
        ax.add_collection3d(self.coll)
        for E in (L, R):                                                   # bordas da pista
            e = np.vstack([E, E[:1]]) if self.closed else E
            ax.plot(e[:, 0], e[:, 1], e[:, 2], color="0.15", lw=0.9, zorder=2)
        xr, yr, zr = np.ptp(self.X) + 2 * hw.max(), np.ptp(self.Y) + 2 * hw.max(), max(np.ptp(self.Z), 1e-3)
        exag = self.zexag_req if self.zexag_req > 0 else float(np.clip(0.18 * max(xr, yr) / zr, 1.0, 30.0))
        self.zexag = exag
        zpad = 0.25 * zr
        if self.rl is not None:                                            # racing line um pouco acima
            lift = 0.012 * zr + 0.04
            pr = np.column_stack([self.XR, self.YR, self.ZR + lift])
            sr = np.stack([pr[self.r0], pr[self.r1]], axis=1)
            self.rl_border = M.Line3DCollection(sr, colors="black", linewidths=4.6, zorder=5)
            self.rl_coll = M.Line3DCollection(sr, linewidths=2.6, zorder=6)
            ax.add_collection3d(self.rl_border)
            ax.add_collection3d(self.rl_coll)
        ax.set_xlim(self.X.min() - hw.max(), self.X.max() + hw.max())
        ax.set_ylim(self.Y.min() - hw.max(), self.Y.max() + hw.max())
        ax.set_zlim(self.Z.min() - zpad, self.Z.max() + zpad)
        ax.set_box_aspect((xr, yr, (zr + 2 * zpad) * exag), zoom=1.0)
        shadow = self.Z.min() - zpad                                         # sombra da pista no "chão"
        ax.plot(self.X, self.Y, np.full(self.n, shadow), color="0.7", lw=1.0, zorder=0)
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_zlabel(f"Z rel. à origem [m] (×{exag:.1f})")
        ax.view_init(elev=38, azim=-62)
        # --- largada
        t, p2, half = self._start_geometry()
        p0 = np.array([p2[0], p2[1], self.Z[0] + 0.05 * zr])
        tv, nv = np.array([math.cos(t.psi[0]), math.sin(t.psi[0]), 0.0]), np.array([self.nx[0], self.ny[0], 0.0])
        a, b = p0 + nv * half, p0 - nv * half
        l1, = ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color="black", lw=5, zorder=8)
        l2, = ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color="white", lw=2.5, ls=(0, (2.5, 2.5)), zorder=9)
        qv = tv * 22
        arr = ax.quiver(p0[0], p0[1], p0[2], qv[0], qv[1], qv[2], color="black", linewidth=2.5,
                        arrow_length_ratio=0.35)
        lab = ax.text(p0[0], p0[1], p0[2] + 0.12 * zr + 2.0, "LARGADA", fontsize=10, weight="bold",
                      ha="center", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black"))
        self.start_artists = [l1, l2, arr, lab]

    def _layer_labels(self):
        return [self.layers[k].label + ("" if self.layers[k].available else " (indisponível)")
                for k in self.HEAT]

    def _build_widgets(self):
        fig = self.fig
        fig.text(0.025, 0.805, "Mapa de calor", weight="bold", fontsize=11)
        ax_h = fig.add_axes([0.02, 0.60, 0.19, 0.20], frameon=False)
        self.chk_heat = M.CheckButtons(ax_h, self._layer_labels(), [k == self.sel for k in self.HEAT])
        self.chk_heat.on_clicked(self._on_heat)
        fig.text(0.025, 0.545, "Camadas", weight="bold", fontsize=11)
        ax_s = fig.add_axes([0.02, 0.44, 0.19, 0.10], frameon=False)
        self.lay_labels = ["Largada", "Racing line teórica" + ("" if self.rl is not None else " (indisponível)")]
        self.chk_start = M.CheckButtons(ax_s, self.lay_labels, [self.show_start, self.show_rl])
        self.chk_start.on_clicked(self._on_layers)
        info = (f"Origem: {self.origin_txt}\nPista: {self.t.length:.0f} m, "
                f"{'fechada' if self.closed else 'aberta'}\nLargura: "
                f"{'do CSV' if self.w_from_csv else f'{self.W[0]:.1f} m (fixa)'}")
        if self.rl is not None:
            ln = self.rl.line
            info += (f"\n\nRacing line (λ={ln.weight:g}):\n  comprimento {ln.length:.0f} m"
                     f"\n  largura do carro {ln.margin:.2f} m")
            if ln.lap_time is not None and ln.ref_time is not None:
                info += (f"\n  tempo teórico {ln.lap_time:.2f} s\n  centro {ln.ref_time:.2f} s "
                         f"(−{ln.ref_time - ln.lap_time:.2f} s)")
        if self.mode == "3d":
            info += f"\n\nElevação exagerada ×{self.zexag:.1f}\n(arraste: gira | roda: zoom)"
        fig.text(0.025, 0.37, info, fontsize=8.5, color="0.25", va="top")

    # ---------------------------------------------------------------- widgets
    def _on_heat(self, label):
        if self._busy:
            return
        keys = list(self.HEAT)
        idx = self._layer_labels().index(label)
        status = self.chk_heat.get_status()
        self._busy = True
        try:
            if status[idx] and not self.layers[keys[idx]].available:
                print(f"[aviso] {self.layers[keys[idx]].label} indisponível: {self.layers[keys[idx]].note}")
                self.chk_heat.set_active(idx)
                self.sel = None
            elif status[idx]:
                for j, s in enumerate(status):
                    if j != idx and s:
                        self.chk_heat.set_active(j)
                self.sel = keys[idx]
            else:
                self.sel = None
        finally:
            self._busy = False
        self._apply()

    def _on_layers(self, label):
        if self._busy:
            return
        st = self.chk_start.get_status()
        if label == self.lay_labels[1] and self.rl is None:
            if st[1]:
                self._busy = True
                self.chk_start.set_active(1)
                self._busy = False
            print("[aviso] racing line indisponível (use sem --no-rl)")
            return
        self.show_start, self.show_rl = st[0], (st[1] and self.rl is not None)
        self._apply()

    def set_heat(self, key: Optional[str]):
        """Seleciona o mapa de calor por código (usa a própria lógica do checkbox)."""
        keys = list(self.HEAT)
        status = self.chk_heat.get_status()
        if key is None:
            for j, s in enumerate(status):
                if s:
                    self.chk_heat.set_active(j)
        elif not status[keys.index(key)]:
            self.chk_heat.set_active(keys.index(key))

    def set_racing_line(self, on: bool):
        if self.rl is not None and self.chk_start.get_status()[1] != on:
            self.chk_start.set_active(1)

    # ---------------------------------------------------------------- cores / colorbar
    def _apply(self):
        for a in self.start_artists:
            a.set_visible(self.show_start)
        rl_on = self.show_rl and self.rl is not None
        if self.rl is not None:
            for c in (self.rl_border, self.rl_coll):
                c.set_visible(rl_on)
        self.cax.clear()
        L = self.layers.get(self.sel) if self.sel else None
        rgba_rl = None
        if L is None:
            rgba = np.tile(np.array([0.62, 0.62, 0.65, 1.0]), (self.m, 1))
            if self.rl is not None:
                rgba_rl = np.tile(np.array([0.85, 0.07, 0.40, 1.0]), (self.rl.line.track.s.size, 1))[self.r0]
            self.cax.set_visible(False)
            title = "sem mapa de calor"
        else:
            v = np.asarray(L.values, float)
            vr = None
            if self.rl is not None and self.rl.layers[L.key].available:
                vr = np.asarray(self.rl.layers[L.key].values, float)
            lo = float(np.nanmin(v if vr is None else np.concatenate([v, vr])))
            hi = float(np.nanmax(v if vr is None else np.concatenate([v, vr])))
            if L.key == "frenagem":
                lo, hi = 1.0, max(hi, 2.0)                                  # 0 N = cinza ("under")
            if hi - lo < 1e-9:
                hi = lo + 1.0
            cmap = M.plt.get_cmap(L.cmap).copy()
            cmap.set_under("0.82")
            norm = M.Normalize(lo, hi)
            rgba = cmap(norm(self._segment_values(v)))
            if vr is not None:
                rgba_rl = cmap(norm(self._segment_values(vr, self.r0, self.r1)))
            sm = M.cm.ScalarMappable(norm=norm, cmap=cmap)
            self.cax.set_visible(True)
            cb = self.fig.colorbar(sm, cax=self.cax, extend="min" if L.key == "frenagem" else "neither")
            cb.set_label(f"{L.label} [{L.unit}]")
            title = L.label
        if rl_on:
            rgba = 0.45 * rgba + 0.55 * self.LIGHT                          # pista mais clara p/ destacar a linha
        if self.mode == "2d":
            self.coll.set_color(rgba)
        else:
            self.coll.set_facecolor(rgba)
            self.coll.set_edgecolor(rgba)
        if self.rl is not None and rgba_rl is not None:
            self.rl_coll.set_color(rgba_rl)
        self.fig.suptitle(f"{self.name} — modo {self.mode.upper()} — mapa: {title}"
                          + (" — racing line teórica" if rl_on else ""), fontsize=12, y=0.985)
        self.fig.canvas.draw_idle()

    # ---------------------------------------------------------------- hover
    def _project(self, X, Y, Z) -> np.ndarray:
        if self.mode == "2d":
            return self.ax.transData.transform(np.column_stack([X, Y]))
        x2, y2, _ = M.proj3d.proj_transform(X, Y, Z, self.ax.get_proj())
        return self.ax.transData.transform(np.column_stack([x2, y2]))

    def _screen_points(self) -> np.ndarray:
        return self._project(self.X, self.Y, self.Z)

    def _screen_points_rl(self) -> np.ndarray:
        return self._project(self.XR, self.YR, self.ZR)

    def tooltip(self, i: int) -> str:
        t = self.t
        x, y, z = self.X[i], self.Y[i], self.Z[i]
        straight = math.sqrt(x * x + y * y + z * z)
        lines = [f"Ponto #{i}",
                 f"X = {x:+9.2f} m   Y = {y:+9.2f} m   Z = {z:+7.2f} m  (rel. à origem)",
                 f"Distância da origem: {t.s[i]:8.1f} m (pista) | {straight:8.1f} m (reta)",
                 f"Elevação: {t.z[i]:.2f} m   Greide: {100 * math.tan(t.grade[i]):+.1f} %",
                 f"Largura: {self.W[i]:.1f} m"]
        L = self.layers.get(self.sel) if self.sel else None
        if L is not None and L.text is not None:
            lines.append("─" * 46)
            lines.append(L.text(i))
        return "\n".join(lines)

    def tooltip_rl(self, i: int) -> str:
        ln, rt = self.rl.line, self.rl.line.track
        x, y, z = self.XR[i], self.YR[i], self.ZR[i]
        straight = math.sqrt(x * x + y * y + z * z)
        off = self.rl.offset[i]
        radius = self.rl.radius[i]
        lines = [f"RACING LINE — ponto #{i}",
                 f"X = {x:+9.2f} m   Y = {y:+9.2f} m   Z = {z:+7.2f} m  (rel. à origem)",
                 f"Distância da origem: {rt.s[i]:8.1f} m (racing line) | {straight:8.1f} m (reta)",
                 f"Elevação: {rt.z[i]:.2f} m   Greide: {100 * math.tan(rt.grade[i]):+.1f} %",
                 f"Desvio da linha central: {off:+.2f} m ({'esq.' if off > 0 else 'dir.'})   "
                 f"Distância à borda: {self.rl.edge[i]:.2f} m",
                 "Raio de curvatura: " + ("reta" if radius > 1500 else f"{radius:.0f} m")]
        L = self.rl.layers.get(self.sel) if self.sel else None
        if L is not None and L.text is not None and L.available:
            lines.append("─" * 46)
            lines.append(L.text(i))
        return "\n".join(lines)

    def _on_move(self, ev):
        if ev.inaxes is not self.ax or ev.button is not None or ev.x is None:
            self.overlay.hide()
            return
        pts = self._screen_points()
        d = np.hypot(pts[:, 0] - ev.x, pts[:, 1] - ev.y)
        i = int(np.argmin(d))
        best = (d[i], False, i, pts[i])
        if self.show_rl and self.rl is not None:
            pr = self._screen_points_rl()
            dr = np.hypot(pr[:, 0] - ev.x, pr[:, 1] - ev.y)
            j = int(np.argmin(dr))
            if dr[j] <= d[i] + 3.0:                                       # a racing line está por cima
                best = (dr[j], True, j, pr[j])
        dist, is_rl, k, p = best
        if dist > self.thr:
            self.overlay.hide()
            return
        self.overlay.show(ev.x, ev.y, self.tooltip_rl(k) if is_rl else self.tooltip(k), p[0], p[1])

    def show_tooltip_at(self, s_m: float, on_racing_line: bool = False):
        """Mostra o tooltip no ponto a s_m metros da origem (pista ou racing line) — p/ capturas."""
        self.fig.canvas.draw()
        if on_racing_line and self.rl is not None:
            i = int(np.argmin(np.abs(self.rl.line.track.s - s_m)))
            px, py = self._screen_points_rl()[i]
            self.overlay.show(px, py, self.tooltip_rl(i), px, py)
            return i
        i = int(np.argmin(np.abs(self.t.s - s_m)))
        px, py = self._screen_points()[i]
        self.overlay.show(px, py, self.tooltip(i), px, py)
        return i


# =============================================================================
# Linha de comando
# =============================================================================
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Visualizador interativo do circuito (2D / 3D)")
    ap.add_argument("--mode", choices=("2d", "3d"), default=None, help="modo de visualização")
    ap.add_argument("--track", required=True, help="CSV Point,X,Y,Z[,Width] (obrigatório: não há pista padrão)")
    ap.add_argument("--vehicle", default=None, help="configuração do veículo (.toml); obrigatório, exceto com --no-sim")
    ap.add_argument("--hardpoints", default=None, help="arquivo de hardpoints (.toml); obrigatório, exceto com --no-sim")
    ap.add_argument("--grip", type=float, default=0.92, help="fração de aderência no perfil teórico")
    ap.add_argument("--standing-start", action="store_true", help="perfil teórico com largada parada")
    ap.add_argument("--no-sim", action="store_true", help="não calcula velocidade/frenagem teóricas")
    ap.add_argument("--width", type=float, default=None,
                    help="largura da pista [m] quando o CSV não tem coluna Width (padrão 3.0)")
    ap.add_argument("--origin", choices=("start", "csv"), default="start",
                    help="origem das coordenadas: 'start' = 1º ponto do CSV; 'csv' = (0,0,0) do CSV")
    ap.add_argument("--select", choices=("elevacao", "velocidade", "frenagem", "nenhum"),
                    default="elevacao", help="mapa de calor inicial")
    ap.add_argument("--hide-start", action="store_true", help="começa com a largada oculta")
    ap.add_argument("--no-rl", action="store_true", help="não calcula/mostra a racing line teórica")
    ap.add_argument("--hide-rl", action="store_true", help="calcula a racing line, mas começa oculta")
    ap.add_argument("--car-width", type=float, default=None,
                    help="largura do carro [m] p/ a folga lateral (padrão: maior bitola + 0,20 m)")
    ap.add_argument("--rl-weight", type=float, default=None,
                    help="peso fixo do comprimento na racing line (0 = curvatura mínima; omitido = busca o melhor)")
    ap.add_argument("--export-rl", nargs="?", const="auto", default=None, metavar="NOME",
                    help="nome do CSV da racing line (padrão: viewer_<pista>_racing_line.csv em --out; "
                         "já é gravado automaticamente, salvo --no-export)")
    ap.add_argument("--z-exag", type=float, default=0.0, help="exagero vertical do 3D (0 = automático)")
    ap.add_argument("--ds", type=float, default=1.0, help="reamostragem da pista [m]")
    ap.add_argument("--smooth", type=float, default=None, help="suavização da pista [m] (padrão automático, igual ao run_lap.py)")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--closed", action="store_true")
    grp.add_argument("--open", action="store_true")
    ap.add_argument("--save", nargs="?", const="auto", default=None, metavar="NOME",
                    help="salva a imagem (sem abrir janela) e sai; sem NOME: viewer_<pista>_<modo>.png em --out")
    ap.add_argument("--out", default=str(HERE / "output" / "track_viewer"),
                    help="pasta de saída de TUDO do viewer: imagens, CSVs e resumo (padrão: %(default)s)")
    ap.add_argument("--no-export", action="store_true",
                    help="não grava automaticamente CSV/TXT/PNG (a imagem ainda é gravada se não houver janela)")
    ap.add_argument("--backend", choices=("auto", "qt", "tk", "gtk", "wx", "web", "agg"), default="auto",
                    help="backend do matplotlib: auto = janela (Qt/Tk/GTK/Wx) -> navegador (WebAgg) -> só imagem")
    ap.add_argument("--host", default=None, help="com --backend web: endereço do servidor (0.0.0.0 = toda a rede)")
    ap.add_argument("--port", type=int, default=None, help="com --backend web: porta (padrão 8988)")
    ap.add_argument("--hover-at", type=float, default=None,
                    help="com --save: mostra a caixa de informações a N metros da origem (pista)")
    ap.add_argument("--hover-rl", type=float, default=None,
                    help="com --save: mostra a caixa de informações a N metros da origem (racing line)")
    a = ap.parse_args(argv)
    if not a.no_sim and (not a.vehicle or not a.hardpoints):
        ap.error("--vehicle e --hardpoints são obrigatórios (ou use --no-sim): não há arquivos padrão no código")
    return a


def out_path(out_dir: Path, name: Optional[str], default: str) -> Path:
    """Caminho de saída: nome simples (ou 'auto') -> dentro de out_dir; caminho com pasta/absoluto é respeitado."""
    if name in (None, "auto"):
        p = out_dir / default
    else:
        p = Path(name).expanduser()
        if not p.is_absolute() and p.parent == Path("."):
            p = out_dir / p
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def export_rl(path: Path, rl: RLData) -> None:
    """CSV da racing line (as 4 primeiras colunas seguem o formato da pista: Point,X,Y,Z)."""
    rt = rl.line.track
    sp = rl.layers["velocidade"].values if rl.layers["velocidade"].available else None
    br = rl.layers["frenagem"].values if rl.layers["frenagem"].available else None
    with open(path, "w", encoding="utf-8", newline="") as fh:
        cols = "Point,X Coordinate,Y Coordinate,Z Coordinate,Distance_m,Offset_m,Radius_m"
        fh.write(cols + (",Speed_kmh" if sp is not None else "") + (",Brake_N" if br is not None else "") + "\n")
        for i in range(len(rt.s)):
            row = (f"{i + 1},{rt.x[i]:.3f},{rt.y[i]:.3f},{rt.z[i]:.3f},{rt.s[i]:.2f},"
                   f"{rl.offset[i]:.3f},{min(rl.radius[i], 99999):.1f}")
            if sp is not None:
                row += f",{sp[i]:.2f}"
            if br is not None:
                row += f",{br[i]:.1f}"
            fh.write(row + "\n")


def export_centerline(path: Path, track: Track, layers: Dict[str, Layer], width_default: float) -> None:
    """CSV da linha central: geometria, largura e (se houver simulador) velocidade/frenagem teóricas."""
    sp = layers["velocidade"].values if layers["velocidade"].available else None
    br = layers["frenagem"].values if layers["frenagem"].available else None
    dc = layers["frenagem"].decel_g
    w = track.width if track.width is not None else np.full_like(track.s, np.nan)
    w = np.where(np.isfinite(w), w, width_default)
    radius = 1.0 / np.maximum(np.abs(track.kappa), 1e-5)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("Point,X Coordinate,Y Coordinate,Z Coordinate,Distance_m,Width_m,Radius_m,Grade_pct"
                 + (",Speed_kmh" if sp is not None else "") + (",Brake_N" if br is not None else "")
                 + (",Decel_g" if dc is not None else "") + "\n")
        for i in range(len(track.s)):
            row = (f"{i + 1},{track.x[i]:.3f},{track.y[i]:.3f},{track.z[i]:.3f},{track.s[i]:.2f},{w[i]:.2f},"
                   f"{min(radius[i], 99999):.1f},{100 * math.tan(track.grade[i]):.2f}")
            if sp is not None:
                row += f",{sp[i]:.2f}"
            if br is not None:
                row += f",{br[i]:.1f}"
            if dc is not None:
                row += f",{dc[i]:.3f}"
            fh.write(row + "\n")


def write_summary(path: Path, a, mode: str, track: Track, sim: Optional[Sim], rl: Optional[RLData],
                  files: List[Path]) -> None:
    s = track.summary()
    L = [f"Resumo do track viewer — {datetime.now():%Y-%m-%d %H:%M:%S}",
         f"Comando: {' '.join(sys.argv)}", "",
         f"PISTA: {Path(a.track).name} | {s['length_m']:.1f} m | {'fechada' if s['closed'] else 'aberta'} | "
         f"{s['points']} pontos | raio mín {s['min_radius_m']:.1f} m | greide máx {s['max_grade_pct']:.1f} % | "
         f"amplitude de elevação {s['elevation_range_m']:.1f} m"]
    if sim is not None:
        L += ["", f"VEÍCULO: massa {sim.car.mass:.1f} kg (suspensa {sim.car.m_s:.1f} kg) | combustível inicial "
                  f"{sim.car.fuel0:.2f} kg | CG a={sim.car.a:.3f} m, b={sim.car.b:.3f} m, h={sim.car.h:.3f} m",
              f"PERFIL TEÓRICO (grip {a.grip:g}{', largada parada' if a.standing_start else ''}): "
              f"tempo {sim.profile.t_total:.2f} s", sim.env.top_speed_text()]
    if rl is not None:
        ln = rl.line
        L += ["", f"RACING LINE: {ln.length:.1f} m (centro {track.length:.1f} m) | λ={ln.weight:g} | carro {ln.margin:.2f} m | "
                  f"desvio máx {np.abs(rl.offset).max():.2f} m"]
        if ln.lap_time is not None:
            L.append(f"  tempo teórico {ln.lap_time:.2f} s (centro {ln.ref_time:.2f} s, ganho {ln.ref_time - ln.lap_time:.2f} s)")
        if ln.candidates:
            L.append("  candidatos (λ, tempo [s], comprimento [m]): "
                     + "; ".join(f"{c[0]:g}, {c[1]:.2f}, {c[2]:.1f}" for c in ln.candidates))
    L += ["", f"MODO: {mode} | backend matplotlib: {M.backend}" + (f" ({'; '.join(M.backend_log)})" if M.backend_log else ""),
          "", "ARQUIVOS GERADOS:"] + [f"  {f}" for f in files]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def choose_mode() -> str:
    if sys.stdin.isatty():
        while True:
            r = input("Modo de visualização — [1] 2D  [2] 3D : ").strip().lower()
            if r in ("1", "2d"):
                return "2d"
            if r in ("2", "3d"):
                return "3d"
    print("[aviso] --mode não informado e entrada não interativa: usando 2d")
    return "2d"


def main(argv=None) -> int:
    a = parse_args(argv)
    mode = a.mode or choose_mode()
    out_dir = Path(a.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    _load_matplotlib(headless=bool(a.save), backend=a.backend, host=a.host, port=a.port, out_dir=out_dir)
    closed = True if a.closed else (False if a.open else None)
    track = Track.from_csv(a.track, closed=closed, ds=a.ds, smooth_m=a.smooth)
    s = track.summary()
    stem = Path(a.track).stem
    print(f"Pista: {Path(a.track).name} | {s['length_m']:.0f} m | {'fechada' if s['closed'] else 'aberta'} | "
          f"raio mín {s['min_radius_m']:.1f} m | amplitude de elevação {s['elevation_range_m']:.1f} m")
    width_default = a.width if a.width is not None else 3.0
    if a.width is not None and track.width is not None and np.isfinite(track.width).any():
        track.width = np.full_like(track.width, a.width)             # --width explícito sobrepõe o CSV
    sim = build_sim(track, a)
    if sim is not None:
        print(sim.env.top_speed_text())
    layers = build_layers(track, a, sim)
    rl = build_rl(track, a, sim, width_default)
    if rl is not None:
        ln = rl.line
        msg = (f"Racing line teórica: {ln.length:.0f} m (centro {track.length:.0f} m) | λ={ln.weight:g} | "
               f"carro {ln.margin:.2f} m | desvio máx {np.abs(rl.offset).max():.2f} m")
        if ln.lap_time is not None:
            msg += f" | tempo teórico {ln.lap_time:.2f} s (centro {ln.ref_time:.2f} s, ganho {ln.ref_time - ln.lap_time:.2f} s)"
        print(msg)
    v = Viewer(track, layers, mode, width_default, a.origin, a.z_exag, not a.hide_start,
               None if a.select == "nenhum" else a.select, stem, rl=rl, show_rl=not a.hide_rl)

    files: List[Path] = []
    # ---- modo imagem (--save): sem janela
    if a.save:
        v.fig.canvas.draw()
        if a.hover_rl is not None and rl is not None:
            i = v.show_tooltip_at(a.hover_rl, on_racing_line=True)
            v.overlay.freeze()
            print(f"Tooltip na racing line, ponto #{i}:\n{v.tooltip_rl(i)}")
        elif a.hover_at is not None:
            i = v.show_tooltip_at(a.hover_at)
            v.overlay.freeze()
            print(f"Tooltip no ponto #{i}:\n{v.tooltip(i)}")
        png = out_path(out_dir, a.save, f"viewer_{stem}_{mode}.png")
        v.fig.savefig(png, dpi=v.fig.dpi)          # mesmo dpi: tooltip em pixels
        files.append(png)
    # ---- gravações automáticas (tudo em --out)
    exporting = not a.no_export
    if exporting or a.export_rl:
        if rl is not None:
            p = out_path(out_dir, a.export_rl, f"viewer_{stem}_racing_line.csv")
            export_rl(p, rl)
            files.append(p)
    if exporting:
        p = out_path(out_dir, None, f"viewer_{stem}_linha_central.csv")
        export_centerline(p, track, layers, width_default)
        files.append(p)
    snapshot = None
    if not a.save and (exporting or not M.interactive):       # sem janela a imagem é a única saída: grava sempre
        v.fig.canvas.draw()
        snapshot = out_path(out_dir, None, f"viewer_{stem}_{mode}.png")
        v.fig.savefig(snapshot, dpi=v.fig.dpi)
        files.append(snapshot)
    if exporting:
        p = out_path(out_dir, None, f"viewer_{stem}_resumo.txt")
        files.append(p)
        write_summary(p, a, mode, track, sim, rl, files)
    if files:
        print(f"Arquivos do viewer em {out_dir}:")
        for f in files:
            print(f"  {f.name}")

    if a.save:
        return 0
    if not M.interactive:
        print(f"[aviso] sem janela: nenhum backend interativo do matplotlib pôde ser carregado (ativo: {M.backend}).")
        for line in M.backend_log:
            print(f"  - {line}")
        print(INSTALL_HELP)
        if snapshot is not None:
            print(f"  A imagem estática foi gravada em {snapshot}")
        return 0
    if M.backend_log:
        print("Backend do matplotlib: " + "; ".join(M.backend_log))
    M.plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
