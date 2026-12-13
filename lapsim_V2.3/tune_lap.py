"""
tune_lap.py — acha o ALVO do piloto que dá a volta mais rápida SEM o carro sair da trajetória.

O que define o limite do carro na volta
    O perfil de velocidade que o piloto persegue é calculado por lapsim.Envelope (modelo ponto-massa) com o
    atrito dos pneus multiplicado por `grip_factor` (DriverParams; padrão 0.92; --grip no run_lap.py), refinado
    por fase: grip_lat (velocidade em curva), grip_brake (frenagem) e grip_accel (aceleração). Esse alvo é uma
    ESTIMATIVA: o carro 7-DOF tem menos aderência utilizável que o ponto-massa (transferência de carga, freio
    dianteiro travando em trail braking, patinagem na saída, deriva além do pico). Alvo alto demais => o carro
    passa do limite, o erro lateral cresce e a volta diverge; baixo demais => volta lenta.

O que este script faz (cada "tentativa" é uma volta completa do veículo 7-DOF; as que divergem abortam cedo)
    1) GLOBAL   bisseção de um alvo UNIFORME (grip_factor <= --target): o maior que fecha a volta com erro lateral
                <= --max-error. É a linha de base: sempre entrega uma volta válida.
    2) REFINO   a partir dela tenta SUBIR cada fase separadamente — freio (grip_brake), aceleração (grip_accel) e
                curva (grip_lat) — porque nem sempre a mesma fase limita a volta toda. Cada multiplicador sobe
                enquanto a volta continua válida (--refine tentativas por fase; --refine 0 pula esta etapa).
    Quando uma volta sai da trajetória o script diz o que o carro fazia antes (freio travando, roda motriz
    patinando ou perda de aderência em curva) — é o diagnóstico de qual fase está acima do que o carro segue.
    A volta válida mais rápida é gravada em:
        <out>/tuned_driver.toml        tabela [driver] com o alvo e os multiplicadores
        <out>/tune_log.csv, tune_resumo.txt e os CSVs de análise da volta final (como o run_lap.py)
    e reutilizada com:  python run_lap.py --driver output/tune_lap/tuned_driver.toml --track ... --vehicle ... --hardpoints ...

Os arquivos de entrada são SEMPRE informados na linha de comando: --track, --vehicle, --hardpoints.
Saída: output/tune_lap/ (mude com --out); run_lap.py grava em output/run_lap/ e lap_viewer_3d.py em output/lap_viewer/.

Uso
    python tune_lap.py --track minha_pista.csv --vehicle vehicle_config.toml --hardpoints meus_hardpoints.toml
    python tune_lap.py ... --target 0.95 --max-error 1.0 --refine 4
    python tune_lap.py ... --mode global           # só a linha de base uniforme (mais rápido)
    python tune_lap.py ... --refine 0              # idem, sem o refino por fase
Dica: Ctrl+C interrompe e grava o melhor resultado obtido até ali (tuned_driver.toml é regravado a cada melhora).
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analysis import export_all                                                    # noqa: E402
from lapsim import DriverParams, run_lap                                          # noqa: E402
from sevendof_core import SevenDofVehicle                                         # noqa: E402
from sim_inputs import _entry, add_sim_arguments, make_setup, write_manifest      # noqa: E402
from track import Track                                                           # noqa: E402


@dataclass
class Trial:
    phase: str
    grip: float
    mult: dict                     # multiplicadores por fase {lat, brake, accel}
    completed: bool
    ok: bool                       # completou E erro lateral <= tolerância
    lap_time: float
    max_err: float
    s_first: float                 # onde o erro passou da tolerância (ou onde a volta terminou, se abortou)
    v_first: float
    cpu: float
    res: object = None
    env: object = None
    profile: object = None
    fail_phase: str = ""        # diagnóstico: brake | accel | lat
    dp: object = None            # DriverParams usado na volta (vai para o manifesto)
    note: str = ""


class Tuner:
    def __init__(self, car: SevenDofVehicle, track: Track, base: DriverParams, a):
        self.car, self.track, self.base, self.a = car, track, base, a
        w = track.width
        tol = a.max_error
        if w is not None and np.isfinite(w).any():                # a volta deve caber na pista (carro ~1,4 m)
            tol = min(tol, max(0.3, float(np.nanmin(w)) / 2.0 - 0.7 - 0.2))
        self.tol = tol
        self.abort = max(2.0 * tol, tol + 1.5)
        pk = car.p.tire_rear.peak_slip_ratio
        self.slip_thr = max(0.2, 1.6 * pk)                       # patinagem que indica roda saturada
        self.driven = ("rl", "rr") if car.p.powertrain.rear_drive_fraction >= 0.5 else ("fl", "fr")
        self.trials: List[Trial] = []

    # ------------------------------------------------------------------ uma volta
    def evaluate(self, phase: str, mult: dict, grip: Optional[float] = None) -> Trial:
        grip = self.a.target if grip is None else grip
        dp = DriverParams(**{**self.base.__dict__, "grip_factor": float(grip), "max_lateral_error": self.abort,
                             "grip_lat": self.base.grip_lat * mult["lat"], "grip_brake": self.base.grip_brake * mult["brake"],
                             "grip_accel": self.base.grip_accel * mult["accel"]})
        t0 = time.time()
        res, env, prof = run_lap(self.car, self.track, dp, dt=self.a.dt, standing_start=self.a.standing_start,
                                 dt_int=self.a.dt_int)
        d = res.data
        e = np.abs(d["lat_error"])
        bad = np.nonzero(e > self.tol)[0]
        i = int(bad[0]) if len(bad) else len(e) - 1
        ok = bool(res.completed and not len(bad))
        tr = Trial(phase, float(grip), dict(mult), bool(res.completed), ok, float(res.lap_time), float(e.max()),
                   float(d["progress"][i]), float(d["speed"][i]), time.time() - t0, res, env, prof, dp=dp)
        if not ok:
            tr.fail_phase, tr.note = self.diagnose(d, i)
        self.trials.append(tr)
        m = f"lat {mult['lat']:.3f} freio {mult['brake']:.3f} acel {mult['accel']:.3f}"
        state = (f"OK  volta {tr.lap_time:7.3f} s" if ok else
                 f"sai em s={tr.s_first:.0f} m ({tr.fail_phase})")
        print(f"  [{len(self.trials):2d}] {phase:7s} alvo {grip:5.3f} | {m} | {state:30s} | máx|e| {tr.max_err:4.2f} m"
              f" | {tr.cpu:3.0f} s", flush=True)
        return tr

    def diagnose(self, d, i_ev: int):
        """O que o carro fazia nos ~3 s antes do erro: freio travando, roda motriz patinando ou perda lateral."""
        t = d["t"]
        j0 = int(np.searchsorted(t, t[i_ev] - 3.0))
        sl = slice(j0, i_ev + 1)
        k_all = np.minimum.reduce([d[f"kappa_{w}"][sl] for w in ("fl", "fr", "rl", "rr")])
        k_drv = np.maximum.reduce([d[f"kappa_{w}"][sl] for w in self.driven])
        brk = d["brake"][sl] > 0.01
        thr = d["throttle"][sl] > 0.05
        idx_b = np.nonzero((k_all < -self.slip_thr) & brk)[0]
        idx_a = np.nonzero((k_drv > self.slip_thr) & thr)[0]
        if len(idx_b) and (not len(idx_a) or idx_b[0] <= idx_a[0]):
            return "brake", f"roda travando ({k_all.min():.2f}) com freio"
        if len(idx_a):
            return "accel", f"roda motriz patinando ({k_drv.max():.2f}) com acelerador"
        return "lat", "perda de aderência em curva"

    def best(self) -> Optional[Trial]:
        ok = [t for t in self.trials if t.ok]
        return min(ok, key=lambda t: t.lap_time) if ok else None

    def save_best(self, out: Path) -> None:
        b = self.best()
        if b is None:
            return
        base = self.base
        (out / "tuned_driver.toml").write_text(
            "# Gerado por tune_lap.py — use:  python run_lap.py --driver <esta pasta>/tuned_driver.toml --track ... --vehicle ... --hardpoints ...\n"
            "[driver]\n"
            f"grip_factor = {b.grip:.4f}\n"
            f"grip_lat = {base.grip_lat * b.mult['lat']:.4f}\n"
            f"grip_brake = {base.grip_brake * b.mult['brake']:.4f}\n"
            f"grip_accel = {base.grip_accel * b.mult['accel']:.4f}\n"
            f"# volta validada: {b.lap_time:.3f} s com erro lateral máximo {b.max_err:.2f} m (tolerância {self.tol:g} m)\n",
            encoding="utf-8")

    # ------------------------------------------------------------------ refino por fase
    def phase_auto(self) -> Optional[Trial]:
        a = self.a
        base = self.phase_global()
        if base is None or a.refine <= 0:
            return base
        g = base.grip
        cap = max(1.0 / g, 1.0)                                   # alvo efetivo (g x mult) nunca passa de 1,0 do ponto-massa
        mult = {"lat": 1.0, "brake": 1.0, "accel": 1.0}
        print(f"REFINO POR FASE — a partir do alvo uniforme {g:.3f}, tenta subir freio, aceleração e curva "
              f"(até {a.refine} voltas por fase)")
        for ph in ("brake", "accel", "lat"):
            lo, hi = 1.0, None
            m = min(lo * a.up, cap)
            for _ in range(a.refine):
                if m <= lo + 0.005:
                    break
                t = self.evaluate(f"ref-{ph[:3]}", {**mult, ph: round(m, 4)}, g)
                if t.ok:
                    lo = mult[ph] = round(m, 4)
                    self.save_best(Path(a.out))
                    m = min(lo * a.up, cap) if hi is None else 0.5 * (lo + hi)
                else:
                    hi = m
                    m = 0.5 * (lo + hi)
        return self.best()

    # ------------------------------------------------------------------ modo global: alvo uniforme
    def phase_global(self) -> Optional[Trial]:
        a = self.a
        print(f"BUSCA GLOBAL — maior alvo uniforme <= {a.target:g} (tolerância de erro lateral {self.tol:g} m)")
        one = {"lat": 1.0, "brake": 1.0, "accel": 1.0}
        g = a.target
        lo = hi = None
        t = self.evaluate("global", one, g)
        if t.ok:
            lo = g
        else:
            hi = g
            while hi > 0.21 and lo is None:
                g = max(round(hi - 0.10, 3), 0.2)
                t = self.evaluate("global", one, g)
                if t.ok:
                    lo = g
                else:
                    hi = g
        if lo is None:
            return None
        self.save_best(Path(a.out))
        while hi is not None and hi - lo > a.grip_tol:
            g = round(0.5 * (lo + hi), 4)
            t = self.evaluate("global", one, g)
            if t.ok:
                lo = g
                self.save_best(Path(a.out))
            else:
                hi = g
        return self.best()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Acha o alvo do piloto mais rápido que não faz o carro sair da trajetória")
    add_sim_arguments(ap, driver_args=False, open_alias=True, laps_arg=False,
                      default_out=str(HERE / "output" / "tune_lap"))
    ap.add_argument("--driver", default=None, help=".toml com [driver] de partida (padrão: o de --vehicle)")
    ap.add_argument("--target", type=float, default=0.92,
                    help="ALVO desejado (fração do limite de aderência): teto da fase global e alvo inicial da local")
    ap.add_argument("--max-error", type=float, default=2.0, help="erro lateral máximo aceito na volta [m] (padrão 2,0)")
    ap.add_argument("--mode", choices=("auto", "global"), default="auto",
                    help="auto = alvo uniforme + refino por fase; global = só o alvo uniforme")
    ap.add_argument("--refine", type=int, default=3, help="voltas por fase (freio, aceleração, curva) no refino; 0 = sem refino")
    ap.add_argument("--up", type=float, default=1.2, help="fator de subida de cada multiplicador no refino (padrão 1,2)")
    ap.add_argument("--grip-tol", type=float, default=0.01, help="precisão da bisseção (modo global)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    a.out = str(out)

    setup = make_setup(a)                                      # mesma leitura de pista/veículo/hardpoints do run_lap.py
    for line in setup.header_lines()[:2]:
        print(line)
    track, base = setup.track, setup.dp
    car = SevenDofVehicle(setup.params, dt_max=a.dt_int)
    tuner = Tuner(car, track, base, a)
    t_start = time.time()
    try:
        if a.mode == "global":
            tuner.phase_global()
        else:
            tuner.phase_auto()
    except KeyboardInterrupt:
        print("\nInterrompido: gravando o melhor resultado obtido até aqui.")

    best = tuner.best()
    if best is None:
        print("\nNenhuma volta válida. Último estado:")
        for t in tuner.trials[-3:]:
            print(f"  alvo {t.grip:g}: erro {t.max_err:.1f} m em s={t.s_first:.0f} m")
        print("Dicas: aumente --max-error, use --smooth maior (pista ruidosa) ou verifique o piloto/veículo no trecho acima.")
        return 1

    # ---- resultados
    first = tuner.trials[0]
    qss = best.res.qss_time
    m = best.mult
    lines = [f"RESULTADO ({time.time() - t_start:.0f} s, {len(tuner.trials)} voltas simuladas)",
             f"  alvo desejado (--target)   : {a.target:g}   | tolerância de erro lateral: {tuner.tol:g} m",
             f"  alvo usado na volta final  : grip {best.grip:.3f} x (curva {m['lat']:.3f}, freio {m['brake']:.3f}, "
             f"aceleração {m['accel']:.3f})",
             f"  VOLTA VÁLIDA MAIS RÁPIDA   : {best.lap_time:.3f} s  (referência do perfil: {qss:.3f} s; erro máx. {best.max_err:.2f} m)"]
    if not first.ok:
        lines.append(f"  (o alvo {a.target:g} sem ajuste não fecha a volta: sai em s={first.s_first:.0f} m — {first.note})")
    print("\n" + "\n".join(lines))
    tuner.save_best(out)
    with open(out / "tune_log.csv", "w", encoding="utf-8", newline="") as fh:
        fh.write("tentativa,fase,alvo,mult_curva,mult_freio,mult_acel,completou,valida,tempo_volta_s,erro_max_m,s_falha_m,diagnostico,cpu_s\n")
        for i, t in enumerate(tuner.trials, 1):
            fh.write(f"{i},{t.phase},{t.grip:.4f},{t.mult['lat']:.4f},{t.mult['brake']:.4f},{t.mult['accel']:.4f},"
                     f"{int(t.completed)},{int(t.ok)},{t.lap_time:.3f},{t.max_err:.3f},{t.s_first:.1f},{t.fail_phase},{t.cpu:.1f}\n")
    (out / "tune_resumo.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = export_all(best.res, track, best.profile, best.env, car, str(out))
    setup.inputs["driver_tuned"] = _entry(out / "tuned_driver.toml")
    write_manifest(out, setup, best.res, dp_used=best.dp, origin="tune_lap.py")          # p/ o lap_viewer_3d.py
    print(f"\nGravados em {out}: tuned_driver.toml, tune_log.csv, tune_resumo.txt "
          f"+ {len(files)} CSVs de análise da volta final")
    print(f"Reproduzir:  python run_lap.py --driver {out / 'tuned_driver.toml'} --track {a.track} --vehicle {a.vehicle} "
          f"--hardpoints {a.hardpoints}\n"
          f"Ver em 3D (mesma volta, entradas do manifesto):  python lap_viewer_3d.py --replay {out} --open")
    return 0


if __name__ == "__main__":
    sys.exit(main())
