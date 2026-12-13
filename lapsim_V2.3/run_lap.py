"""
run_lap.py — roda a(s) volta(s) e gera os CSVs de análise.

Os arquivos de entrada são SEMPRE informados na linha de comando (não há padrão no código):
    --track pista.csv   --vehicle vehicle_config.toml   --hardpoints meus_hardpoints.toml

Saída: output/run_lap/ (mude com --out). tune_lap.py grava em output/tune_lap/ e lap_viewer_3d.py em output/lap_viewer/.

Uso:
    python run_lap.py --track minha_pista.csv --vehicle vehicle_config.toml --hardpoints meus_hardpoints.toml
    python run_lap.py ... --dt 0.005 --dt-int 0.0005    # passo do piloto/log e passo interno
    python run_lap.py ... --png                         # também salva um PNG por gráfico
    python run_lap.py ... --grip 0.85                   # ALVO do piloto: 85 % do limite de aderência estimado
    python run_lap.py ... --driver output/tune_lap/tuned_driver.toml   # alvo calculado por tune_lap.py
    python run_lap.py ... --standing-start --open-track # largada parada, pista aberta
    python run_lap.py ... --laps 2 --standing-start     # 2 voltas emendadas: repouso + lançada (V inicial = V na largada)
    python tune_lap.py ...                              # acha o alvo mais rápido que NÃO diverge
    python hardpoints.py meus_hardpoints.toml           # relatório do modelo de massas (suspensa/não suspensa, CG, inércias)
    python lap_viewer_3d.py ...                         # 2 voltas (repouso + lançada) em 3D, em output/lap_viewer/
    python lap_viewer_3d.py --replay output/run_lap     # a MESMA volta do run_lap em 3D (lê run_manifest.json)

Formato dos arquivos:
    vehicle_config.toml   ajustes do veículo (pneus, mola/amortecedor, freios, motor, aero, numérica) + [driver]
    hardpoints .toml      geometria + massas: suspensão, direção, carroceria (pontos 3D); massas por eixo,
                          massa suspensa, 4 massas de correção e combustível
    pista .csv            Point,X Coordinate,Y Coordinate,Z Coordinate[,Width]
    <out>/                um CSV por gráfico (00_resumo_volta.csv, 01_..., 99_log_completo.csv) e
                          run_manifest.json (caminho + sha256 de pista/veículo/hardpoints/driver e do log: é o que o
                          lap_viewer_3d.py --replay usa p/ mostrar exatamente a volta simulada)
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sim_inputs import add_sim_arguments, make_setup, run_and_export      # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Simulador de lap time (7-DOF + ride)")
    add_sim_arguments(ap, driver_args=True, open_alias=True, default_out=str(HERE / "output" / "run_lap"))
    ap.add_argument("--png", action="store_true", help="salva também um PNG por gráfico")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    setup = make_setup(a)
    for line in setup.header_lines():
        print(line)
    res, _, _, _, _ = run_and_export(setup, a.out, png=a.png, quiet=a.quiet, origin="run_lap.py")
    return 0 if res.completed else 1


if __name__ == "__main__":
    sys.exit(main())
