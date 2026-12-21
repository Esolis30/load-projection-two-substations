# -*- coding: utf-8 -*-
"""
correccion_traccion.py — Rail traction correction of the S-WR projection.

The traction feeders are a special load that does not grow with the residential
customers. The projection chain scales the whole substation load with the ETS level, so the
traction part is removed from the growth afterwards:

    P_corr(year) = P(year) − M · (L_year / L_2026 − 1)

L = mean load of the scenario (ETS, P50) and L_2026 = that of the last historical year.
M (MW, taken as MVA with PF ≈ 1) and its sensitivity values are read from the site data
(SUBESTACIONES["S_WR"]["traccion"] in datos/sitio_local.py); M = 0 is the uncorrected chain.
Post-processing of notebook 03 outputs: no network is loaded.

Usage, from the repository folder:
    python herramientas/correccion_traccion.py [red]      red = proyeccion (TFT, default),
                                                          proyeccion_lstm or proyeccion_tide
Writes in salidas/S_WR/resumen/: S_WR_traccion_cruces.csv and
S_WR_pico_bruto_corregido_traccion.csv.
"""
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
import config as C                                   # noqa: E402

SUB = C.SUBESTACIONES["S_WR"]
SAL = C.DIR_SALIDA / SUB["nombre"]
CAP = float(sum(p[2] for p in SUB["placa_mva"].values()))     # total ONAF2 capacity (MVA)
M_OFICIAL = SUB["traccion"]["M_mw"]
M_VALORES = sorted({0.0, M_OFICIAL, *SUB["traccion"]["sensibilidad_mw"]})


def leer(ruta):
    d = pd.read_csv(ruta, header=[0, 1], index_col=0)
    d.index = d.index.astype(int)
    return d


def cruce(s, u):
    """First year in which the peak reaches u × capacity."""
    a = s[s >= u * CAP]
    return "≤ 2027" if len(a) and a.index[0] == 2027 else (str(a.index[0]) if len(a) else "> 2040")


def main(red="proyeccion"):
    ets = leer(SAL / "ets" / "proyeccion_anual_escenarios.csv")
    L = {e: ets[(e, "carga_media_P50")] for e in ["bajo", "medio", "alto"]}
    pb = leer(SAL / red / "pico_bruto_resumen.csv")
    filas, tab = [], {}
    for M in M_VALORES:
        for e in ["bajo", "medio", "alto"]:
            f = L[e] / L[e].loc[2026] - 1
            sb = pb[("peor_clima", e)] - M * f.reindex(pb.index)
            sm = pb[("mediana_clima", e)] - M * f.reindex(pb.index)
            if M == M_OFICIAL:
                tab[e] = sb
            filas.append({"M_MW": M, "escenario": e, "alerta_80%": cruce(sb, 0.8),
                          "limite_100%": cruce(sb, 1.0), "limite_100%_mediana_clima": cruce(sm, 1.0),
                          "pico_2030": sb.loc[2030], "pico_2035": sb.loc[2035], "pico_2040": sb.loc[2040]})
    r = pd.DataFrame(filas)
    corr = pd.DataFrame(tab).round(2)
    corr.index.name = "anio"
    salida = SAL / "resumen"
    salida.mkdir(parents=True, exist_ok=True)
    suf = "" if red == "proyeccion" else "_" + red.split("_")[-1]
    r.to_csv(salida / f"{SUB['nombre']}_traccion_cruces{suf}.csv", index=False)
    corr.to_csv(salida / f"{SUB['nombre']}_pico_bruto_corregido_traccion{suf}.csv")
    print(r.round(1).to_string(index=False))
    print(f"\nSaved in {salida}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
