# -*- coding: utf-8 -*-
"""
comparacion_pico_tft_lstm.py — Where does the daily-peak difference between the TFT and the
LSTM projection networks come from?

Reads the saved validation 2025 (decides) and test 2026 forecasts of the projection network,
3-seed ensembles, TFT (proy_pr0.70_s*) against LSTM (proy_pr0.70_s*_lstm). Nothing is trained.
  1. by hour: mean absolute hourly error of each network and the LSTM advantage
     (MAE TFT − MAE LSTM; negative = TFT better), by hour and by 4-h block;
  2. by day type (workday / weekend / special): LSTM advantage in the squared error of the
     daily peak (negative = TFT better) and its share of the total;
  3. descriptive: daily-peak bias, spread and peak-hour hit rate of each network.

Usage, from proyecto_carga/:
    python herramientas/comparacion_pico_tft_lstm.py S_WR
    python herramientas/comparacion_pico_tft_lstm.py S_HC
Writes pico_tft_lstm_error_por_hora_<part>.csv and pico_tft_lstm_por_tipo_dia_<part>.csv in
salidas/<SUBESTACION>/resumen/ and prints the summary.
"""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
for m in ("keras", "tensorflow", "ventanas", "modelo"):      # not needed: only CSV files are read
    sys.modules.setdefault(m, types.ModuleType(m))
import config as C          # noqa: E402
import datos as D           # noqa: E402
import evaluacion as E      # noqa: E402
import experimentos as X    # noqa: E402

SEM = [42, 7, 123]


def ensamble(nom, suf, parte):
    return E.ensamble([E.leer_pronosticos(C.DIR_SALIDA / nom / f"proy_pr0.70_s{s}{suf}", nom, parte)
                       for s in SEM])


def comprobar(nom, parte, ini, fin, guardar=True):
    a, b = ensamble(nom, "", parte), ensamble(nom, "_lstm", parte)
    com = a.index.intersection(b.index)
    a, b = a.loc[com], b.loc[com]
    r = a["real_MVA"]
    # 1. by hour
    ea, eb = (a["P50_MVA"] - r).abs(), (b["P50_MVA"] - r).abs()
    h = pd.DataFrame({"MAE_TFT": ea.groupby(com.hour).mean(), "MAE_LSTM": eb.groupby(com.hour).mean()})
    h["ventaja_LSTM"] = h.MAE_TFT - h.MAE_LSTM
    bloques = h.groupby(h.index // 4)["ventaja_LSTM"].mean()
    bloques.index = [f"{4 * i:02d}–{4 * i + 3:02d} h" for i in bloques.index]
    # 2. daily peak by day type
    pa, pb = E.picos_diarios(a), E.picos_diarios(b)
    dd = pa.index.intersection(pb.index)
    pa, pb = pa.loc[dd], pb.loc[dd]
    esp = X.dias_especiales(D.variables_calendario(pd.date_range(ini, fin, freq="h")))
    tipo = pd.Series(np.where(dd.isin(esp), "especial",
                              np.where(dd.dayofweek >= 5, "fin de semana", "laborable")), index=dd)
    dif = (pa.P50_MVA - pa.real_MVA) ** 2 - (pb.P50_MVA - pb.real_MVA) ** 2
    t = pd.DataFrame({"dias": tipo.value_counts(), "ventaja_LSTM_MVA2": dif.groupby(tipo).mean(),
                      "err_pico_TFT_%": ((pa.P50_MVA - pa.real_MVA).abs() / pa.real_MVA * 100).groupby(tipo).mean(),
                      "err_pico_LSTM_%": ((pb.P50_MVA - pb.real_MVA).abs() / pb.real_MVA * 100).groupby(tipo).mean()})
    t["parte_de_la_ventaja_%"] = dif.groupby(tipo).sum() / dif.sum() * 100
    # 3. descriptive
    dia = com.normalize()
    ha = a["P50_MVA"].groupby(dia).idxmax().dt.hour
    hb = b["P50_MVA"].groupby(dia).idxmax().dt.hour
    hr = r.groupby(dia).idxmax().dt.hour
    desc = {"sesgo_pico_TFT_MVA": (pa.P50_MVA - pa.real_MVA).mean(),
            "sesgo_pico_LSTM_MVA": (pb.P50_MVA - pb.real_MVA).mean(),
            "sd_err_pico_TFT": (pa.P50_MVA - pa.real_MVA).std(),
            "sd_err_pico_LSTM": (pb.P50_MVA - pb.real_MVA).std(),
            "hora_pico_real_moda": hr.mode()[0],
            "acierto_hora_pico_TFT_%": ((ha - hr).abs() <= 1).mean() * 100,
            "acierto_hora_pico_LSTM_%": ((hb - hr).abs() <= 1).mean() * 100,
            "ventaja_LSTM_media_MVA2": dif.mean()}
    if guardar:
        salida = C.DIR_SALIDA / nom / "resumen"
        salida.mkdir(parents=True, exist_ok=True)
        h.round(4).to_csv(salida / f"pico_tft_lstm_error_por_hora_{parte}.csv")
        t.round(4).to_csv(salida / f"pico_tft_lstm_por_tipo_dia_{parte}.csv")
    print(f"\n===== {nom} · {parte} ({len(com)} h, {len(dd)} days)")
    print("LSTM advantage by 4-h block (MAE TFT − MAE LSTM, MVA; negative = TFT better):\n",
          bloques.round(3).to_string())
    print("\nDaily peak by day type:\n", t.round(3).to_string())
    print("\nDescriptive:", {k: round(float(v), 2) for k, v in desc.items()})
    return h, bloques, t, desc


if __name__ == "__main__":
    nom = sys.argv[1] if len(sys.argv) > 1 else "S_WR"
    for parte, ini, fin in [("validacion", "2025-01-01", "2025-12-31 23:00"),
                            ("prueba", "2026-01-01", C.FECHA_FIN)]:
        comprobar(nom, parte, ini, fin)
