# -*- coding: utf-8 -*-
"""
preparar_medidor.py — Puts the raw meter files of S-WR into the format read by datos.py.

Why it exists: the raw files of this substation come in different formats and the TX1
meter lost the phase C voltage. This script is run ONCE and writes one CSV per year in
datos/, with the same format as the other substation (';', date month/day/year hour:min,
columns KW and KVAR). File names, meter serial numbers and IDs, SCADA exports and dates are
read from the site data (SUBESTACIONES["S_WR"]["preparacion"] in datos/sitio_local.py).

What it corrects:
  1. Files with two header rows and dates such as "01/01/2026 12:15:00 a. m." → standard format.
  2. Identical repeated rows → kept once; IDSOCKET with a space and serial numbers written
     differently → unified to the transformer serial number.
  3. TX1, failure of phase C of the meter (VC of a few hundred volts instead of the nominal
     phase voltage; currents stay normal, so it is the meter potential and not the
     network). In those quarter hours the meter only adds phases A and B and records ~64 %
     of the power.
     Rule (fixed before modelling): if VC / mean(VA, VB) < 0.9, then
         corrected S = k · mean(VA, VB) · (IA + IB + IC) / 1000      [kVA]
     with k = median of kVA / S_I on the healthy TX1 in a calibration year (k = 0.9965).
     kW and kVAR are scaled by the same factor (phase C is assumed to have the same power
     factor as A and B; the TX1 pf is ~0.99, so the effect is minimal).
     Validation on healthy data not used for calibration: mean absolute error 0.16 %
     on TX1 and 0.25 % applied to the TX2 meter.
  4. A gap of about two weeks in the meter file: filled with the 15-min SCADA averages of
     each TX (P and Q from its relay, with a healthy phase C), scaled by
     k_P and k_Q = median of meter / SCADA on the days with both sources (TX1 already
     corrected). Cross-validation (calibrate on the days before the gap, check on the days
     after and vice versa): bias ≤ 1.3 %, mean absolute error 2.3–2.8 % per quarter hour.
KW_REG and KVAR_REG (what was recorded), CORR_FASE_C (1 = corrected) and FUENTE
(medidor / SCADA, the source) are also saved.

Usage:  python herramientas/preparar_medidor.py  RAW_FOLDER  [DATA_FOLDER]
        (RAW_FOLDER = folder with the yearly subfolders of the raw meter files)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C                                   # noqa: E402

PREP = C.SUBESTACIONES["S_WR"]["preparacion"]
ARCHIVOS = PREP["archivos"]                # year → raw file(s) inside RAW_FOLDER
SERIE = PREP["serie"]
IDSOCKET = PREP["idsocket"]
UMBRAL_VC = 0.9
SCADA = PREP["scada"]                      # SCADA exports used to fill the meter gap
# Rows of the meter file that do not come from the meter (pasted from SCADA without
# scaling): they are discarded and filled with the scaled SCADA.
EXCLUIR_MEDIDOR = PREP["excluir_medidor"]
CAL_INICIO, CAL_FIN = PREP["calibracion"]
COLS = ["DATETIME", "IDSOCKET", "SERIALNO", "IA_PROM", "IB_PROM", "IC_PROM",
        "VA_PROM", "VB_PROM", "VC_PROM", "KVAR", "KW"]


def _fecha_texto(s):
    """Accepts '01/31/2024 13:45' and '01/01/2026 12:15:00 a. m.' (and midnight without time)."""
    s = (s.astype(str).str.replace("\xa0", " ").str.replace(".", "", regex=False)
          .str.strip().str.replace(r"\s+", " ", regex=True))
    s = s.str.replace(r" a ?m$", " AM", regex=True).str.replace(r" p ?m$", " PM", regex=True)
    out = pd.to_datetime(s, format="%m/%d/%Y %H:%M", errors="coerce")
    for fmt, patron in [("%m/%d/%Y %I:%M:%S %p", r".*[AP]M$"), ("%m/%d/%Y", r"\d{2}/\d{2}/\d{4}")]:
        m = out.isna() & s.str.fullmatch(patron)
        out[m] = pd.to_datetime(s[m], format=fmt, errors="coerce")
    return out


def _leer(ruta):
    if ruta.suffix.lower() == ".xlsx":
        df = pd.read_excel(ruta)
        df.columns = [str(c).upper().replace(" ", "") for c in df.columns]
        df["DATETIME"] = pd.to_datetime(df["DATETIME"])
    else:
        with open(ruta, encoding="latin1") as f:
            primera = f.readline()
        doble = primera.startswith(";")                 # 2026 format: two header rows
        if doble:
            df = pd.read_csv(ruta, sep=";", skiprows=2, header=None, encoding="latin1",
                             names=["DATETIME", "IDSOCKET", "DESCRIPTION", "SERIALNO",
                                    "SUBSTATION"] + COLS[3:])
        else:
            df = pd.read_csv(ruta, sep=";", thousands=",", encoding="latin1")
            df.columns = [str(c).upper().replace(" ", "") for c in df.columns]
        df["DATETIME"] = _fecha_texto(df["DATETIME"])
    malas = df["DATETIME"].isna().sum()
    if malas:
        raise ValueError(f"{ruta.name}: {malas} fechas sin leer")
    df["TX"] = "TX" + df["IDSOCKET"].astype(str).str.replace(" ", "").str.extract(r"TX([12])", expand=False)
    return df.dropna(subset=["TX"])


def _leer_scada(ruta):
    """SCADA historian export: (date, value) pairs per tag; the "(history) Avg" columns
    (15-min average) are used. P in MW and Q in MVAr → kW and kVAR.
    Accepts ',' or ';' separators and dates with or without seconds / AM-PM."""
    import csv
    texto = open(ruta, encoding="utf-8-sig").read().splitlines()
    sep = ";" if texto[0].count(";") > texto[0].count(",") else ","
    filas = [f for f in csv.reader(texto, delimiter=sep)]
    filas = [f for f in filas if f and f[0][:1].isdigit()]          # data rows only
    def serie(i):
        t = pd.to_datetime(pd.Series([f[i] if len(f) > i else None for f in filas]),
                           format="mixed", errors="coerce")
        v = pd.to_numeric(pd.Series([f[i + 1] if len(f) > i + 1 else None for f in filas]),
                          errors="coerce")
        return pd.Series(v.values, index=t.values).dropna().groupby(level=0).mean()
    d = pd.DataFrame({"KW": serie(2) * 1000, "KVAR": serie(6) * 1000, "IA_PROM": serie(10),
                      "IB_PROM": serie(14), "IC_PROM": serie(18), "VA_PROM": serie(22) * 1000,
                      "VB_PROM": serie(26) * 1000, "VC_PROM": serie(30) * 1000})
    d = d[d.index.notna()]
    return d[(d.index.minute % 15 == 0) & (d.index.second == 0)]


def _llenar_con_scada(df, carpeta):
    """Fills with (scaled) SCADA the quarter hours missing from the meter."""
    nuevas = []
    for tx, fs in SCADA.items():
        partes = [_leer_scada(carpeta / f) for f in fs if (carpeta / f).exists()]
        if not partes:
            continue
        sc = pd.concat(partes).sort_index()
        sc = sc[~sc.index.duplicated(keep="first")]
        med = df[(df["TX"] == tx) & df["DATETIME"].between(sc.index.min(), sc.index.max())]
        med = med.set_index("DATETIME")
        comun = med.index.intersection(sc.index)
        comun = comun[sc.loc[comun, "KW"] > 1000]
        kP = float((med.loc[comun, "KW"] / sc.loc[comun, "KW"]).median())
        kQ = float((med.loc[comun, "KVAR"] / sc.loc[comun, "KVAR"]).median())
        falta = sc.index.difference(med.index)
        if len(falta) == 0:
            continue
        x = sc.loc[falta].copy()
        x["KW"], x["KVAR"] = x["KW"] * kP, x["KVAR"] * kQ
        x["KW_REG"], x["KVAR_REG"] = x["KW"], x["KVAR"]
        x = x.reset_index().rename(columns={"index": "DATETIME"})
        x["TX"], x["CORR_FASE_C"], x["FUENTE"] = tx, 0, "SCADA"
        nuevas.append(x)
        print(f"SCADA {tx}: k_P = {kP:.4f}, k_Q = {kQ:.4f} ({len(comun):,} common quarters); "
              f"{len(falta):,} quarters filled ({falta.min()} → {falta.max()})")
    if nuevas:
        df = pd.concat([df] + nuevas, ignore_index=True).sort_values(["TX", "DATETIME"])
    return df.reset_index(drop=True)


def preparar(carpeta, dir_datos):
    carpeta, dir_datos = Path(carpeta), Path(dir_datos)
    df = pd.concat([_leer(carpeta / f).assign(ANIO=a) for a, fs in ARCHIVOS.items() for f in fs],
                   ignore_index=True)
    n0 = len(df)
    for a, b in EXCLUIR_MEDIDOR:
        quitar = df["DATETIME"].between(a, b)
        if quitar.any():
            print(f"{quitar.sum():,} non-metered rows discarded ({a} → {b}): filled with SCADA")
        df = df[~quitar]
    df = df.drop_duplicates(["TX", "DATETIME"]).sort_values(["TX", "DATETIME"]).reset_index(drop=True)
    print(f"Rows read {n0:,}; repeated rows removed {n0 - len(df):,}")
    df["SERIALNO"] = df["TX"].map(SERIE)
    df["IDSOCKET"] = df["TX"].map(IDSOCKET)

    # --- Correction of phase C of TX1 ------------------------------------------------
    df["KW_REG"], df["KVAR_REG"] = df["KW"], df["KVAR"]
    kva = np.hypot(df["KW"], df["KVAR"])
    vab = (df["VA_PROM"] + df["VB_PROM"]) / 2
    s_i = vab * (df["IA_PROM"] + df["IB_PROM"] + df["IC_PROM"]) / 1000
    tx1 = df["TX"] == "TX1"
    v_ok = vab > 7000                                    # no bus outage
    rc = df["VC_PROM"] / vab
    sano = tx1 & v_ok & (rc > 0.95) & (s_i > 1000)
    cal = sano & df["DATETIME"].between(CAL_INICIO, CAL_FIN)
    k = float((kva / s_i)[cal].median())
    falla = tx1 & v_ok & (rc < UMBRAL_VC) & (kva > 0)
    factor = np.where(falla, k * s_i / kva, 1.0)
    df["KW"] = df["KW_REG"] * factor
    df["KVAR"] = df["KVAR_REG"] * factor
    df["CORR_FASE_C"] = falla.astype(int)
    df["FUENTE"] = "medidor"
    print(f"k = {k:.4f}  (calibrated with {cal.sum():,} healthy TX1 quarters, {CAL_INICIO[:7]} to {CAL_FIN[:7]})")
    print(f"Corrected quarters on TX1: {falla.sum():,}; median factor {np.median(factor[falla]):.3f}")
    print(falla.groupby(df["DATETIME"].dt.to_period("M")).sum().loc[lambda s: s > 0].to_string())

    # --- Meter gap: scaled SCADA ---------------------------------------------
    df = _llenar_con_scada(df, carpeta)

    # --- Writing: one CSV per year, datos.py format ------------------------------------
    df["SERIALNO"] = df["TX"].map(SERIE)
    df["IDSOCKET"] = df["TX"].map(IDSOCKET)
    df["DESCRIPTION"] = "Medidor S/E " + PREP["nombre_medidor"] + " " + df["IDSOCKET"]
    df["SUBSTATION"] = PREP["nombre_medidor"]
    salida = ["DATETIME", "IDSOCKET", "DESCRIPTION", "SERIALNO", "SUBSTATION",
              "IA_PROM", "IB_PROM", "IC_PROM", "VA_PROM", "VB_PROM", "VC_PROM",
              "KVAR", "KW", "KVAR_REG", "KW_REG", "CORR_FASE_C", "FUENTE"]
    nombres = []
    for anio, g in df.groupby(df["DATETIME"].dt.year):
        g = g.sort_values(["DATETIME", "TX"])[salida].copy()
        g["DATETIME"] = g["DATETIME"].dt.strftime("%m/%d/%Y %H:%M")
        nombre = f"{PREP['prefijo_salida']}_{anio}_preparado.csv"
        g.to_csv(dir_datos / nombre, sep=";", index=False, float_format="%.3f")
        cuenta = g.groupby("IDSOCKET").size().to_dict()
        print(f"  {nombre}: {cuenta}")
        nombres.append(nombre)
    return nombres


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    destino = sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "datos"
    preparar(sys.argv[1], destino)
