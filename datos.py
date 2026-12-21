# -*- coding: utf-8 -*-
"""
datos.py — Reading, cleaning, 15-min synchronisation and explanatory variables.

Flow:  leer_medidores → limpiar_carga → leer_meteo → leer_clientes
       → variables_calendario → construir_dataset → Escalador (normalisation)

Each function receives the substation dictionary (config.SUBESTACION), so for
the other substation only the configuration changes. Plot labels are kept in Spanish.
"""
import json
import numpy as np
import pandas as pd
import holidays
from dateutil.easter import easter

import config as C


# =============================================================================
# 1. TRANSFORMER METERS
# =============================================================================
def _leer_un_archivo(ruta):
    """Reads a yearly file (csv ';' or xlsx) and unifies the column names."""
    if ruta.suffix.lower() == ".csv":
        # thousands=',' handles the '1,297.31' format of the 2022 file
        df = pd.read_csv(ruta, sep=";", thousands=",", decimal=".")
        df["DATETIME"] = pd.to_datetime(df["DATETIME"], format=C.FORMATO_FECHA_CSV)
    else:
        df = pd.read_excel(ruta)
        df["DATETIME"] = pd.to_datetime(df["DATETIME"])
    # 'KW'/'kW', 'SERIAL NO'/'SERIALNO' → upper case without spaces
    df.columns = [c.upper().replace(" ", "") for c in df.columns]
    return df[["DATETIME", "IDSOCKET", "SERIALNO", "KW", "KVAR"]]


def leer_medidores(sub, dir_datos=C.DIR_DATOS, verbose=True):
    """
    Returns a wide 15-min table with, per transformer:
    TXn_kW, TXn_kVAR and TXn_kVA = √(kW² + kVAr²).
    """
    partes = [_leer_un_archivo(dir_datos / f) for f in sub["archivos_tx"]]
    df = pd.concat(partes, ignore_index=True)

    # IDSOCKET → TX1 / TX2 (spaces removed: "SE_1T2 - TX2" = "SE_1T2-TX2")
    df["IDSOCKET"] = df["IDSOCKET"].astype(str).str.replace(" ", "").str.upper()
    num = df["IDSOCKET"].str.extract(C.PATRON_TX, expand=False)
    df["TX"] = "TX" + num
    if verbose:
        print("Records per IDSOCKET and serial number:")
        print(df.groupby(["IDSOCKET", "SERIALNO"], dropna=False).size().to_string())
        ajenos = df.loc[num.isna(), ["IDSOCKET", "SERIALNO"]]
        if len(ajenos):
            print("Discarded (IDSOCKET without TX1/TX2):")
            print(ajenos.value_counts().to_string())
    df = df[num.notna()].copy()

    # Check: each transformer should have a single serial number
    series = df.groupby("TX")["SERIALNO"].nunique()
    if (series > 1).any():
        print("WARNING: a transformer appears with more than one serial number; check:")
        print(df.groupby(["TX", "SERIALNO"]).size().to_string())

    n_dup = df.duplicated(["TX", "DATETIME"]).sum()
    df = df.drop_duplicates(["TX", "DATETIME"])
    if verbose:
        print(f"Duplicate records removed: {n_dup}")

    df["KVA"] = np.hypot(df["KW"], df["KVAR"])
    ancho = df.pivot(index="DATETIME", columns="TX", values=["KW", "KVAR", "KVA"])
    ancho.columns = [f"{tx}_{v.replace('KW', 'kW').replace('KVAR', 'kVAR').replace('KVA', 'kVA')}"
                     for v, tx in ancho.columns]
    ancho = ancho[sorted(ancho.columns)]
    idx = pd.date_range(C.FECHA_INICIO, C.FECHA_FIN, freq="15min")
    ancho = ancho.reindex(idx)        # instants without a record stay NaN
    ancho.index.name = "fecha"
    return ancho


# =============================================================================
# 2. CLEANING OF THE SUBSTATION LOAD
# =============================================================================
def _rachas(mascara):
    """List of (start, end, n_steps) of the consecutive True stretches."""
    m = mascara.astype(bool)
    grupo = (m != m.shift()).cumsum()
    out = []
    for _, g in m[m].groupby(grupo[m]):
        out.append((g.index[0], g.index[-1], len(g)))
    return out


def _interpolar_huecos_cortos(s, max_pasos):
    """Interpolates ONLY the gaps of length <= max_pasos (long ones stay NaN)."""
    nan = s.isna()
    grupo = (nan != nan.shift()).cumsum()
    largo = nan.groupby(grupo).transform("sum")
    rellenable = nan & (largo <= max_pasos)
    interp = s.interpolate(method="time", limit_area="inside")
    return s.where(~rellenable, interp)


def _z_robusto_semanal(s, semanas, pasos_semana):
    """z = (x - median) / (1.4826·MAD) against the same instant of ±k weeks."""
    vecinos = [s.shift(k * pasos_semana) for k in range(-semanas, semanas + 1) if k != 0]
    V = pd.concat(vecinos, axis=1)
    med = V.median(axis=1)
    mad = (V.sub(med, axis=0)).abs().median(axis=1)
    escala = 1.4826 * mad + 0.02 * med.abs() + 1e-6   # 2 % floor avoids infinite z
    return (s - med) / escala


def _escalones(total, mascara, salto_kw=5000.0, max_pasos=96):
    """
    Switching operations on special days: sudden drop (> salto_kw in 15 min) followed by
    a rise of similar size within the next 24 h. The stretch between them is flagged.
    A holiday lowers the load gradually; a switching operation, as a step.
    """
    dif = total.diff().to_numpy()
    m = mascara.to_numpy()
    marca = np.zeros(len(total), dtype=bool)
    for i in np.where((dif < -salto_kw) & m)[0]:
        for j in range(i + 1, min(i + max_pasos + 1, len(dif))):
            if dif[j] > salto_kw and 0.5 < dif[j] / -dif[i] < 2:
                marca[i:j] = True
                break
    return pd.Series(marca, index=total.index)


def limpiar_carga(ancho, sub, dias_especiales=None, verbose=True):
    """
    Builds the total substation load (TX1 + TX2) and cleans it.
      P = ΣkW,  Q = ΣkVAr,  S = √(P² + Q²)   (vector sum, not S1 + S2)
    Anomalies are searched in the power chosen in config.POTENCIA and the same mask is
    applied to P, Q and S.
    dias_especiales: boolean Series (holidays, bridge days, eves, periods) where only
    sudden steps are searched, because their low load is real.
    Returns (clean load [P_kW, Q_kVAR, S_kVA], flags, N-1 events).
    """
    tx = sorted({c.split("_")[0] for c in ancho.columns})
    kw = ancho[[f"{t}_kW" for t in tx]]
    kvar = ancho[[f"{t}_kVAR" for t in tx]]
    en_cero = kw.lt(C.UMBRAL_CERO_KW)
    en_cero.columns = tx

    # a) Totals; if a meter is missing, the total is unknown
    P = kw.sum(axis=1, min_count=len(tx))
    Q = kvar.sum(axis=1, min_count=len(tx))
    tot = pd.DataFrame({"P_kW": P, "Q_kVAR": Q, "S_kVA": np.hypot(P, Q)})
    col = "S_kVA" if C.POTENCIA == "kVA" else "P_kW"
    total = tot[col].copy()

    band = pd.DataFrame(index=ancho.index)
    band["falta_registro"] = kw.isna().any(axis=1)

    # b) Substation outage: all TX at zero at the same time
    band["apagon"] = en_cero.all(axis=1)

    # c) Anomalies against the weekly profile
    z = _z_robusto_semanal(total.where(~band["apagon"]), C.VENTANA_PERFIL_SEMANAS, 7 * 96)
    normal = ~dias_especiales if dias_especiales is not None else True
    band["anom_baja"] = (z < -C.UMBRAL_Z_ROBUSTO) & normal   # trips, transfers to another substation
    band["anom_alta"] = (z > C.UMBRAL_Z_ROBUSTO) & normal    # possible transfers from another substation
    if dias_especiales is not None:                          # on holidays: only steps
        # Step threshold per substation (default 5000 kW)
        band["anom_baja"] |= _escalones(total.where(~band["apagon"]), dias_especiales,
                                        salto_kw=sub.get("salto_escalon_kw", 5000.0))

    # d) Assumed temporary transfers (periodos_excluidos of the substation)
    band["excluido"] = False
    for ini, fin, _ in sub["periodos_excluidos"]:
        band.loc[ini:fin, "excluido"] = True

    # e) Outages, drops, rises (if requested) and excluded periods are deleted;
    #    gaps <= 1 h are interpolated, long ones stay NaN
    borrar = band["apagon"] | band["anom_baja"] | band["excluido"]
    if C.EXCLUIR_ANOM_ALTA:
        borrar |= band["anom_alta"]
    limpio = pd.DataFrame({c: _interpolar_huecos_cortos(tot[c].where(~borrar),
                                                        C.MAX_HUECO_INTERPOLAR)
                           for c in tot.columns})
    limpio[band["excluido"]] = np.nan          # excluded periods are never interpolated
    band["interpolado"] = tot[col].where(~borrar).isna() & limpio[col].notna()
    band["invalido"] = limpio[col].isna()

    # f) N-1 events: one TX at zero while the other carries the whole load (in MVA)
    eventos = []
    for t in tx:
        otro = [o for o in tx if o != t][0]
        solo = en_cero[t] & ~en_cero[otro]
        for ini, fin, n in _rachas(solo):
            if n < 2:
                continue
            pico_mva = ancho.loc[ini:fin, f"{otro}_kVA"].max() / 1000
            pico_mw = ancho.loc[ini:fin, f"{otro}_kW"].max() / 1000
            onan, _, onaf2 = sub["placa_mva"][otro]
            eventos.append({"tx_fuera": t, "inicio": ini, "fin": fin, "horas": n / 4,
                            "pico_MW": round(pico_mw, 2), "pico_MVA": round(pico_mva, 2),
                            "pu_ONAN": round(pico_mva / onan, 2),
                            "pu_ONAF2": round(pico_mva / onaf2, 2)})
    eventos = pd.DataFrame(eventos)

    if verbose:
        print(f"\n--- Cleaning summary on {col} (15-min intervals) ---")
        print(band.sum().to_string())
        print(f"Valid: {100 * (1 - band['invalido'].mean()):.2f} %")
        fp = (tot["P_kW"] / tot["S_kVA"]).where(~borrar)
        print(f"Substation power factor: median {fp.median():.3f}, "
              f"1st percentile {fp.quantile(0.01):.3f}")
        print("\nLong gaps (> 1 h) that remain masked:")
        for ini, fin, n in _rachas(band["invalido"]):
            if n > C.MAX_HUECO_INTERPOLAR:
                print(f"  {ini} → {fin}  ({n / 4:.1f} h)")
        print("\nExcluded temporary transfers (periodos_excluidos):")
        for ini, fin, desc in sub["periodos_excluidos"]:
            print(f"  {ini} → {fin}: {desc}")
        print("Flagged, not excluded, transfers (periodos_marcados):")
        for ini, fin, desc in sub["periodos_marcados"]:
            print(f"  {ini} → {fin}: {desc}")
        accion = "excluded" if C.EXCLUIR_ANOM_ALTA else "flagged only"
        print(f"\nShort rises (transfers from another substation), {accion}:")
        for ini, fin, n in _rachas(band["anom_alta"]):
            if n >= 4:
                print(f"  {ini} → {fin}  ({n / 4:.1f} h), max {total[ini:fin].max() / 1000:.1f} "
                      f"{'MVA' if col == 'S_kVA' else 'MW'}")
    return limpio, band, eventos


def grafica_limpieza(ancho, band, ruta=None, sub=C.SUBESTACION):
    """
    Raw versus clean load (total S of TX1 + TX2, 15 min) and what was removed and why.
    (a) whole period: removed points are marked by type; transfers are shaded.
    (b) zoom on the week with the most removed intervals (outside the excluded periods),
        showing the event and the resulting series.
    """
    import matplotlib.pyplot as plt
    tx = sorted({c.split("_")[0] for c in ancho.columns})
    P = ancho[[f"{t}_kW" for t in tx]].sum(axis=1, min_count=len(tx))
    Q = ancho[[f"{t}_kVAR" for t in tx]].sum(axis=1, min_count=len(tx))
    cruda = np.hypot(P, Q) / 1000                                   # MVA
    borrar = band["apagon"] | band["anom_baja"] | band["excluido"]
    if C.EXCLUIR_ANOM_ALTA:
        borrar |= band["anom_alta"]
    limpia = _interpolar_huecos_cortos(cruda.where(~borrar), C.MAX_HUECO_INTERPOLAR)
    limpia[band["excluido"]] = np.nan
    tipos = [("apagon", "apagón (ambos TX en cero)", "k"),
             ("anom_baja", "caída (disparo o traspaso hacia otra S/E)", "C3"),
             ("anom_alta", "subida (traspaso desde otra S/E)", "C1")]
    caja = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)

    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6.6), gridspec_kw={"height_ratios": [1.3, 1]})
    a.plot(cruda.index, cruda, color="0.7", lw=0.3, label="cruda", rasterized=True)
    a.plot(limpia.index, limpia, color="C0", lw=0.3, label="limpia", rasterized=True)
    for col, nombre, color in tipos:
        m = band[col] & ~band["excluido"] & cruda.notna()
        if m.any():
            a.plot(cruda.index[m], cruda[m], ".", ms=2.5, color=color,
                   label=f"{nombre}: {m.sum() / 4:.0f} h")
    tr = a.get_xaxis_transform()
    for ini, fin, _ in sub["periodos_excluidos"]:
        i, f_ = pd.Timestamp(ini), pd.Timestamp(fin)
        a.axvspan(i, f_, color="C3", alpha=0.10, lw=0)
        if f_ - i >= pd.Timedelta(days=14):          # events of a few days are only shaded
            a.text(i + (f_ - i) / 2, 0.04, "traspaso\nexcluido", transform=tr, ha="center",
                   fontsize=7, color="0.3", bbox=caja)
    for ini, fin, _ in sub["periodos_marcados"]:
        i, f_ = pd.Timestamp(ini), pd.Timestamp(fin)
        a.axvspan(i, f_, color="0.5", alpha=0.12, lw=0)
        a.text(i + (f_ - i) / 2, 0.04, "traspaso marcado\n(se conserva)", transform=tr,
               ha="center", fontsize=7, color="0.3", bbox=caja)
    validos = 100 * limpia.notna().mean()
    a.set_title(f"{sub['nombre']} — carga total cruda y limpia (15 min); "
                f"válidos {validos:.1f} %")
    a.set_ylabel("MVA"); a.grid(alpha=0.3)
    leg = a.legend(fontsize=7.5, loc="upper left", ncol=2, markerscale=3)
    for l in leg.get_lines()[:2]:
        l.set_linewidth(2)
    a.set_xlim(cruda.index[0], cruda.index[-1])
    a.set_ylim(-2, cruda.max() * 1.28)               # room at the top for the legend
    import graficos as G
    G.eje_meses(a)
    a.xaxis.set_major_locator(__import__('matplotlib.dates').dates.MonthLocator(bymonth=[1, 7]))

    # (b) the week with the most removed intervals outside the excluded periods
    quitado = (borrar & ~band["excluido"] & cruda.notna()).resample("W-MON").sum()
    fin_sem = quitado.idxmax()
    i0, i1 = fin_sem - pd.Timedelta(days=7), fin_sem
    b.plot(cruda[i0:i1].index, cruda[i0:i1], color="0.6", lw=1, label="cruda")
    b.plot(limpia[i0:i1].index, limpia[i0:i1], color="C0", lw=1.4, label="limpia")
    interp = band["interpolado"][i0:i1]
    if interp.any():
        b.plot(limpia[i0:i1][interp].index, limpia[i0:i1][interp], "o", ms=3, mfc="none",
               color="C0", label="interpolado (hueco ≤ 1 h)")
    for col, nombre, color in tipos:
        m = band[col][i0:i1] & cruda[i0:i1].notna()
        if m.any():
            b.plot(cruda[i0:i1][m].index, cruda[i0:i1][m], ".", ms=4, color=color,
                   label=nombre.split(" (")[0] + " (quitado)")
    import matplotlib.dates as mdates
    from matplotlib.ticker import FuncFormatter
    dias = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
    meses = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
    b.xaxis.set_major_locator(mdates.DayLocator())
    b.xaxis.set_major_formatter(FuncFormatter(lambda x, _: (lambda d: f"{dias[d.weekday()]} "
        f"{d.day:02d}-{meses[d.month - 1]}")(mdates.num2date(x))))
    b.set_title(f"Acercamiento: semana con más intervalos quitados "
                f"({i0.day}-{meses[i0.month - 1]}-{i0:%Y})", fontsize=10)
    b.set_ylabel("MVA"); b.grid(alpha=0.3); b.legend(fontsize=7.5, loc="upper left", ncol=2)
    b.set_xlim(i0, i1)
    plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()


# =============================================================================
# 3. WEATHER (NASA POWER, hourly, UTC)
# =============================================================================
def indice_calor_C(T, HR):
    """Heat index (Rothfusz/NOAA) in °C from T (°C) and RH (%)."""
    F = T * 9 / 5 + 32
    hi = (-42.379 + 2.04901523 * F + 10.14333127 * HR - 0.22475541 * F * HR
          - 6.83783e-3 * F**2 - 5.481717e-2 * HR**2 + 1.22874e-3 * F**2 * HR
          + 8.5282e-4 * F * HR**2 - 1.99e-6 * F**2 * HR**2)
    hi = np.where(F < 80, F, hi)       # the formula only applies in hot conditions
    return (hi - 32) * 5 / 9


def leer_meteo(sub, dir_datos=C.DIR_DATOS, idx=None):
    """Weather in local time on the index idx (15 min by default; at 1 h it stays native)."""
    archivos = sub["archivo_meteo"]
    if isinstance(archivos, str):
        archivos = [archivos]
    # sep=None detects whether the file uses ';' (2025) or ',' (2026)
    m = pd.concat([pd.read_csv(dir_datos / f, sep=None, engine="python") for f in archivos],
                  ignore_index=True)
    m = m.drop_duplicates(["anio", "mes", "dia", "hora"], keep="last")
    # The date is built from the numeric columns (safer than the text)
    utc = pd.to_datetime(dict(year=m.anio, month=m.mes, day=m.dia, hour=m.hora))
    m.index = utc + pd.Timedelta(hours=C.DESFASE_METEO_HORAS)   # UTC → local time
    m = m.rename(columns={"temp_2m_C": "temp", "humedad_relativa_2m_pct": "hum",
                          "GHI_W_m2": "ghi", "cobertura_nubes_pct": "nubes",
                          "precipitacion_mm": "lluvia", "vel_viento_10m_m_s": "viento"})
    h = m[["temp", "hum", "ghi", "nubes", "lluvia", "viento"]].copy()
    h = h[~h.index.duplicated(keep="last")].sort_index()

    # Gaps: NASA POWER publishes irradiance and cloud cover months late (e.g. Sep–Oct 2026
    # come empty). They are filled with the CLIMATOLOGY of the same month and hour (mean of
    # the available years) and flagged in 'meteo_imputada'.
    rejilla = pd.date_range(h.index.min().floor("D"),
                            pd.Timestamp(C.FECHA_FIN).ceil("D"), freq="h")
    h = h.reindex(rejilla)
    faltante = h.isna()
    clima = h.groupby([h.index.month, h.index.hour]).transform("mean")
    h = h.fillna(clima)
    h["meteo_imputada"] = faltante.any(axis=1).astype(float)
    dias = faltante.any(axis=1).loc[C.FECHA_INICIO:C.FECHA_FIN]
    if dias.any():
        tramos = dias[dias].index.normalize().unique()
        vars_imp = faltante.loc[C.FECHA_INICIO:C.FECHA_FIN].any()
        print(f"Weather: {int(dias.sum())} hours with some variable imputed from climatology "
              f"({tramos.min().date()} → {tramos.max().date()}); "
              f"variables: {', '.join(vars_imp[vars_imp].index)}")

    # Derived variables, computed on an hourly basis
    h["ind_calor"] = indice_calor_C(h["temp"].values, h["hum"].values)
    h["temp_ewm_3h"] = h["temp"].ewm(halflife=3).mean()     # fast thermal inertia
    h["temp_ewm_24h"] = h["temp"].ewm(halflife=24).mean()   # 1-day inertia
    h["temp_ewm_72h"] = h["temp"].ewm(halflife=72).mean()   # 3-day inertia
    h["lluvia_24h"] = h["lluvia"].rolling(24, min_periods=1).sum()

    # Hourly → requested index: at 15 min it is interpolated linearly; at 1 h it matches exactly
    if idx is None:
        idx = pd.date_range(C.FECHA_INICIO, C.FECHA_FIN, freq="15min")
    q = h.reindex(h.index.union(idx)).interpolate(method="time").reindex(idx)
    q.index.name = "fecha"
    return q.drop(columns=["lluvia"])


# =============================================================================
# 4. CUSTOMERS (monthly → 15 min)
# =============================================================================
def leer_clientes(sub, dir_datos=C.DIR_DATOS, idx=None):
    """
    Monthly active customers of the substation (sum of its feeders), interpolated to the
    index idx. Accepts the 2026 customers and PV workbook (sheet Clientes_circuito: Mes, Circuito,
    Clientes_activos, Subestacion) or the earlier file (MONTH-YEAR, COUNT_NAC, SUBSTATION).
    """
    hoja = sub.get("hoja_clientes", 0)
    c = pd.read_excel(dir_datos / sub["archivo_clientes"], sheet_name=hoja)
    if "MONTH-YEAR" in c.columns:                       # earlier format
        c = c[c["SUBSTATION"] == sub["nombre"]]
        mens = c.groupby("MONTH-YEAR")["COUNT_NAC"].sum()
        mens.index = pd.to_datetime(mens.index, format="%m-%Y")
    else:                                               # 2026 workbook
        c = c[c["Subestacion"].map(_normalizar) == _normalizar(sub["nombre"])]
        mens = c.groupby(pd.to_datetime(c["Mes"]))["Clientes_activos"].sum()
    mens = mens.sort_index()
    if idx is None:
        idx = pd.date_range(C.FECHA_INICIO, C.FECHA_FIN, freq="15min")
    s = (mens.reindex(mens.index.union(idx)).interpolate(method="time")
             .ffill().reindex(idx))
    s.index.name = "fecha"
    return s.rename("N_clientes")


# =============================================================================
# 4b. DISTRIBUTED GENERATION (behind-the-meter PV)
# =============================================================================
def _normalizar(texto):
    """Upper case without accents, spaces or underscores ('San José' = 'SAN_JOSE')."""
    import unicodedata
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return t.upper().replace(" ", "").replace("_", "")


def capacidad_fv_mensual(sub, dir_datos=C.DIR_DATOS):
    """
    Cumulative installed PV capacity (kW) at the end of each month for the substation.
    - 2026 workbook (sheet Serie_Mensual_TX): already monthly per transformer; summed.
    - earlier PV file (sheet Integracion): one row per installation; accumulated per month.
    Totals only: the files contain personal data that is not stored.
    """
    g = pd.read_excel(dir_datos / sub["archivo_gd"], sheet_name=sub["hoja_gd"])
    g.columns = [str(col).strip() for col in g.columns]
    fin = pd.Timestamp(C.FECHA_FIN).to_period("M").to_timestamp("M")
    if "FV kW acumulados" in g.columns:                         # 2026 workbook, monthly
        g = g[g["Subestacion"].map(_normalizar) == _normalizar(sub["nombre_gd"])]
        mes = pd.to_datetime(g["Mes"]).dt.to_period("M").dt.to_timestamp("M")
        kw = g.groupby(mes)["FV kW acumulados"].sum()
        n = g.groupby(mes)["FV clientes acumulados"].sum()
        meses = pd.date_range(kw.index.min(), max(fin, kw.index.max()), freq="ME")
        kw, n = kw.reindex(meses).ffill(), n.reindex(meses).ffill()
        return pd.DataFrame({"kW_nuevos": kw.diff().fillna(kw.iloc[0]),
                             "instalaciones_nuevas": n.diff().fillna(n.iloc[0]),
                             "kW_instalados": kw, "instalaciones": n})
    g = g[g["SUBESTACIÓN"].map(_normalizar) == _normalizar(sub["nombre_gd"])]   # earlier PV file
    kw = pd.to_numeric(g["Capacidad de la Fuente de Generación (kW)"], errors="coerce")
    fecha = pd.to_datetime(g["Fecha de ingreso en sistema"], errors="coerce")
    mes = fecha.dt.to_period("M").dt.to_timestamp("M")           # last day of the month
    meses = pd.date_range(mes.min(), fin, freq="ME")
    nuevas_kw = kw.groupby(mes).sum().reindex(meses, fill_value=0.0)
    nuevas_n = kw.groupby(mes).size().reindex(meses, fill_value=0)
    return pd.DataFrame({"kW_nuevos": nuevas_kw, "instalaciones_nuevas": nuevas_n,
                         "kW_instalados": nuevas_kw.cumsum(),
                         "instalaciones": nuevas_n.cumsum()})


def leer_gd(sub, dir_datos=C.DIR_DATOS, idx=None, verbose=True):
    """
    PV capacity (kW) at each instant of idx from the MONTHLY capacity: the cumulative
    value at the end of each month is interpolated linearly in time (like the monthly
    customers).
    """
    mens = capacidad_fv_mensual(sub, dir_datos)["kW_instalados"]
    mens.index = mens.index + pd.Timedelta(hours=23)              # end of the month
    if idx is None:
        idx = pd.date_range(C.FECHA_INICIO, C.FECHA_FIN, freq="15min")
    s = (mens.reindex(mens.index.union(idx)).interpolate(method="time")
             .ffill().bfill().fillna(0.0).reindex(idx))
    if verbose:
        print(f"\nPV of {sub['nombre_gd']} (monthly capacity): {s.iloc[0]:,.0f} kW at the start "
              f"and {s.iloc[-1]:,.0f} kW at the end of the period")
    s.index.name = "fecha"
    return s.rename("fv_kw")


def tabla_fv_mensual(df, sub=C.SUBESTACION, dir_datos=C.DIR_DATOS):
    """
    Monthly summary of the PV contribution to the substation:
      capacity (kW), estimated PV production (MWh) = Σ PR_FV × kW × GHI/1000,
      measured energy (MWh) and % of the gross load covered by PV.
    Valid hours only.
    """
    cap = capacidad_fv_mensual(sub, dir_datos)
    v = df[df["valido"]]
    paso_h = pd.Timedelta(C.FRECUENCIA) / pd.Timedelta("1h")
    fv_mwh = (C.PR_FV * v["fv_gen"] * paso_h / 1000).resample("ME").sum()
    med_mwh = (v["P_kW"] * paso_h / 1000).resample("ME").sum()
    horas = v["P_kW"].resample("ME").count() * paso_h
    t = pd.DataFrame({"kW_instalados": cap["kW_instalados"].reindex(fv_mwh.index),
                      "FV_estimada_MWh": fv_mwh, "medida_MWh": med_mwh,
                      "horas_validas": horas})
    t["FV_%_de_carga_bruta"] = 100 * t["FV_estimada_MWh"] / (t["medida_MWh"] + t["FV_estimada_MWh"])
    t["kWh_por_kW_instalado"] = 1000 * t["FV_estimada_MWh"] / t["kW_instalados"]
    return t.round(1)


# =============================================================================
# 5. PANAMA CALENDAR
# =============================================================================
def _feriados_panama(anios):
    fer = holidays.PA(years=anios)
    oficiales = {pd.Timestamp(d): n for d, n in fer.items()}
    puentes = {d for d, n in oficiales.items() if "puente" in n.lower()}
    periodos = {"carnaval": set(), "semana_santa": set(),
                "fiestas_patrias": set(), "navidad_anio_nuevo": set(),
                "temporada_compras": set()}
    for a in anios:
        pascua = pd.Timestamp(easter(a))
        ceniza = pascua - pd.Timedelta(days=46)
        periodos["carnaval"] |= set(pd.date_range(ceniza - pd.Timedelta(days=4), ceniza))
        # Maundy Thursday → Easter Sunday (the weekend also drops)
        periodos["semana_santa"] |= set(pd.date_range(pascua - pd.Timedelta(days=3), pascua))
        periodos["fiestas_patrias"] |= set(pd.date_range(f"{a}-11-03", f"{a}-11-10"))
        periodos["navidad_anio_nuevo"] |= set(pd.date_range(f"{a}-12-24", f"{a}-12-31"))
        periodos["navidad_anio_nuevo"].add(pd.Timestamp(f"{a}-01-01"))
        # Shopping season: from Black Friday (Friday after the 4th Thursday of November)
        # to 23 December. In S-HC the afternoon load rises because of the malls.
        jueves = pd.date_range(f"{a}-11-01", f"{a}-11-30", freq="W-THU")[3]
        periodos["temporada_compras"] |= set(pd.date_range(jueves + pd.Timedelta(days=1),
                                                           f"{a}-12-23"))
    return oficiales, puentes, periodos


def _vacaciones_aprox(anios):
    """
    School holidays for the years not covered by config.VACACIONES_ESCOLARES (projection),
    with the 2022–2026 pattern: year-end break from the Friday between 11 and 17 Dec to the
    Sunday between 28-Feb and 6-Mar, and Monday-to-Friday breaks in the last week of May
    and the first week of September.
    """
    cubiertos = {pd.Timestamp(i).year for i, _ in C.VACACIONES_ESCOLARES}
    out = []
    for a in anios:
        if a in cubiertos:
            continue
        ini = [d for d in pd.date_range(f"{a}-12-11", f"{a}-12-17") if d.dayofweek == 4][0]
        fin = [d for d in pd.date_range(f"{a + 1}-02-28", f"{a + 1}-03-06")
               if d.dayofweek == 6][0]
        out.append((ini, fin))
        for desde, hasta in ((f"{a}-05-25", f"{a}-05-31"), (f"{a}-08-31", f"{a}-09-06")):
            lun = [d for d in pd.date_range(desde, hasta) if d.dayofweek == 0][0]
            out.append((lun, lun + pd.Timedelta(days=4)))
    return out


def variables_calendario(idx):
    dias = idx.normalize()
    anios = sorted(set(idx.year) | {idx.year.min() - 1, idx.year.max() + 1})
    oficiales, puentes, periodos = _feriados_panama(anios)

    cal = pd.DataFrame(index=idx)
    hora = idx.hour + idx.minute / 60
    cal["hora_sin"] = np.sin(2 * np.pi * hora / 24)
    cal["hora_cos"] = np.cos(2 * np.pi * hora / 24)
    cal["dsem_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    cal["dsem_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    cal["danio_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    cal["danio_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)
    cal["sabado"] = (idx.dayofweek == 5).astype(float)
    cal["domingo"] = (idx.dayofweek == 6).astype(float)

    es_fer = dias.isin(list(oficiales))
    cal["feriado"] = es_fer.astype(float)
    cal["puente"] = dias.isin(list(puentes)).astype(float)
    cal["vispera_feriado"] = (dias + pd.Timedelta(days=1)).isin(list(oficiales)).astype(float)
    for nombre, fechas in periodos.items():
        cal[nombre] = dias.isin(list(fechas)).astype(float)

    vac = np.zeros(len(idx), dtype=bool)
    for ini, fin in C.VACACIONES_ESCOLARES + _vacaciones_aprox(anios):
        vac |= (dias >= ini) & (dias <= fin)
    cal["vacaciones_escolares"] = vac.astype(float)

    # Payday (quincena): day 15 and last day of the month; on a weekend or holiday, the previous working day
    dias_unicos = pd.date_range(dias.min(), dias.max(), freq="D")
    habil = lambda d: d.dayofweek < 5 and d not in oficiales
    pagos = set()
    for d in dias_unicos[(dias_unicos.day == 15) | dias_unicos.is_month_end]:
        while not habil(d):
            d -= pd.Timedelta(days=1)
        pagos.add(d)
    cal["quincena"] = dias.isin(list(pagos)).astype(float)
    return cal


# =============================================================================
# 6. FINAL DATASET
# =============================================================================
# Role of each column inside the TFT
COL_OBJETIVO = "u"                              # kVA (or kW) per customer
COL_SOLO_PASADO = ["u"]                         # only known up to "now"
COL_METEO = ["temp", "hum", "ghi", "nubes", "viento", "ind_calor",
             "temp_ewm_3h", "temp_ewm_24h", "temp_ewm_72h", "lluvia_24h"]
COL_CALENDARIO = ["hora_sin", "hora_cos", "dsem_sin", "dsem_cos", "danio_sin",
                  "danio_cos", "sabado", "domingo", "feriado", "puente",
                  "vispera_feriado", "carnaval", "semana_santa", "fiestas_patrias",
                  "navidad_anio_nuevo", "temporada_compras", "vacaciones_escolares", "quincena"]
COL_LAG = ["u_lag_semana"]                      # u of 7 days ago: known for H <= 7 days
# Behind-the-meter PV. With CARGA_BRUTA = True the network does not need them (PV was
# already added to the load); with False they enter as covariates (risk of extrapolating).
COL_FV = [] if C.CARGA_BRUTA else ["fv_kw", "fv_gen"]
COL_CONOCIDAS = COL_METEO + COL_FV + COL_CALENDARIO + COL_LAG
# Groups removed in the ablation study (how much does each contribute to the network?)
GRUPOS_ABLACION = {
    "cultural": ["feriado", "puente", "vispera_feriado", "carnaval", "semana_santa",
                 "fiestas_patrias", "navidad_anio_nuevo", "temporada_compras",
                 "vacaciones_escolares", "quincena"],
    "clima": COL_METEO,
    "rezago": COL_LAG,
}
# Projection mode: no observed load (neither u nor its lag); weather and calendar only
COL_PROYECCION = COL_METEO + COL_CALENDARIO
# Columns that are standardised (cyclic and binary ones are already on scale)
COL_A_ESCALAR = ["u", "u_lag_semana"] + COL_METEO + COL_FV


def columnas_a_escalar():
    """With local scaling, u and u_lag_semana are scaled inside each window (ventanas.py)."""
    if getattr(C, "ESCALADO", "global") == "local":
        return COL_METEO + COL_FV
    return COL_A_ESCALAR


def construir_dataset(sub=C.SUBESTACION, dir_datos=C.DIR_DATOS, verbose=True):
    """
    1) Cleaning at 15 min.  2) PV: estimated generation and, if CARGA_BRUTA, gross load
    = measured load + PV.  3) If FRECUENCIA = "1h": hourly mean + 15-min maximum of each
    hour (carga_max15).  4) Weather, customers and calendar at the model resolution.

    Load columns (kVA or kW according to config.POTENCIA):
      carga_neta  → what the transformer measures (net load)
      fv_ac       → estimated PV generation in the same unit
      carga       → what the network learns (gross if CARGA_BRUTA, otherwise = net)
    """
    ancho = leer_medidores(sub, dir_datos, verbose)
    cal15 = variables_calendario(ancho.index)
    especiales = cal15[["feriado", "puente", "vispera_feriado", "carnaval", "semana_santa",
                        "fiestas_patrias", "navidad_anio_nuevo",
                        "temporada_compras"]].max(axis=1) > 0
    carga, band, eventos = limpiar_carga(ancho, sub, especiales, verbose)

    # --- PV and load at 15 min ------------------------------------------------
    c15 = carga.copy()
    met15 = leer_meteo(sub, dir_datos, c15.index)
    c15["fv_kw"] = leer_gd(sub, dir_datos, c15.index, verbose)
    fv_p = C.PR_FV * c15["fv_kw"] * met15["ghi"] / 1000.0          # estimated PV kW
    if C.POTENCIA == "kVA":
        c15["carga_neta"] = c15["S_kVA"]
        # gross S = √((P + PV)² + Q²): PV only contributes active power
        bruta = np.hypot(c15["P_kW"] + fv_p, c15["Q_kVAR"])
        c15["fv_ac"] = fv_p * C.FP_REFERENCIA                      # equivalent kVA
    else:
        c15["carga_neta"] = c15["P_kW"]
        bruta = c15["P_kW"] + fv_p
        c15["fv_ac"] = fv_p
    c15["carga"] = bruta if C.CARGA_BRUTA else c15["carga_neta"]
    ok15 = c15["carga"].notna()

    # --- Model resolution -----------------------------------------------------
    if C.FRECUENCIA == "15min":
        cg = c15
        cg["carga_max15"] = cg["carga"]
        cg["neta_max15"] = cg["carga_neta"]
    else:
        r = c15.resample(C.FRECUENCIA)          # label 10:00 = quarters 10:00–10:45
        cg = r.mean()
        cg["carga_max15"] = c15["carga"].resample(C.FRECUENCIA).max()
        cg["neta_max15"] = c15["carga_neta"].resample(C.FRECUENCIA).max()
        n_ok = ok15.resample(C.FRECUENCIA).sum()
        ok = n_ok == n_ok.max()                  # valid only if all its quarters are
        cols_carga = [col for col in cg.columns if col != "fv_kw"]
        cg.loc[~ok, cols_carga] = np.nan
    idx = cg.index

    cli = leer_clientes(sub, dir_datos, idx)
    met = leer_meteo(sub, dir_datos, idx)
    cal = variables_calendario(idx)
    df = pd.concat([cg, cli, met, cal], axis=1)
    df["fv_kw"] = leer_gd(sub, dir_datos, idx, verbose=False)
    df["fv_gen"] = df["fv_kw"] * df["ghi"] / 1000.0     # potential (without PR), for analysis
    # Flagged (not excluded) temporary transfers. Not a network input; used in the projection.
    df["traspaso_marcado"] = 0
    for ini, fin, _ in sub["periodos_marcados"]:
        df.loc[ini:fin, "traspaso_marcado"] = 1

    df["u"] = df["carga"] / df["N_clientes"]          # kVA (or kW) per customer
    # u of 7 days ago; if that instant was invalid, the one of 14 days ago is used
    pasos_dia = C.PASOS_POR_DIA
    df["u_lag_semana"] = df["u"].shift(7 * pasos_dia).fillna(df["u"].shift(14 * pasos_dia))
    df["valido"] = df[["u", "u_lag_semana"]].notna().all(axis=1)

    if verbose:
        tipo = "GROSS (measured + estimated PV)" if C.CARGA_BRUTA else "NET (measured)"
        print(f"\nDataset at {C.FRECUENCIA}: {df.shape[0]} rows × {df.shape[1]} columns, "
              f"{df['valido'].mean() * 100:.2f} % valid rows. The network learns the {tipo} load"
              f" with PR_FV = {C.PR_FV}.")
    return df, ancho, band, eventos


def factores_pico(df):
    """
    Peak factor = daily 15-min peak / daily peak of the hourly mean.
    Used to turn the projected hourly peak into a 15-min peak (capacity).
    Returns a table per year and season (dry Dec–Apr, rainy May–Nov).
    """
    d = df[df["carga"].notna()]
    dia = pd.DataFrame({"pico_15min": d["carga_max15"].resample("D").max(),
                        "pico_horario": d["carga"].resample("D").max()}).dropna()
    dia["factor"] = dia["pico_15min"] / dia["pico_horario"]
    dia["anio"] = dia.index.year
    dia["estacion"] = np.where(dia.index.month.isin(C.MESES_ESTACION_SECA), "seca", "lluviosa")
    tabla = dia.groupby(["anio", "estacion"])["factor"].agg(
        dias="count", mediana="median", p95=lambda x: x.quantile(0.95), maximo="max")
    anual = dia.groupby("anio").apply(
        lambda g: g["pico_15min"].max() / g["pico_horario"].max()).rename("factor_pico_anual")
    return tabla.round(3), anual.round(3)


# =============================================================================
# 7. NORMALISATION (z-score fitted ONLY on training data)
# =============================================================================
class Escalador:
    """
    x_scaled = (x - mean) / sd, with mean and sd from training ONLY. Saved as JSON.
    In "local" mode, the target u is not scaled here but inside each window.
    """

    def __init__(self, columnas=None, modo=None):
        self.modo = modo or getattr(C, "ESCALADO", "global")   # "local" or "global"
        self.columnas = list(columnas) if columnas is not None else columnas_a_escalar()
        self.media, self.desv = {}, {}

    def ajustar(self, df_entreno):
        for c in self.columnas:
            self.media[c] = float(df_entreno[c].mean())
            self.desv[c] = float(df_entreno[c].std()) or 1.0
        return self

    def transformar(self, df):
        out = df.copy()
        for c in self.columnas:
            out[c] = (out[c] - self.media[c]) / self.desv[c]
        return out

    def invertir_objetivo(self, y, col=COL_OBJETIVO):
        return y * self.desv[col] + self.media[col]

    def guardar(self, ruta):
        json.dump({"modo": self.modo, "media": self.media, "desv": self.desv},
                  open(ruta, "w"), indent=2)

    @classmethod
    def cargar(cls, ruta):
        d = json.load(open(ruta))
        e = cls(list(d["media"]), modo=d.get("modo", "global"))
        e.media, e.desv = d["media"], d["desv"]
        return e
