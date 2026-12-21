"""
proyeccion.py — From the monthly level (ETS) and the hourly shape (network) to peaks and loading.

    u_hour = (1 + network(weather, calendar)) × u_month(ETS)   [kVA per customer]
    gross  = u_hour × customers_month / 1000                    [MVA]
    net    = gross − PR × PV_capacity × GHI/1000 × PF / 1000    [MVA]
    peak   = yearly maximum of the hourly curve × peak factor (15 min)

Steps (one function each):
  1. covariables      weather of an observed year (scenario) + future calendar
  2. forma_relativa   the projection network (seed ensemble) gives u/level − 1 per hour
  3. curvas           × ETS level and customers → gross and net MVA (P10/P50/P90)
  4. picos_anuales    yearly gross and net peak; P50 is multiplied by the extreme factor k
                      calibrated on VALIDATION (factor_extremo)
  4b. verificar_k     bootstrap of validation residuals (Hyndman and Fan, 2010): the
                      distribution of the simulated yearly peak supports k and gives the
                      probability of exceeding the alert
  5. prueba_pico      ETS and network with data up to 2024 → peaks of 2025–Aug 2026 vs. actual
  6. cargabilidad     p.u. of the total ONAF2 capacity (utility criterion; firm N-1 as a
                      complement); year of the early alert (80 %) and of the limit (100 %)
Plot labels and the labels written to the CSV tables are kept in Spanish.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config as C
import datos as D
import ventanas as V
import ets as T
import evaluacion as E

ETAPAS = {"ONAN": 0, "ONAF1": 1, "ONAF2": 2}


# ============================================================================
# 1. Covariates
# ============================================================================
def clima_de_anio(df, fechas, anio):
    """Weather of the observed year 'anio' mapped onto 'fechas' (same month, day and hour; 29-Feb → 28-Feb)."""
    src = df.loc[str(anio), D.COL_METEO]
    src = src.groupby(src.index.strftime("%m-%d %H")).first()
    clave = pd.Index(pd.DatetimeIndex(fechas).strftime("%m-%d %H")).str.replace("02-29", "02-28")
    out = src.reindex(clave)
    out.index = fechas
    return out


def covariables(df, esc, inicio, fin, anio_clima=None):
    """
    Hourly table of [start − L, end] with weather and calendar, already scaled.
    anio_clima=None uses the observed weather (for the peak test).
    Returns (scaled table, unscaled GHI in W/m²).
    """
    f = pd.date_range(pd.Timestamp(inicio) - pd.Timedelta(hours=C.PASOS_HISTORIA),
                      pd.Timestamp(fin), freq=C.FRECUENCIA)
    met = df.loc[f, D.COL_METEO] if anio_clima is None else clima_de_anio(df, f, anio_clima)
    tab = pd.concat([met, D.variables_calendario(f)], axis=1)
    return esc.transformar(tab), tab["ghi"]


# ============================================================================
# 2. Relative hourly shape (projection network)
# ============================================================================
def forma_relativa(modelos, tab_esc, cols_k, id_estatico=C.SUBESTACION["id_estatico"]):
    """
    Predicts u/level − 1 (P10, P50, P90) for each complete day of the table, averaging the
    models (ensemble). Returns an hourly DataFrame from 'inicio'.
    """
    L, H = C.PASOS_HISTORIA, C.PASOS_HORIZONTE
    Xk = np.nan_to_num(tab_esc[cols_k].to_numpy(np.float32))
    n = len(Xk)
    idx = np.arange(0, n - L - H + 1, H)                       # one day per window, 00:00
    ds = V.crear_dataset(np.zeros((n, 0), np.float32), Xk, np.zeros(n, np.float32), idx,
                         id_estatico, local=False, cols_k=cols_k)
    pred = np.mean([m.predict(ds, verbose=0) for m in modelos], axis=0)   # (days, H, Q)
    filas = (idx[:, None] + L + np.arange(H)[None, :]).ravel()
    return pd.DataFrame(pred.reshape(-1, pred.shape[-1]), index=tab_esc.index[filas],
                        columns=["P10", "P50", "P90"])


# ============================================================================
# 3. Gross and net curves
# ============================================================================
def capacidad_fv(df, fechas, escenario=C.ESCENARIO_FV):
    """Installed PV kW: observed yearly additions (min / mean / max), linear from the last data point."""
    fv = df["fv_kw"].resample("MS").mean().dropna()
    a = T.altas_anuales(fv)[escenario]
    ult = fv.index[-1]
    f = pd.DatetimeIndex(fechas)
    meses = (f.year - ult.year) * 12 + (f.month - ult.month)
    return pd.Series(fv.iloc[-1] + a * np.maximum(meses, 0) / 12.0, index=f)


def curvas(rel, nivel_mes, fv_kw=0.0, ghi=0.0):
    """
    rel: relative hourly shape (P10/P50/P90). nivel_mes: monthly DataFrame with u and N.
    Returns (gross, net) in MVA per hour and quantile.
    """
    mes = rel.index.to_period("M").to_timestamp()
    base = (nivel_mes["u"].reindex(mes).to_numpy()
            * nivel_mes["N"].reindex(mes).to_numpy() / 1000.0)            # mean MVA
    bruta = (1.0 + rel).mul(base, axis=0)
    fp = C.FP_REFERENCIA if C.POTENCIA == "kVA" else 1.0
    fv_mva = C.PR_FV * np.asarray(fv_kw) * np.asarray(ghi) / 1000.0 * fp / 1000.0
    neta = bruta.sub(fv_mva, axis=0) if np.ndim(fv_mva) else bruta - fv_mva
    return bruta, neta


# ============================================================================
# 4. Yearly peaks
# ============================================================================
def factor_extremo(carpetas, nombre=C.SUBESTACION["nombre"]):
    """
    k = monthly median of (actual peak / peak of the P50 curve) on VALIDATION 2025, with the
    actual level of each month (projection network, seed ensemble).
    Why: the P50 curve is the "typical" load of each hour; the monthly maximum occurs at the
    most extreme hour, which lies above the typical one. The maximum of the median
    underestimates the actual maximum (extreme-value effect). It is calibrated on
    validation, like the intervals; the median resists atypical months (Oct-2025).
    """
    e = E.ensamble([E.leer_pronosticos(c, nombre, "validacion") for c in carpetas])
    uni = e.columns[0].split("_")[-1]
    mx = e.resample("MS").max().dropna()
    return float((mx[f"real_{uni}"] / mx[f"P50_{uni}"]).median())


def picos_anuales(bruta, neta, factor_pico=1.0, k=1.0, firme=None):
    """
    Yearly 15-min peak (× peak factor) of the P50 and P90 quantiles, gross and net.
    P50 is also multiplied by the extreme factor k (expected peak); P90 is not.
    With 'firme' (MVA), it also counts the HOURS of the year in which the load exceeds the
    firm N-1 capacity of the substation itself: hours in which, if one TX trips, the other
    is not enough (exposure without N-1). P50 = typical day (lower bound); P90 = upper bound.
    """
    a = bruta.index.year
    out = pd.DataFrame({
        "pico_bruto_P50": bruta["P50"].groupby(a).max() * factor_pico * k,
        "pico_bruto_P90": bruta["P90"].groupby(a).max() * factor_pico,
        "pico_neto_P50": neta["P50"].groupby(a).max() * factor_pico * k,
        "pico_neto_P90": neta["P90"].groupby(a).max() * factor_pico,
        "hora_pico_bruto": bruta["P50"].groupby(a).idxmax().dt.hour,
        "hora_pico_neto": neta["P50"].groupby(a).idxmax().dt.hour,
        "meses": bruta["P50"].groupby(a).apply(lambda s: s.index.month.nunique())})
    out["brecha_FV"] = out["pico_bruto_P50"] - out["pico_neto_P50"]
    if firme:
        for nom, curva in (("bruta", bruta), ("neta", neta)):
            for q in ("P50", "P90"):
                out[f"horas_sin_N1_{nom}_{q}"] = (curva[q] * factor_pico > firme).groupby(a).sum()
    out.index.name = "anio"
    return out


def proyectar_picos(modelos, df, esc, cols_k, mensuales, anios_clima=C.ANIOS_CLIMA,
                    escenario_fv=C.ESCENARIO_FV, factor_pico=None, k=1.0, devolver_formas=False):
    """
    mensuales: {level scenario: monthly DataFrame from ets.proyectar (u_P50, N)}.
    The network shape depends only on weather and calendar, so it is predicted once per
    weather year and combined with each level scenario.
    Returns a long table (scenario, weather year, year, peaks) and, with
    devolver_formas=True, also {weather year: relative hourly shape} for the
    verification of k without predicting again.
    """
    if factor_pico is None:
        factor_pico = float(D.factores_pico(df)[1].max())       # the largest observed
    firme = capacidades()["firme_N1"]
    primero = next(iter(mensuales.values()))
    inicio, fin = primero.index[0], primero.index[-1] + pd.offsets.MonthEnd() + pd.Timedelta(hours=23)
    filas, formas = [], {}
    for ac in anios_clima:
        tab, ghi = covariables(df, esc, inicio, fin, ac)
        rel = forma_relativa(modelos, tab, cols_k)
        formas[ac] = rel
        fv = capacidad_fv(df, rel.index, escenario_fv)
        for nom, men in mensuales.items():
            nivel = pd.DataFrame({"u": men["u_P50"], "N": men["N"]})
            bru, net = curvas(rel, nivel, fv.to_numpy(), ghi.loc[rel.index].to_numpy())
            p = picos_anuales(bru, net, factor_pico, k, firme)
            p["escenario"], p["anio_clima"] = nom, ac
            filas.append(p.reset_index())
        print(f"  weather year {ac}: done")
    tabla = pd.concat(filas, ignore_index=True)
    tabla["factor_pico"], tabla["factor_extremo"] = factor_pico, k
    return (tabla, formas) if devolver_formas else tabla


def dias_con_eventos(sub=C.SUBESTACION):
    """Days with documented network events (config: eventos_red of the substation)."""
    return {pd.Timestamp(f).normalize() for f, _ in sub.get("eventos_red", [])}


def sin_eventos(df, sub=C.SUBESTACION):
    """The organic (vegetative) history: 15-min load without the days with network events."""
    fuera = df.index.normalize().isin(list(dias_con_eventos(sub)))
    return df.assign(carga_max15=df["carga_max15"].mask(fuera),
                     neta_max15=df["neta_max15"].mask(fuera))


def horas_sin_n1_historicas(df, firme=None, sub=C.SUBESTACION):
    """Hours per year in which the measured (net) load and the estimated gross load exceeded
    the firm N-1 capacity (15-min maximum of each hour), without days with network events."""
    firme = firme or capacidades()["firme_N1"]
    df = sin_eventos(df, sub)
    a = df.index.year
    return pd.DataFrame({"horas_sin_N1_bruta": (df["carga_max15"] / 1000 > firme).groupby(a).sum(),
                         "horas_sin_N1_neta": (df["neta_max15"] / 1000 > firme).groupby(a).sum()})


def resumen_picos(tabla, col="pico_bruto_P50", min_meses=12):
    """Per scenario and year: the worst weather year (maximum) and the median of the 4."""
    t = tabla[tabla["meses"] >= min_meses]
    g = t.groupby(["escenario", "anio"])[col]
    return pd.concat({"peor_clima": g.max(), "mediana_clima": g.median()}, axis=1).unstack(0)


def residuos_validacion(carpetas, df, sub=C.SUBESTACION):
    """
    Hourly relative residuals of the projection network on VALIDATION 2025 (ensemble,
    actual level of the month), on GROSS load: e = actual / P50 − 1. They are grouped by
    complete day (24 h) and by month, to keep the shape of the error within the day and its
    seasonality. Returns {month: array (days, 24)}.
    Days with documented network events are removed (dias_con_eventos): the bootstrap
    simulates the model error, and a transfer is not one (27-Oct-2025: +12 MVA on TX1
    for 5 h, only 2 quarters flagged by cleaning, residual of +40 % at noon).
    """
    e = E.ensamble([E.leer_pronosticos(c, sub["nombre"], "validacion") for c in carpetas])
    uni = e.columns[0].split("_")[-1]
    fv = df["fv_ac"].reindex(e.index).fillna(0).to_numpy() / 1000.0     # kW → MW(A)
    real = e[f"real_{uni}"].to_numpy() + fv
    p50 = e[f"P50_{uni}"].to_numpy() + fv
    r = pd.Series(real / p50 - 1.0, index=e.index).dropna()
    fuera = dias_con_eventos(sub)
    dias = r.groupby(r.index.normalize())
    completos = {d: g.to_numpy() for d, g in dias if len(g) == 24 and d not in fuera}
    pool = {}
    for d, v in completos.items():
        pool.setdefault(d.month, []).append(v)
    return {m: np.vstack(v) for m, v in pool.items()}


def verificar_k(formas, mensuales, pool, factor_pico, k, cap_alerta, n_sim=500,
                semilla=C.SEMILLA):
    """
    Verification of k with the Hyndman and Fan (2010) method: instead of correcting the
    peak of the typical curve with k, possible years are SIMULATED by adding to the P50
    curve actual validation error days (bootstrap of daily blocks of the same month) and
    the maximum of each simulated year is taken → distribution of the yearly peak.
    Compares, per scenario and year (worst weather year), the peak with k against the
    median and the P90 of the simulated peak, and gives the probability of exceeding the alert.
    """
    rng = np.random.default_rng(semilla)
    filas = []
    for nom, men in mensuales.items():
        nivel = pd.DataFrame({"u": men["u_P50"], "N": men["N"]})
        por_clima = {}
        for ac, rel in formas.items():
            bru, _ = curvas(rel, nivel)
            p50 = bru["P50"]
            for anio, g in p50.groupby(p50.index.year):
                if g.index.month.nunique() < 12:
                    continue
                dias = g.index.normalize().unique()
                curva = g.to_numpy().reshape(len(dias), 24)
                sims = np.empty((n_sim, len(dias), 24), dtype=np.float32)
                for i, d in enumerate(dias):
                    banco = pool.get(d.month) if d.month in pool else np.vstack(list(pool.values()))
                    sims[:, i, :] = banco[rng.integers(0, len(banco), n_sim)]
                picos = (curva[None] * (1.0 + sims)).max(axis=(1, 2)) * factor_pico
                por_clima.setdefault(anio, []).append((curva.max() * factor_pico * k, picos))
        for anio, lst in sorted(por_clima.items()):
            pico_k = max(x[0] for x in lst)                       # worst weather, k method
            sim = np.max(np.vstack([x[1] for x in lst]), axis=0)  # worst weather in each simulation
            filas.append({"escenario": nom, "anio": anio, "pico_k": pico_k,
                          "pico_sim_P50": np.median(sim), "pico_sim_P90": np.percentile(sim, 90),
                          "dif_k_vs_sim_%": (pico_k / np.median(sim) - 1) * 100,
                          "prob_alerta_%": float((sim >= cap_alerta).mean() * 100)})
    return pd.DataFrame(filas)


# ============================================================================
# 5. Peak test (ETS + network with data up to the cut-off)
# ============================================================================
def prueba_pico(modelos, df, esc, cols_k, m_full, corte=C.CORTE_PRUEBA_PICO,
                escenarios=C.ESCENARIOS_NIVEL, k=1.0):
    """
    ETS level with data up to 'corte' + network with the observed weather → monthly gross
    (hourly) peak of the following months, against the actual one. Months with a temporary
    transfer or with less than 90 % valid hours are skipped. The projection network was
    trained up to 2024 (the 2025 validation only fixed the epoch and k): this is declared;
    that is why the 2026 error, which did not touch any decision, is reported separately.
    Returns (monthly table, summary per scenario).
    """
    ini = pd.Timestamp(corte) + pd.Timedelta(C.FRECUENCIA)
    tab, _ = covariables(df, esc, ini, C.FECHA_FIN)
    rel = forma_relativa(modelos, tab, cols_k)
    m = T.serie_mensual(df)
    ok = m.index[(m["usable"]) & (m["frac_trasp"] == 0) & (m.index >= ini.normalize())]
    real = df["carga"].resample("MS").max().loc[ok] / 1000.0
    filas, res = [], []
    for nom, (enf, var) in escenarios.items():
        nivel = T.nivel_desde_corte(m_full, corte, enf, var)
        bru, _ = curvas(rel, nivel)
        p50 = bru["P50"].resample("MS").max().loc[ok] * k
        p90 = bru["P90"].resample("MS").max().loc[ok]
        e = (p50 - real) / real * 100
        e26 = e[e.index.year >= 2026]
        filas.append(pd.DataFrame({"escenario": nom, "real": real, "P50k": p50, "P90": p90,
                                   "error_%": e}))
        res.append({"escenario": nom, "meses": len(ok), "MAPE_pico_mensual_%": e.abs().mean(),
                    "sesgo_%": e.mean(), "MAPE_2026_%": e26.abs().mean(),
                    "sesgo_2026_%": e26.mean(),
                    "pico_max_real": real.max(), "pico_max_P50k": p50.max()})
    return pd.concat(filas), pd.DataFrame(res).set_index("escenario")


# ============================================================================
# 6. Loading
# ============================================================================
def capacidades(sub=C.SUBESTACION, etapa=C.ETAPA_CAPACIDAD):
    """Total capacity (all TX) and firm N-1 capacity (without the largest TX), in MVA."""
    tx = [placa[ETAPAS[etapa]] for placa in sub["placa_mva"].values()]
    return {"total": float(sum(tx)), "firme_N1": float(sum(tx) - max(tx))}


def cargabilidad(resumen, sub=C.SUBESTACION, etapa=C.ETAPA_CAPACIDAD,
                 umbrales=C.UMBRALES_CARGABILIDAD):
    """
    resumen: output of resumen_picos. Returns (p.u. per year, crossing years).
    Crossing year = first year in which the peak exceeds the threshold ("≤ 2026" if it
    already exceeds it at the start, "> last year" if it never crosses it).
    """
    cap = capacidades(sub, etapa)
    pu = pd.concat({f"pu_{k}": resumen / v for k, v in cap.items()}, axis=1)
    filas = []
    for base, v in cap.items():
        for col in resumen.columns:
            serie = resumen[col] / v
            for u in umbrales:
                sobre = serie.index[serie >= u]
                if len(sobre) == 0:
                    anio = f"> {serie.index.max()}"
                elif sobre[0] == serie.index.min():
                    anio = f"≤ {serie.index.min()}"
                else:
                    anio = str(sobre[0])
                filas.append({"capacidad": base, "principal": base == C.CAPACIDAD_PRINCIPAL,
                              "MVA": v,
                              "serie": col if isinstance(col, str) else "/".join(map(str, col)),
                              "umbral_pu": u, "significado": umbrales[u],
                              "anio_cruce": anio})
    return pu, pd.DataFrame(filas)


# ============================================================================
# Plots
# ============================================================================
def grafica_picos(tabla, df, sub=C.SUBESTACION, etapa=C.ETAPA_CAPACIDAD, ruta=None,
                  mostrar_firme=False):
    """
    Yearly gross and net peak (worst weather year) per scenario, with the early alert and
    the ONAF2 limit. One message per figure: N-1 is reported in a table (hours without N-1
    and required transfer); with mostrar_firme=True the firm capacity is also drawn.
    """
    df = sin_eventos(df, sub)                     # organic history (without network events)
    hist = df.groupby(df.index.year).agg(bruto=("carga_max15", "max"),
                                         neto=("neta_max15", "max")) / 1000.0
    rb = resumen_picos(tabla, "pico_bruto_P50")["peor_clima"]
    rn = resumen_picos(tabla, "pico_neto_P50")["peor_clima"]
    # The projected curves start from the last actual data point: gross from the black dot
    # and net from the grey one (the last historical year may be partial; noted in the figure).
    a0 = df.index[-1].year
    rb.loc[a0] = hist.loc[a0, "bruto"]
    rn.loc[a0] = hist.loc[a0, "neto"]
    rb.sort_index(inplace=True); rn.sort_index(inplace=True)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(hist.index, hist["bruto"], "ko-", label="histórico bruto (estimado)")
    ax.plot(hist.index, hist["neto"], "o--", color="gray", label="histórico neto (medido)")
    if df.index[-1].month < 12:                   # the last historical year is partial
        meses_es = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
        ax.annotate(f"{a0}: ene–{meses_es[df.index[-1].month - 1]} (último dato)",
                    (a0, hist.loc[a0, "bruto"]), xytext=(-10, 22), textcoords="offset points",
                    fontsize=7, color="0.35", ha="center")
    colores = {"bajo": "C2", "medio": "C0", "alto": "C3"}
    for nom in rb.columns:
        ax.plot(rb.index, rb[nom], "-", color=colores.get(nom), lw=2, label=f"bruto — {nom}")
        ax.plot(rn.index, rn[nom], ":", color=colores.get(nom), lw=1.5, label=f"neto — {nom}")
    cap = capacidades(sub, etapa)[C.CAPACIDAD_PRINCIPAL]
    caja = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
    for u, txt in C.UMBRALES_CARGABILIDAD.items():
        es_alerta = u < 1.0
        ax.axhline(cap * u, color="C1" if es_alerta else "C3", ls=":" if es_alerta else "--",
                   lw=1.5)
        ax.text(hist.index.min() - 0.3, cap * u + 0.6,       # on the left: area without curves
                f"{u:.0%} {etapa} = {cap * u:.0f} MVA ({txt.split(':')[0]})",
                fontsize=7, ha="left", va="bottom", color="C1" if es_alerta else "C3", bbox=caja)
    if mostrar_firme:
        firme = capacidades(sub, etapa)["firme_N1"]
        ax.axhline(firme, color="gray", ls="-.", lw=1.2)
        ax.text(rb.index.max() + 0.4, firme - 0.8,
                f"firme N-1 = {firme:.0f} MVA: por encima, sin respaldo dentro de la S/E",
                fontsize=7, ha="right", va="top", color="0.3", bbox=caja)
    # Confidence by horizon: up to ~32 months after the last data point the error is
    # measured with backtests; afterwards, the result depends on the scenario assumption.
    fin_validado = (df.index[-1] + pd.DateOffset(months=32)).year
    ax.axvspan(fin_validado + 0.5, rb.index.max() + 0.5, color="0.85", alpha=0.45, lw=0)
    tr = ax.get_xaxis_transform()                 # x in years, y as a fraction of the axis
    ax.text(fin_validado + 0.6, 0.86, f"escenario condicional ({fin_validado + 1}–{rb.index.max()})",
            fontsize=8, color="0.3", transform=tr)
    ax.text(a0 + 0.3, 0.86, f"error medido\n({a0 + 1}–{fin_validado})",
            fontsize=8, color="0.3", transform=tr)
    ax.set_xlim(hist.index.min() - 0.5, rb.index.max() + 0.5)
    ax.set_ylabel("MVA (pico de 15 min)")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))     # years without decimals
    ax.set_title(f"{sub['nombre']} — pico anual proyectado (peor año climático)")
    ax.legend(fontsize=7, ncol=2, loc="lower left"); ax.grid(alpha=0.3)
    plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()


def grafica_prueba_pico(mensual, ruta=None):
    """Actual monthly peak against the projected one (P50 × k and P90) with data up to the cut-off."""
    import graficos as G
    fig, ax = plt.subplots(figsize=(11, 3.6))
    r = G.con_huecos(mensual.groupby(level=0)["real"].first())
    G.sombrear_huecos(ax, r, "meses excluidos (traspaso temporal)")
    ax.plot(r.index, r, "ko-", label="real (bruto horario)")
    colores = {"alto": "C3", "medio": "C0", "bajo": "C2"}
    for nom in ("alto", "medio", "bajo"):
        g = mensual[mensual["escenario"] == nom]
        if g.empty:
            continue
        ax.plot(G.con_huecos(g["P50k"]), "-", color=colores[nom], label=f"P50 × k — {nom}")
        ax.plot(G.con_huecos(g["P90"]), ":", color=colores[nom], lw=1)
    ax.plot([], [], ":", color="0.4", lw=1, label="P90 (punteado)")
    G.eje_meses(ax)
    ax.set_ylabel("MVA"); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper center", ncol=2)   # in the gap: does not hide data
    corte = pd.Timestamp(C.CORTE_PRUEBA_PICO)
    ax.set_title(f"Prueba del pico mensual: ETS y red con datos hasta "
                 f"{G.MESES_ES[corte.month - 1]}-{corte:%Y}")
    plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()


# ============================================================================
# Everything together
# ============================================================================
def correr_proyeccion(modelos, P, r_ets, carpetas_modelos, carpeta=None):
    """
    modelos: projection networks (one per seed) and carpetas_modelos, their folders
    (to calibrate k with their validation). P: output of experimentos.preparar in
    projection mode. r_ets: output of ets.correr_ets.
    """
    carpeta = Path(carpeta or C.DIR_SALIDA / C.SUBESTACION["nombre"] / "proyeccion")
    carpeta.mkdir(parents=True, exist_ok=True)
    df, esc, cols = P["df"], P["esc"], P["cols_k"]
    k = factor_extremo(carpetas_modelos)
    print(f"Extreme factor k (validation 2025): {k:.3f}")

    print("Peak test (data up to", C.CORTE_PRUEBA_PICO, "):")
    pm, pr = prueba_pico(modelos, df, esc, cols, r_ets["m"], k=k)
    print(pr.round(2).to_string())

    print("\nProjection per weather year:")
    tabla, formas = proyectar_picos(modelos, df, esc, cols, r_ets["mensual"], k=k,
                                    devolver_formas=True)
    rb = resumen_picos(tabla, "pico_bruto_P50")
    rn = resumen_picos(tabla, "pico_neto_P50")
    pu, cruces = cargabilidad(rb["peor_clima"])
    print(f"\n15-min peak factor: {tabla['factor_pico'].iloc[0]:.3f} | k: {k:.3f} | capacities "
          f"({C.ETAPA_CAPACIDAD}): {capacidades()}")
    print("\nYearly GROSS peak, worst weather year (MVA):\n", rb["peor_clima"].round(1).to_string())
    print("\nYearly NET peak, worst weather year (MVA):\n", rn["peor_clima"].round(1).to_string())
    princ = cruces[cruces["principal"]]
    print(f"\nCROSSING YEARS — capacity {C.CAPACIDAD_PRINCIPAL} {C.ETAPA_CAPACIDAD} "
          f"(gross peak, worst weather year):")
    for u, txt in C.UMBRALES_CARGABILIDAD.items():
        fila = princ[princ["umbral_pu"] == u].set_index("serie")["anio_cruce"].to_dict()
        print(f"  {u:.0%} ({txt}): {fila}")
    # Utility criterion when a TX trips: do not overload the remaining TX, but TRANSFER at
    # medium voltage to neighbouring substations the excess over the firm capacity.
    firme = capacidades()["firme_N1"]
    transf = pd.concat({"bruta": (rb["peor_clima"] - firme).clip(lower=0),
                        "neta": (rn["peor_clima"] - firme).clip(lower=0)}, axis=1)
    print(f"\nREQUIRED TRANSFER UNDER N-1 (MVA to move to neighbouring substations = peak − {firme:.0f} MVA):\n",
          transf.round(1).to_string())
    hn1 = resumen_picos(tabla, "horas_sin_N1_bruta_P50")["peor_clima"]
    hn1_90 = resumen_picos(tabla, "horas_sin_N1_bruta_P90")["peor_clima"]
    hist = horas_sin_n1_historicas(df)
    print(f"\nWITHOUT N-1 IN THE SUBSTATION ITSELF (load > firm capacity {capacidades()['firme_N1']:.0f} MVA):")
    print("  Historical (hours/year):\n", hist.to_string())
    print("  Projected, gross load, worst weather — hours/year P50 (typical) | P90 (high):\n",
          pd.concat({"P50": hn1, "P90": hn1_90}, axis=1).astype(int).to_string())
    print("Complement (other capacities):\n",
          cruces[~cruces["principal"]].set_index(["capacidad", "umbral_pu", "serie"])
          ["anio_cruce"].unstack("serie").to_string())
    cap_total = capacidades()[C.CAPACIDAD_PRINCIPAL]
    alerta = min(C.UMBRALES_CARGABILIDAD) * cap_total
    pool = residuos_validacion(carpetas_modelos, df)
    print(f"\nBootstrap: {sum(len(v) for v in pool.values())} validation days in the residual "
          f"bank ({len(dias_con_eventos())} day(s) with a network event left out)")
    vk = verificar_k(formas, r_ets["mensual"], pool,
                     tabla["factor_pico"].iloc[0], k, alerta)
    print("\nVERIFICATION OF k (bootstrap of validation residuals, Hyndman and Fan 2010):")
    print(f"  mean difference |peak with k − simulated median|: "
          f"{vk['dif_k_vs_sim_%'].abs().mean():.1f} %")
    print(vk.pivot(index="anio", columns="escenario", values="dif_k_vs_sim_%").round(1)
          .to_string())
    print(f"  Probability of exceeding the early alert ({alerta:.0f} MVA), % of simulated years:")
    print(vk.pivot(index="anio", columns="escenario", values="prob_alerta_%").round(0)
          .to_string())
    vk.to_csv(carpeta / "verificacion_k_bootstrap.csv", index=False)
    pm.to_csv(carpeta / "prueba_pico_mensual.csv")
    pr.to_csv(carpeta / "prueba_pico_resumen.csv")
    tabla.to_csv(carpeta / "picos_anuales_todos.csv", index=False)
    rb.to_csv(carpeta / "pico_bruto_resumen.csv")
    rn.to_csv(carpeta / "pico_neto_resumen.csv")
    pu.to_csv(carpeta / "cargabilidad_pu.csv")
    cruces.to_csv(carpeta / "anios_cruce.csv", index=False)
    pd.concat({"P50": hn1, "P90": hn1_90}, axis=1).to_csv(carpeta / "horas_sin_N1_bruta.csv")
    hist.to_csv(carpeta / "horas_sin_N1_historicas.csv")
    transf.to_csv(carpeta / "transferencia_requerida_N1.csv")
    grafica_prueba_pico(pm, carpeta / "prueba_pico.png")
    grafica_picos(tabla, df, ruta=carpeta / "picos_proyectados.png")
    return {"prueba_mensual": pm, "prueba": pr, "tabla": tabla, "bruto": rb, "neto": rn,
            "pu": pu, "cruces": cruces, "horas_sin_N1": hn1, "horas_sin_N1_hist": hist,
            "transferencia_N1": transf, "verificacion_k": vk}


# ============================================================================
# Robustness of the hybrid: another projection network in the same chain
# ============================================================================
def robustez_red(arq, corr_p, corr_r, P, r_ets, dir_res, ficha, carpeta_tft=None):
    """
    Compares the projection network `arq` (already trained: corr_r) with the TFT (corr_p) on
    validation and test, applies the rule fixed before running (validation decides, with
    Diebold-Mariano on the daily peak) and runs the full chain with `arq` in
    salidas/<SUBSTATION>/proyeccion_<arq>/. The alert year and the peaks of the TFT are read
    from its CSV files, so its chain does not need to be run again. Saves robustez_<arq>_*.csv.
    """
    import experimentos as X
    nombre = arq.upper()
    grupos = {"TFT": [c["carpeta"] for c in corr_p], nombre: [c["carpeta"] for c in corr_r]}
    tablas, dms = {}, {}
    for part in ("validacion", "prueba"):
        tablas[part], ens = X.tabla_variantes(grupos, particion=part)
        dms[part] = pd.DataFrame({
            "horario": E.diebold_mariano(ens["TFT"], ens[nombre]),
            "pico diario": E.diebold_mariano(E.picos_diarios(ens["TFT"]),
                                             E.picos_diarios(ens[nombre]), h=1)}).T
    met = pd.concat(tablas, names=["particion"]); dm = pd.concat(dms, names=["particion"])
    met.to_csv(dir_res / f"robustez_{arq}_metricas.csv"); dm.to_csv(dir_res / f"robustez_{arq}_DM.csv")
    d = dm.loc[("validacion", "pico diario")]
    mejor = d["valor_p"] < 0.05 and d["DM"] > 0
    decision = (f"{ficha} → {nombre} significantly better on validation: the official projection "
                f"becomes {nombre} + ETS." if mejor else
                f"{ficha} → no significant difference in favour of {nombre}: the TFT is kept; "
                f"{nombre} + ETS is a robustness check.")
    res_r = correr_proyeccion([c["modelo"] for c in corr_r], P, r_ets, grupos[nombre],
                              carpeta=C.DIR_SALIDA / C.SUBESTACION["nombre"] / f"proyeccion_{arq}")
    carpeta_tft = carpeta_tft or C.DIR_SALIDA / C.SUBESTACION["nombre"] / "proyeccion"
    alerta = lambda c: c.query("principal and umbral_pu == 0.8").set_index("serie")["anio_cruce"]
    cruce = pd.DataFrame({"TFT": alerta(pd.read_csv(carpeta_tft / "anios_cruce.csv")),
                          nombre: alerta(res_r["cruces"])})
    picos_tft = pd.read_csv(carpeta_tft / "pico_bruto_resumen.csv", header=[0, 1], index_col=0)
    picos = pd.concat({"TFT": picos_tft["peor_clima"], nombre: res_r["bruto"]["peor_clima"]}, axis=1)
    cruce.to_csv(dir_res / f"robustez_{arq}_alerta.csv")
    picos.round(2).to_csv(dir_res / f"robustez_{arq}_picos.csv")
    return {"metricas": met, "DM": dm, "decision": decision, "alerta": cruce, "picos": picos,
            "cadena": res_r}

