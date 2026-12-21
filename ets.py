"""
ets.py — Monthly load level for the long-term projection.

The TFT network learns the hourly SHAPE of the load. The LEVEL (how much each customer
consumes on average, month by month) is projected here by an ETS model (state-space
exponential smoothing; Hyndman et al., 2008), because a network does not extrapolate
multi-year trends well.

Steps (one function each):
  1. serie_mensual            → monthly mean of the GROSS kVA per customer (u), customers,
                                temperature, fraction of valid hours and of transfer.
  2. regresion_intervenciones → separates in the monthly series the effect of temperature,
                                of network changes (permanent steps and temporary
                                transfers of the diagnosis) and of December (malls)
                                (intervention analysis; Box and Tiao, 1975).
  3. corregir_serie           → u in the CURRENT network topology, without the temporary
                                transfer and at the NORMAL temperature of the month
                                (weather normalisation). Months without data are filled
                                with the regression and flagged.
  4. ajustar_ets              → ETS(A,N,A), ETS(A,Ad,A) or ETS(A,A,A) (statsmodels).
  5. pruebas_hacia_atras      → train up to Dec-2023 / Dec-2024, project the rest and
                                measure the error against the horizon (backtests). Competing:
                                  A  = ETS(u) × projected customers
                                  A* = ETS(u) × actual customers      (isolates the error of u)
                                  B  = ETS of the total load directly
                                  C  = seasonal naive (repeat the last 12 months)
  6. proyectar_escenarios     → 2026-09 … 2040-12, low/medium/high level scenarios
                                (config.ESCENARIOS_NIVEL), each with N_SIMULACIONES
                                paths (P10/P50/P90). Customers: observed yearly net
                                additions (minimum / mean / maximum).

Everything in GROSS load (PV added): it is the adequacy criterion. The net load is
obtained afterwards by subtracting the PV scenario. Plot labels and the labels written
to the CSV tables are kept in Spanish.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

import config as C

MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]


# ============================================================================
# 1. Monthly series
# ============================================================================
def serie_mensual(df, min_validas=C.MIN_HORAS_VALIDAS_MES):
    """
    df: output of datos.construir_dataset (hourly resolution).
    Returns a monthly DataFrame (month start) with:
      u            gross kVA per customer (mean of the valid hours)
      u_neta       net kVA per customer (what the TX measures), informative only
      N            customers (monthly mean)
      temp         mean temperature of the month (°C)
      frac_validas fraction of hours with valid load
      frac_trasp   fraction of hours flagged as temporary transfer
      carga_mva    mean gross load (MVA) = u·N/1000
      pico_mva     gross 15-min peak of the month (MVA)
      fv_mw        installed PV capacity (MW)
      usable       True if frac_validas ≥ min_validas
    """
    d = df.copy()
    d["u_neta"] = d["carga_neta"] / d["N_clientes"]
    m = d.resample("MS").agg(
        u=("u", "mean"), u_neta=("u_neta", "mean"), N=("N_clientes", "mean"),
        temp=("temp", "mean"), frac_validas=("u", lambda s: s.notna().mean()),
        frac_trasp=("traspaso_marcado", "mean"), pico_mva=("carga_max15", "max"),
        fv_mw=("fv_kw", "mean"))
    m["pico_mva"] /= 1000.0
    m["fv_mw"] /= 1000.0
    m["usable"] = m["frac_validas"] >= min_validas
    m.loc[~m["usable"], ["u", "u_neta", "pico_mva"]] = np.nan
    m["carga_mva"] = m["u"] * m["N"] / 1000.0
    m.index.name = "mes"
    m.index.freq = "MS"
    return m


# ============================================================================
# 2. Intervention regression (temperature + network changes + December)
# ============================================================================
def _anios(idx):
    """Time in years since Jan-2022 (for the regression trend)."""
    return (idx.year - 2022) + (idx.month - 1) / 12.0


def _diseno(m, cambios=C.CAMBIOS_PERMANENTES):
    """Regressor matrix. Each permanent change is a step (0 before, 1 after)."""
    X = pd.DataFrame(index=m.index)
    X["constante"] = 1.0
    X["temp"] = m["temp"]
    X["tendencia"] = _anios(m.index)
    for i, (fecha, _) in enumerate(cambios):
        X[f"escalon_{i + 1}"] = (m.index >= pd.Timestamp(fecha)).astype(float)
    X["traspaso"] = m["frac_trasp"]
    X["diciembre"] = (m.index.month == 12).astype(float)
    return X


def regresion_intervenciones(m, hasta=None, cambios=C.CAMBIOS_PERMANENTES, verbose=True):
    """
    Least squares of  u = b0 + b_temp·temp + b_t·years + Σ b_step·step
                          + b_trasp·transfer + b_dec·December + e
    with the usable months (up to 'hasta', if given).
    The trend b_t only prevents confounding the other effects; the trend is projected by
    the ETS. Returns a dict with coefficients, standard errors and R².
    """
    X = _diseno(m, cambios)
    ok = m["usable"].to_numpy().copy()
    if hasta is not None:
        ok &= (m.index <= pd.Timestamp(hasta))
    # A step that has not yet happened in the sample cannot be estimated: it is dropped.
    cols = [c for c in X.columns if X.loc[ok, c].std() > 0 or c == "constante"]
    Xo, yo = X.loc[ok, cols].to_numpy(), m.loc[ok, "u"].to_numpy()
    b, *_ = np.linalg.lstsq(Xo, yo, rcond=None)
    res = yo - Xo @ b
    gl = max(len(yo) - len(b), 1)
    s2 = res @ res / gl
    se = np.sqrt(np.diag(s2 * np.linalg.inv(Xo.T @ Xo)))
    r2 = 1 - res.var() / yo.var()
    coef = pd.DataFrame({"coef": b, "error_est": se, "t": b / se}, index=cols)
    out = {"coef": coef, "r2": r2, "n": len(yo), "columnas": cols}
    if verbose:
        print(f"Monthly regression of u (kVA/customer), n = {len(yo)} months, R² = {r2:.2f}")
        print(coef.round(3).to_string())
    return out


# ============================================================================
# 3. Corrected series: current topology, no temporary transfer, normal weather
# ============================================================================
def temperatura_normal(m):
    """Normal temperature of each calendar month (mean over all years with data)."""
    return m.groupby(m.index.month)["temp"].mean()


def corregir_serie(m, reg, t_normal=None, cambios=C.CAMBIOS_PERMANENTES):
    """
    Adds to m:
      u_red    u in the CURRENT network configuration and without the temporary transfer:
                 - before each permanent change its step is added (b_step < 0 → lower),
                   so that the whole history "looks like" today's network;
                 - in the months of temporary transfer its effect is removed (b_trasp < 0 → higher).
      u_norm   u_red at the normal temperature of the month: u_red − b_temp·(temp − temp_normal).
               This is the series modelled by the ETS.
      imputado True in the months without enough data; filled with the regression
               (current topology, no transfer, normal temperature).
      carga_norm_mva = u_norm·N/1000
    """
    m = m.copy()
    b = reg["coef"]["coef"]
    if t_normal is None:
        t_normal = temperatura_normal(m)
    tn = m.index.month.map(t_normal).to_numpy()

    u_red = m["u"].copy()
    for i, _ in enumerate(cambios):
        col = f"escalon_{i + 1}"
        if col in b.index:
            antes = (_diseno(m, cambios)[col] == 0).to_numpy()
            u_red[antes] += b[col]
    if "traspaso" in b.index:
        u_red -= b["traspaso"] * m["frac_trasp"]
    m["u_red"] = u_red
    m["u_norm"] = u_red - b["temp"] * (m["temp"] - tn)

    # Months without data → regression value under the same conditions as u_norm
    X = _diseno(m, cambios)
    X["temp"] = tn
    X["traspaso"] = 0.0
    for c in X.columns:
        if c.startswith("escalon_"):
            X[c] = 1.0                         # current topology
    cols = [c for c in reg["columnas"]]
    ajuste = X[cols].to_numpy() @ b[cols].to_numpy()
    m["imputado"] = m["u_norm"].isna()
    m.loc[m["imputado"], "u_norm"] = ajuste[m["imputado"].to_numpy()]
    m["carga_norm_mva"] = m["u_norm"] * m["N"] / 1000.0
    return m


# ============================================================================
# 4. ETS
# ============================================================================
_ESPEC = {
    "sin_tendencia": dict(trend=None, damped_trend=False),
    "amortiguada": dict(trend="add", damped_trend=True),
    "lineal": dict(trend="add", damped_trend=False),
}


def ajustar_ets(serie, variante="amortiguada", estacional=True):
    """ETS with additive error. serie: monthly pd.Series without gaps (freq MS)."""
    s = serie.astype(float).copy()
    s.index = pd.DatetimeIndex(s.index, freq="MS")
    usar_est = estacional and len(s) >= 2 * C.PERIODO_ESTACIONAL
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = ETSModel(s, error="add", seasonal="add" if usar_est else None,
                       seasonal_periods=C.PERIODO_ESTACIONAL if usar_est else None,
                       initialization_method="estimated", **_ESPEC[variante])
        return mod.fit(disp=False, maxiter=2000)


def _simular(res, h, n_sim, semilla):
    """Future paths (h × n_sim). Compatible with new (rng) and old statsmodels."""
    try:
        sim = res.simulate(h, repetitions=n_sim, anchor="end",
                           rng=np.random.default_rng(semilla))
    except TypeError:
        sim = res.simulate(h, repetitions=n_sim, anchor="end", random_state=semilla)
    return np.asarray(sim).reshape(h, n_sim)


def resumen_ets(res, nombre=""):
    """Main parameters of the fitted ETS (for the article table)."""
    p = dict(zip(res.model.param_names, res.params))
    return {"serie": nombre, "AICc": round(res.aicc, 1),
            "alfa (nivel)": p.get("smoothing_level"),
            "beta (tendencia)": p.get("smoothing_trend"),
            "gamma (estacional)": p.get("smoothing_seasonal"),
            "phi (amortiguamiento)": p.get("damping_trend")}


# ============================================================================
# 5. Backtests
# ============================================================================
def _metricas_horizonte(real, pron, corte):
    """MAPE and bias (%) per horizon band, in months after the cut-off."""
    h = ((real.index.year - corte.year) * 12 + real.index.month - corte.month)
    filas = []
    for nombre, lo, hi in [("1–12 meses", 1, 12), ("13–24 meses", 13, 24),
                           ("25+ meses", 25, 999), ("todo", 1, 999)]:
        k = (h >= lo) & (h <= hi)
        if k.sum() == 0:
            continue
        e = (pron[k] - real[k]) / real[k] * 100
        filas.append({"horizonte": nombre, "meses": int(k.sum()),
                      "MAPE_%": np.abs(e).mean(), "sesgo_%": e.mean()})
    return filas


def serie_corte(m_full, corte):
    """
    Corrected series using only data up to 'corte' for the regression; network steps that
    happen after the cut-off (known events, not behaviour) are taken from the regression
    on the whole history.
    """
    reg_full = regresion_intervenciones(m_full, verbose=False)
    reg_c = regresion_intervenciones(m_full, hasta=pd.Timestamp(corte), verbose=False)
    coef = reg_c["coef"].copy()
    for col in reg_full["columnas"]:
        if col not in coef.index:
            coef.loc[col] = reg_full["coef"].loc[col]
    return corregir_serie(m_full, {**reg_c, "coef": coef, "columnas": list(coef.index)})


def nivel_desde_corte(m_full, corte, enfoque, variante, hasta=None):
    """
    Monthly level u (kVA/customer, normal weather, current network) projected by the ETS
    with data up to 'corte', and projected customers (medium scenario). For the peak test
    (ETS + network). Returns a DataFrame with columns u and N.
    """
    c = pd.Timestamp(corte)
    mc = serie_corte(m_full, c)
    tr = mc[mc.index <= c]
    fut = pd.date_range(c + pd.offsets.MonthBegin(), hasta or mc.index[-1], freq="MS")
    N = trayectoria_clientes(tr, fut, "medio")
    if enfoque.startswith("A"):
        u = ajustar_ets(tr["u_norm"], variante).forecast(len(fut)).to_numpy()
    else:
        u = ajustar_ets(tr["carga_norm_mva"], variante).forecast(len(fut)).to_numpy() \
            * 1000.0 / N.to_numpy()
    return pd.DataFrame({"u": u, "N": N.to_numpy()}, index=fut)


def referencia_mensual(df, hasta=C.FIN_ENTRENAMIENTO):
    """
    Reference level of each month for the target of the projection network:
        ref = u of the month at NORMAL temperature, in the network of that time
            = u_month − b_temp · (temp_month − temp_normal_month)
    b_temp is estimated only with data up to 'hasta' (training). The network learns
    u_hour / ref − 1: the hourly shape and the weather effect (including the temperature
    anomaly of the month). When projecting, ref = ETS level (also at normal temperature),
    so the weather scenario enters only through the network.
    Returns (hourly ref aligned with df.index, b_temp).
    """
    m = serie_mensual(df)
    b_temp = regresion_intervenciones(m, hasta=hasta, verbose=False)["coef"].loc["temp", "coef"]
    tn = m.index.month.map(temperatura_normal(m)).to_numpy()
    ref = m["u"] - b_temp * (m["temp"] - tn)
    return ref.reindex(df.index, method="ffill"), float(b_temp)


def pruebas_hacia_atras(m_full, cortes=C.CORTES_BACKTEST, variantes=C.VARIANTES_ETS,
                        verbose=True):
    """
    m_full: monthly series (step 1). For each cut-off the intervention regression is
    re-estimated ONLY with data up to the cut-off; steps that happen after the cut-off
    (known network events, not behaviour) are estimated with the whole history — declared
    as an assumption.
    Compared against the corrected actual load (current topology, no transfer, normal
    weather) of the usable months after the cut-off.
    Returns (table of metrics, dict of forecasts for plotting).
    """
    real_full = corregir_serie(m_full, regresion_intervenciones(m_full, verbose=False))
    filas, prons = [], {}
    for corte in cortes:
        c = pd.Timestamp(corte)
        mc = serie_corte(m_full, c)
        tr = mc[mc.index <= c]
        fut = mc.index[mc.index > c]
        h = len(fut)
        obj = real_full.loc[fut]
        obj = obj[~obj["imputado"]]
        real = obj["carga_norm_mva"]

        N_fc = trayectoria_clientes(tr, fut, "medio")   # same method as the projection
        for v in variantes:
            res_u = ajustar_ets(tr["u_norm"], v)
            u_fc = res_u.forecast(h).set_axis(fut)
            res_c = ajustar_ets(tr["carga_norm_mva"], v)
            c_fc = res_c.forecast(h).set_axis(fut)
            cand = {"A: ETS(u)×clientes proyectados": u_fc * N_fc / 1000,
                    "A*: ETS(u)×clientes reales": u_fc * mc.loc[fut, "N"] / 1000,
                    "B: ETS(carga total)": c_fc}
            for enfoque, p in cand.items():
                prons[(corte, enfoque, v)] = p
                for f in _metricas_horizonte(real, p.loc[real.index], c):
                    filas.append({"corte": corte[:7], "enfoque": enfoque, "variante": v, **f})
        # seasonal naive: repeat the last 12 months
        ult = tr["carga_norm_mva"].iloc[-12:].to_numpy()
        p = pd.Series(np.resize(ult, h), index=fut)
        prons[(corte, "C: ingenuo estacional", "-")] = p
        for f in _metricas_horizonte(real, p.loc[real.index], c):
            filas.append({"corte": corte[:7], "enfoque": "C: ingenuo estacional",
                          "variante": "-", **f})
    tabla = pd.DataFrame(filas)
    if verbose:
        t = tabla[tabla.horizonte != "todo"].pivot_table(
            index=["enfoque", "variante"], columns=["corte", "horizonte"],
            values="MAPE_%").round(2)
        print("MAPE (%) of the mean monthly load against the horizon:")
        print(t.to_string())
    return tabla, prons, real_full


def elegir(tabla, enfoques=("A: ETS(u)×clientes proyectados", "B: ETS(carga total)")):
    """Best (approach, variant) by mean MAPE of both cut-offs over the whole horizon."""
    t = tabla[(tabla.horizonte == "todo") & tabla.enfoque.isin(enfoques)]
    r = t.groupby(["enfoque", "variante"])["MAPE_%"].mean().sort_values()
    print("Mean MAPE (both cut-offs, whole horizon):")
    print(r.round(2).to_string())
    return r.index[0]


# ============================================================================
# 6. Projection
# ============================================================================
def altas_clientes(mc):
    """Net customer additions per year: {bajo, medio, alto, por_anio} (see altas_anuales)."""
    return altas_anuales(mc["N"])


def altas_anuales(N):
    """
    Yearly increase (Dec→Dec) of a monthly series and the annualised one of the current year.
    Returns dict {bajo, medio, alto} = minimum, mean and maximum, and 'por_anio'.
    Used for customers and for the installed PV capacity.
    """
    dic = N[N.index.month == 12]
    altas = list(dic.diff().dropna().to_numpy())
    ult = N.index[-1]
    if ult.month != 12 and len(dic):
        meses = (ult.year - dic.index[-1].year) * 12 + ult.month - dic.index[-1].month
        altas.append((N.iloc[-1] - dic.iloc[-1]) / meses * 12)
    altas = np.array(altas)
    return {"bajo": altas.min(), "medio": altas.mean(), "alto": altas.max(),
            "por_anio": np.round(altas, 0)}


def trayectoria_clientes(mc, fut, escenario=C.ESCENARIO_CLIENTES):
    """Future customers with the constant net additions of the scenario (customers/year)."""
    a = altas_clientes(mc)[escenario]
    meses = np.arange(1, len(fut) + 1)
    return pd.Series(mc["N"].iloc[-1] + a * meses / 12.0, index=fut)


def proyectar(mc, enfoque, variante, escenario_clientes=C.ESCENARIO_CLIENTES,
              anio_fin=C.ANIO_FIN_PROYECCION, n_sim=C.N_SIMULACIONES, semilla=C.SEMILLA):
    """
    mc: full corrected series (step 3). Projects from the month after the last data point
    to Dec-anio_fin with n_sim ETS paths.
      approach "A": ETS of u (kVA/customer) × scenario customers
      approach "B": ETS of the total load (customers are only reported)
    Returns (monthly, yearly, model):
      monthly: P10/P50/P90 of u and of the mean gross load at normal weather (MVA), and customers
      yearly:  yearly mean (P10/P50/P90), median customers and u
    """
    fut = pd.date_range(mc.index[-1] + pd.offsets.MonthBegin(), f"{anio_fin}-12-01",
                        freq="MS")
    h = len(fut)
    N = trayectoria_clientes(mc, fut, escenario_clientes).to_numpy()[:, None]
    if enfoque.startswith("A"):
        res = ajustar_ets(mc["u_norm"], variante)
        simu = _simular(res, h, n_sim, semilla)
        simc = simu * N / 1000.0
    else:
        res = ajustar_ets(mc["carga_norm_mva"], variante)
        simc = _simular(res, h, n_sim, semilla)
        simu = simc * 1000.0 / N
    mensual = pd.DataFrame(index=fut)
    for nom, a in [("u", simu), ("carga_mva", simc)]:
        for p in (10, 50, 90):
            mensual[f"{nom}_P{p}"] = np.percentile(a, p, axis=1)
    mensual["N"] = N[:, 0]
    mensual.index.name = "mes"
    filas = []
    for a in sorted(set(fut.year)):
        k = fut.year == a
        prom = simc[k].mean(axis=0)            # yearly mean of each path
        filas.append({"anio": a, "meses": int(k.sum()),
                      "carga_media_P10": np.percentile(prom, 10),
                      "carga_media_P50": np.percentile(prom, 50),
                      "carga_media_P90": np.percentile(prom, 90),
                      "clientes": N[k, 0].mean(),
                      "u_P50": np.percentile(simu[k].mean(axis=0), 50)})
    anual = pd.DataFrame(filas).set_index("anio")
    return mensual, anual, res


def proyectar_escenarios(mc, escenarios=C.ESCENARIOS_NIVEL, **kw):
    """Runs proyectar() for each level scenario. Returns dicts per scenario."""
    men, anu, mods = {}, {}, {}
    for nombre, (enf, var) in escenarios.items():
        men[nombre], anu[nombre], mods[nombre] = proyectar(mc, enf, var, **kw)
    return men, anu, mods


# ============================================================================
# Plots
# ============================================================================
def grafica_correccion(mc, ruta=None):
    caja = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    tr = ax.get_xaxis_transform()
    ax.plot(mc.index, mc["u"], "k.-", lw=1, label="u medida (bruta)")
    ax.plot(mc.index, mc["u_red"], "C1", lw=1, label="red actual, sin traspaso temporal")
    ax.plot(mc.index, mc["u_norm"], "C0", lw=2, label="… y a temperatura normal (entra al ETS)")
    imp = mc[mc["imputado"]]
    ax.plot(imp.index, imp["u_norm"], "o", mfc="none", color="C0", label="imputado")
    for fecha, _ in C.CAMBIOS_PERMANENTES:
        f = pd.Timestamp(fecha)
        ax.axvline(f, color="gray", ls="--", lw=1)
        ax.text(f, 0.97, f" traspaso permanente\n ({MESES[f.month - 1]}-{f:%Y})", transform=tr,
                fontsize=7, color="0.3", va="top", bbox=caja)
    for ini, fin, _ in C.PERIODOS_MARCADOS:
        a, b = pd.Timestamp(ini), pd.Timestamp(fin)
        ax.axvspan(a, b, color="gray", alpha=0.15)
        ax.text(a + (b - a) / 2, 0.97, "traspaso\ntemporal", transform=tr, fontsize=7,
                color="0.3", va="top", ha="center", bbox=caja)
    ax.set_ylabel("kVA por cliente"); ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)
    ax.set_title(f"{C.SUBESTACION['nombre']} — consumo mensual por cliente")
    plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()


def grafica_backtest(prons, real_full, enfoque, variante, ruta=None):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    r = real_full["carga_norm_mva"].where(~real_full["imputado"]).asfreq("MS")   # breaks the line at gaps
    ax.plot(r.index, r, "k.-", lw=1, label="real (corregida)")
    for i, corte in enumerate(C.CORTES_BACKTEST):
        p = prons[(corte, enfoque, variante)]
        ax.plot(p.index, p, color=f"C{i}", lw=2, label=f"entrenado hasta {MESES[pd.Timestamp(corte).month - 1]}-{corte[:4]}")
        ax.axvline(pd.Timestamp(corte), color=f"C{i}", ls=":", lw=1)
    ax.set_ylabel("MVA (carga media bruta, clima normal)")
    ax.set_title(f"Pruebas hacia atrás del nivel mensual ({enfoque.split(':')[0]}, tendencia {variante})")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()


def grafica_proyeccion(mc, mensuales, ruta=None):
    """mensuales: dict {scenario: DataFrame from proyectar()}."""
    fig, ax = plt.subplots(figsize=(11, 4))
    r = mc["carga_norm_mva"].where(~mc["imputado"]).asfreq("MS")   # breaks the line at the imputed gap
    ax.plot(r.index, r, "k", lw=1, label="histórica (corregida)")
    ult = r.dropna().iloc[[-1]]                     # projections start from the last data point
    colores = {"bajo": "C2", "medio": "C0", "alto": "C3"}
    for nom, men in mensuales.items():
        col = colores.get(nom, None)
        ax.fill_between(men.index, men["carga_mva_P10"], men["carga_mva_P90"],
                        color=col, alpha=0.12)
        enf, var = C.ESCENARIOS_NIVEL[nom]
        p50 = pd.concat([ult, men["carga_mva_P50"]])
        ax.plot(p50.index, p50, color=col, lw=2, label=f"{nom} ({enf}, {var}) — P50 y P10–P90")
    ax.set_ylabel("MVA (carga media bruta, clima normal)")
    ax.set_title(f"{C.SUBESTACION['nombre']} — nivel mensual proyectado por escenario")
    ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3); plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()


# ============================================================================
# Everything together
# ============================================================================
def correr_ets(df, carpeta=None, verbose=True, graficar=True):
    """Runs steps 1–6 and saves tables and plots in salidas/<SUBSTATION>/ets/."""
    carpeta = Path(carpeta or C.DIR_SALIDA / C.SUBESTACION["nombre"] / "ets")
    carpeta.mkdir(parents=True, exist_ok=True)
    m = serie_mensual(df)
    reg = regresion_intervenciones(m, verbose=verbose)
    mc = corregir_serie(m, reg)
    tabla, prons, real_full = pruebas_hacia_atras(m, verbose=verbose)
    mejor = elegir(tabla)
    print(f"\nBest in the backtests (≤ ~32 months): {mejor[0]}, '{mejor[1]}'")
    alt = altas_clientes(mc)
    print(f"Net customer additions per year: {alt['por_anio']} → low {alt['bajo']:.0f}, "
          f"medium {alt['medio']:.0f}, high {alt['alto']:.0f}")
    men, anu, mods = proyectar_escenarios(mc)
    params = pd.DataFrame([resumen_ets(r, f"{k}: {C.ESCENARIOS_NIVEL[k]}")
                           for k, r in mods.items()])
    resumen = pd.concat({k: a[["carga_media_P10", "carga_media_P50", "carga_media_P90"]]
                         for k, a in anu.items()}, axis=1)
    if verbose:
        print("\nETS parameters per scenario:\n", params.round(3).to_string(index=False))
        print("\nYearly mean gross load at normal weather (MVA) per scenario:")
        print(resumen.round(1).to_string())
    m.to_csv(carpeta / "serie_mensual.csv")
    mc.to_csv(carpeta / "serie_corregida.csv")
    reg["coef"].to_csv(carpeta / "regresion_intervenciones.csv")
    tabla.to_csv(carpeta / "pruebas_hacia_atras.csv", index=False)
    params.to_csv(carpeta / "parametros_ets.csv", index=False)
    resumen.to_csv(carpeta / "proyeccion_anual_escenarios.csv")
    for k in men:
        men[k].to_csv(carpeta / f"proyeccion_mensual_{k}.csv")
    if graficar:
        grafica_correccion(mc, carpeta / "serie_corregida.png")
        grafica_backtest(prons, real_full, *mejor, carpeta / "pruebas_hacia_atras.png")
        grafica_proyeccion(mc, men, carpeta / "proyeccion_nivel.png")
    return {"m": m, "reg": reg, "mc": mc, "tabla": tabla, "mejor": mejor,
            "mensual": men, "anual": anu, "modelos": mods, "resumen": resumen}
