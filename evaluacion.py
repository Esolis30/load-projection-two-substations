# -*- coding: utf-8 -*-
"""
evaluacion.py — Training (callbacks), evaluation and figures.

Used by notebooks 01–03, so that all of them compute exactly the same metrics. Plot labels are kept in Spanish.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras

import config as C
import datos as D
import ventanas as V


def callbacks_entrenamiento(dir_salida, nombre, respaldo=True):
    """
    Early stopping, learning-rate reduction, saving of the best model, CSV history and
    (optional) backup to resume if Colab disconnects.
    Returns (list_of_callbacks, path_of_the_weights).
    """
    dir_salida = Path(dir_salida)
    dir_salida.mkdir(parents=True, exist_ok=True)
    ruta_pesos = dir_salida / f"tft_{nombre}.weights.h5"
    cbs = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=C.PACIENCIA,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3,
                                          min_lr=1e-5, verbose=1),
        keras.callbacks.ModelCheckpoint(ruta_pesos, monitor="val_loss",
                                        save_best_only=True, save_weights_only=True),
        keras.callbacks.CSVLogger(dir_salida / f"historial_{nombre}.csv", append=True),
    ]
    if respaldo:
        # Saves the state at the end of each epoch; if the session drops and fit() is run
        # again, it continues from the last epoch. It deletes itself when training ends.
        cbs.append(keras.callbacks.BackupAndRestore(str(dir_salida / "respaldo")))
    return cbs, ruta_pesos


def curva_aprendizaje(historial, ruta=None):
    plt.figure(figsize=(7, 3.5))
    plt.plot(historial.history["loss"], label="entrenamiento")
    plt.plot(historial.history["val_loss"], label="validación")
    plt.xlabel("época"); plt.ylabel("pérdida pinball"); plt.legend(); plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()


def evaluar(modelo, ds, indices, df, esc, etiqueta="prueba", verbose=True, nivel=None):
    """
    Day-ahead forecast over the windows `indices` and metrics on the NET load measured
    by the transformer (MVA or MW).
    nivel: (n_days,) reference level of each window when the target is u / level − 1
           with an external level (projection mode: monthly level).
    Returns (metrics: dict, pron: DataFrame with real, P10, P50, P90 per hour).
    """
    pred = modelo.predict(ds, verbose=0)                       # (n_days, H, Q) normalised
    if nivel is not None:                                      # projection mode
        u_pred = (pred + 1.0) * np.asarray(nivel)[:, None, None]
    elif getattr(esc, "modo", "global") == "local":            # undo u / level − 1
        nivel = V.nivel_ventanas(df["u"].to_numpy(), indices)  # (n_days,)
        u_pred = (pred + 1.0) * nivel[:, None, None]
    else:
        u_pred = esc.invertir_objetivo(pred)                   # kVA (or kW) per customer
    filas = indices[:, None] + C.PASOS_HISTORIA + np.arange(C.PASOS_HORIZONTE)[None, :]
    uni = "MVA" if C.POTENCIA == "kVA" else "MW"
    N = df["N_clientes"].to_numpy()[filas]                     # (n_days, H)
    bruta = u_pred * N[..., None] / 1000                       # what the network learns
    fv = df["fv_ac"].to_numpy()[filas][..., None] / 1000 if C.CARGA_BRUTA else 0.0
    P = bruta - fv                                             # net = gross − PV
    real = df["carga_neta"].to_numpy()[filas] / 1000
    iq = {q: C.CUANTILES.index(q) for q in (0.1, 0.5, 0.9)}
    p10, p50, p90 = P[..., iq[0.1]], P[..., iq[0.5]], P[..., iq[0.9]]

    # Mean pinball loss in MVA (selection criterion: assesses P10, P50 and P90 at once)
    pin = 0.0
    for q, i in iq.items():
        err = real - P[..., i]
        pin += np.mean(np.maximum(q * err, (q - 1) * err))
    horas = df.index.hour.to_numpy()[filas]                      # (n_days, H)
    sesgo = p50 - real                                           # + = overestimates
    m = {"etiqueta": etiqueta, "dias": len(indices), "unidad": uni,
         "pinball": pin / len(iq),
         "sesgo_medio": float(np.mean(sesgo)),
         "sesgo_10_15h": float(np.mean(sesgo[(horas >= 10) & (horas <= 15)])),
         "sesgo_0_5h": float(np.mean(sesgo[horas <= 5])),
         "MAPE_%": np.mean(np.abs(real - p50) / real) * 100,
         "RMSE": np.sqrt(np.mean((real - p50) ** 2)),
         "error_pico_diario_%": np.mean(np.abs(real.max(1) - p50.max(1)) / real.max(1)) * 100,
         "cobertura_P10_P90_%": np.mean((real >= p10) & (real <= p90)) * 100}

    # Reference: weekly persistence (net load of 7 days ago, same hours)
    sem = df["carga_neta"].shift(7 * C.PASOS_POR_DIA).to_numpy()[filas] / 1000
    ok = ~np.isnan(sem)
    m["persistencia_MAPE_%"] = np.mean(np.abs(real[ok] - sem[ok]) / real[ok]) * 100
    m["persistencia_RMSE"] = np.sqrt(np.mean((real[ok] - sem[ok]) ** 2))

    # Error by weather source: observed or imputed from climatology
    imp = df["meteo_imputada"].to_numpy()[filas].max(axis=1) > 0
    for nombre, sel in [("clima_observado", ~imp), ("clima_imputado", imp)]:
        m[f"dias_{nombre}"] = int(sel.sum())
        m[f"MAPE_{nombre}_%"] = (np.mean(np.abs(real[sel] - p50[sel]) / real[sel]) * 100
                                 if sel.any() else np.nan)

    t = df.index[filas.ravel()]
    pron = pd.DataFrame({f"real_{uni}": real.ravel(), f"P10_{uni}": p10.ravel(),
                         f"P50_{uni}": p50.ravel(), f"P90_{uni}": p90.ravel()}, index=t)
    if verbose:
        imprimir_metricas(m)
    return m, pron


def imprimir_metricas(m):
    u = m["unidad"]
    print(f"Metrics on the NET load ({m['etiqueta']}, {m['dias']} days):")
    print(f"  Pinball {m['pinball']:.3f} {u}  |  P50 bias (P50 − actual): mean "
          f"{m['sesgo_medio']:+.2f}, 10–15 h {m['sesgo_10_15h']:+.2f}, 0–5 h {m['sesgo_0_5h']:+.2f} {u}")
    print(f"  Weekly persistence: MAPE {m['persistencia_MAPE_%']:.2f} %  |  "
          f"RMSE {m['persistencia_RMSE']:.2f} {u}")
    print(f"  Model: MAPE {m['MAPE_%']:.2f} %  |  RMSE {m['RMSE']:.2f} {u}  |  daily peak "
          f"error {m['error_pico_diario_%']:.2f} %  |  P10–P90 coverage "
          f"{m['cobertura_P10_P90_%']:.1f} % (ideal 80 %)")
    for nombre in ("clima_observado", "clima_imputado"):
        if m[f"dias_{nombre}"]:
            print(f"    {nombre.replace('_', ' ')}: {m[f'dias_{nombre}']} days, "
                  f"MAPE {m[f'MAPE_{nombre}_%']:.2f} %")


def grafica_semana(pron, inicio, fin, titulo, ruta=None):
    """One continuous week of forecasts (days without a forecast stay blank)."""
    uni = pron.columns[0].split("_")[-1]
    sem = pron.reindex(pd.date_range(inicio, fin, freq=C.FRECUENCIA))
    plt.figure(figsize=(11, 3.8))
    plt.plot(sem.index, sem[f"real_{uni}"], "k", lw=1, label="real")
    plt.plot(sem.index, sem[f"P50_{uni}"], "C0", lw=1, label="P50")
    # If there is a calibrated (conformal) interval, only that one is shown: it is the one reported
    cal = f"P10c_{uni}" in sem
    lo, hi = (f"P10c_{uni}", f"P90c_{uni}") if cal else (f"P10_{uni}", f"P90_{uni}")
    plt.fill_between(sem.index, sem[lo], sem[hi], color="C0", alpha=0.22,
                     label="P10–P90 calibrado" if cal else "P10–P90")
    # x axis: one label per day with the day name (e.g. "lun 01-jun"), so that it reads
    # clearly as 7 consecutive days of the same month.
    import matplotlib.dates as mdates
    dias = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
    meses = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, _: (lambda d: f"{dias[d.weekday()]} {d.day:02d}-{meses[d.month - 1]}")(
            mdates.num2date(x))))
    plt.ylabel(uni); plt.title(titulo); plt.legend(loc="upper right"); plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()


def importancia_variables(modelo_interp, ds, ruta=None):
    """Mean weight of each variable in the decoder VSN (evaluated period)."""
    _, w_f = modelo_interp.predict(ds, verbose=0)              # (n, H, n_futuro)
    imp = pd.Series(w_f.mean(axis=(0, 1)), index=D.COL_CONOCIDAS).sort_values()
    fig, ax = plt.subplots(figsize=(6, 7))
    imp.plot.barh(ax=ax, title="Importancia de variables (decoder)")
    ax.set_xlabel("peso medio de la VSN"); plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()
    return imp.sort_values(ascending=False)


# =============================================================================
# Error by hour of the day
# =============================================================================
def por_hora(pron):
    """Bias (P50 − actual), MAPE and P10–P90 coverage by hour of the day."""
    uni = pron.columns[0].split("_")[-1]
    r, p10, p50, p90 = (pron[f"{c}_{uni}"] for c in ("real", "P10", "P50", "P90"))
    h = pron.index.hour
    t = pd.DataFrame({"sesgo": (p50 - r).groupby(h).mean(),
                      "MAPE_%": ((p50 - r).abs() / r * 100).groupby(h).mean(),
                      "cobertura_%": (((r >= p10) & (r <= p90)) * 100).groupby(h).mean()})
    if f"P10c_{uni}" in pron:
        ok = (r >= pron[f"P10c_{uni}"]) & (r <= pron[f"P90c_{uni}"])
        t["cobertura_conformal_%"] = (ok * 100).groupby(h).mean()
    t.index.name = "hora"
    return t


def grafica_por_hora(tablas, columna="sesgo", titulo="", ruta=None):
    """tablas: {label: DataFrame from por_hora()}. One line per run."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for etq, t in tablas.items():
        ax.plot(t.index, t[columna], marker="o", ms=3, label=etq)
    if columna == "sesgo":
        ax.axhline(0, color="k", lw=0.8)
    if columna.startswith("cobertura"):
        ax.axhline(80, color="k", lw=0.8, ls="--")
    etiquetas = {"sesgo": "sesgo P50 − real (MVA)", "MAPE_%": "MAPE (%)",
                 "cobertura_%": "cobertura P10–P90 (%)",
                 "cobertura_conformal_%": "cobertura calibrada (%)"}
    ax.set_xlabel("hora del día"); ax.set_ylabel(etiquetas.get(columna, columna))
    ax.set_xticks(range(0, 24, 2)); ax.grid(alpha=0.3)
    ax.set_title(titulo)
    if len(tablas) > 1:
        ax.legend(fontsize=8)
    plt.tight_layout()
    if ruta:
        plt.savefig(ruta, dpi=150)
    plt.show()


# =============================================================================
# Conformal intervals (conformalized quantile regression, Romano et al., 2019)
# =============================================================================
def conformal_por_hora(pron_val, alfa=0.2):
    """
    With the VALIDATION forecasts it computes, for each hour of the day, how much the
    P10–P90 interval must be widened (or narrowed, if negative) to cover 1 − alfa (80 %):
    E = max(P10 − actual, actual − P90);  q = (1 − alfa)(1 + 1/n) quantile of E.
    Returns a Series hour → q (in the same unit as the forecasts).
    """
    uni = pron_val.columns[0].split("_")[-1]
    r, lo, hi = pron_val[f"real_{uni}"], pron_val[f"P10_{uni}"], pron_val[f"P90_{uni}"]
    E = np.maximum(lo - r, r - hi)
    def q_conf(x):
        n = len(x)
        return np.quantile(x, min(1.0, (1 - alfa) * (1 + 1 / n)))
    q = E.groupby(pron_val.index.hour).apply(q_conf)
    q.index.name = "hora"
    return q.rename("q_conformal")


def aplicar_conformal(pron, q):
    """Adds P10c and P90c (calibrated interval) using q by hour of the day."""
    uni = pron.columns[0].split("_")[-1]
    out = pron.copy()
    qh = pd.Series(pron.index.hour, index=pron.index).map(q)
    out[f"P10c_{uni}"] = pron[f"P10_{uni}"] - qh
    out[f"P90c_{uni}"] = pron[f"P90_{uni}"] + qh
    return out


def cobertura(pron, calibrado=False):
    uni = pron.columns[0].split("_")[-1]
    lo, hi = ("P10c", "P90c") if calibrado else ("P10", "P90")
    r = pron[f"real_{uni}"]
    return float(((r >= pron[f"{lo}_{uni}"]) & (r <= pron[f"{hi}_{uni}"])).mean() * 100)


# =============================================================================
# Ensemble of several runs (seeds)
# =============================================================================
def metricas_pron(pron, etiqueta=""):
    """Metrics from a forecast table (actual, P10, P50, P90 per hour)."""
    uni = pron.columns[0].split("_")[-1]
    r, p10, p50, p90 = (pron[f"{c}_{uni}"] for c in ("real", "P10", "P50", "P90"))
    pin = sum(np.mean(np.maximum(q * (r - p), (q - 1) * (r - p)))
              for q, p in ((0.1, p10), (0.5, p50), (0.9, p90))) / 3
    dia = pron.index.normalize()
    pico_r, pico_p = r.groupby(dia).max(), p50.groupby(dia).max()
    m = {"etiqueta": etiqueta, "dias": dia.nunique(), "MAPE_%": float(np.mean(np.abs(p50 - r) / r) * 100),
         "RMSE": float(np.sqrt(np.mean((p50 - r) ** 2))), "pinball": float(pin),
         "error_pico_%": float(np.mean(np.abs(pico_p - pico_r) / pico_r) * 100),
         "sesgo_medio": float(np.mean(p50 - r)), "cobertura_%": cobertura(pron),
         "R2": float(1 - np.sum((r - p50) ** 2) / np.sum((r - r.mean()) ** 2))}
    # MAE relative to weekly persistence (Davydenko and Fildes, 2013): model MAE / MAE of
    # repeating the load of 7 days ago, at the same hours. < 1 = better than doing nothing.
    sem = r.asfreq("h").shift(7 * 24).reindex(r.index)
    ok = sem.notna()
    m["MAE_rel_persistencia"] = float(np.mean(np.abs(p50 - r)[ok]) / np.mean(np.abs(sem - r)[ok]))
    if f"P10c_{uni}" in pron:
        m["cobertura_calibrada_%"] = cobertura(pron, calibrado=True)
    return m


def ensamble(prons):
    """Mean of P10, P50 and P90 over several runs (common timestamps)."""
    base = prons[0]
    comunes = base.index
    for p in prons[1:]:
        comunes = comunes.intersection(p.index)
    out = base.loc[comunes].copy()
    uni = base.columns[0].split("_")[-1]
    for c in ("P10", "P50", "P90"):
        out[f"{c}_{uni}"] = np.mean([p.loc[comunes, f"{c}_{uni}"].to_numpy() for p in prons], axis=0)
    return out


def leer_pronosticos(carpeta, nombre, parte):
    """Reads pronosticos_<parte>_<nombre>.csv from a run folder (parte: validacion/prueba)."""
    return pd.read_csv(Path(carpeta) / f"pronosticos_{parte}_{nombre}.csv", index_col=0,
                       parse_dates=True)


def picos_diarios(pron):
    """Daily maximum of the actual load and of each quantile: the daily peak, which feeds
    the alert. Same columns as pron, to use it directly in diebold_mariano(…, h=1)."""
    return pron.resample("D").max().dropna()


def diebold_mariano(pron_a, pron_b, h=None):
    """
    Diebold-Mariano test (1995) with the Harvey, Leybourne and Newbold (1997) correction:
    is the squared error of A's P50 different from B's?
    The common hours are used. The variance of the difference accounts for autocorrelation
    up to h−1 lags (h = horizon, 24 h).
    Returns a dict with the statistic (negative = A better than B) and the two-sided p-value.
    """
    from scipy import stats
    h = h or C.PASOS_HORIZONTE
    uni = pron_a.columns[0].split("_")[-1]
    comunes = pron_a.index.intersection(pron_b.index)
    r = pron_a.loc[comunes, f"real_{uni}"].to_numpy()
    d = ((pron_a.loc[comunes, f"P50_{uni}"].to_numpy() - r) ** 2
         - (pron_b.loc[comunes, f"P50_{uni}"].to_numpy() - r) ** 2)
    n, dm = len(d), d.mean()
    gam = [np.mean((d[k:] - dm) * (d[:n - k] - dm)) for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    est = dm / np.sqrt(var)
    est *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)          # HLN correction
    p = 2 * stats.t.sf(abs(est), df=n - 1)
    return {"DM": float(est), "valor_p": float(p), "horas": int(n)}
