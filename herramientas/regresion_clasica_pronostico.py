# =============================================================================
# Classical reference regression (Hong's vanilla benchmark + cultural calendar) in
# FORECASTING mode, with the local level like the networks:
# target u / (mean of u over the 168 h before the day) − 1.
# Paste into a new cell at the end of notebook 02 and run. No GPU needed (~2 min).
# Saves in salidas/<SUBSTATION>/resumen/: regresion_pronostico.csv and the forecasts.
# =============================================================================
from google.colab import drive
drive.mount("/content/drive")
import os, sys, importlib
from pathlib import Path
CARPETA = Path("/content/drive/MyDrive/proyecto_carga")
os.chdir(CARPETA); sys.path.insert(0, str(CARPETA))
!pip install -q holidays

import numpy as np, pandas as pd
import config as C

ESPECIALES = ["feriado", "puente", "vispera_feriado", "carnaval", "semana_santa",
              "fiestas_patrias", "navidad_anio_nuevo", "temporada_compras",
              "vacaciones_escolares", "quincena"]


def disenio(d, modo):
    """Hong's vanilla benchmark + cultural calendar × hour (+ weekly lag × hour in forecasting)."""
    h, w, m = d.index.hour, d.index.dayofweek, d.index.month
    WH = pd.get_dummies(pd.Categorical(w * 24 + h, categories=range(168))).to_numpy(float)
    M = pd.get_dummies(pd.Categorical(m, categories=range(1, 13))).to_numpy(float)
    H = pd.get_dummies(pd.Categorical(h, categories=range(24))).to_numpy(float)
    T = (d["temp"].to_numpy() - 27.0)[:, None]
    partes = [WH, M]
    for p in (1, 2, 3):
        partes += [T ** p * M, T ** p * H]
    partes += [d[c].to_numpy(float)[:, None] * H for c in ESPECIALES]
    if modo == "pronostico":
        partes.append(d["u_lag_semana"].to_numpy()[:, None] * H)
    if modo == "pronostico_local":
        partes.append(d["lag_rel"].to_numpy()[:, None] * H)
    return np.hstack(partes)


def metricas(r, p):
    pr, pp = r.resample("D").max(), p.resample("D").max()
    return {"MAPE_%": float(np.mean(np.abs(p - r) / r) * 100),
            "RMSE": float(np.sqrt(np.mean((p - r) ** 2))),
            "error_pico_%": float(np.mean(np.abs(pp - pr) / pr) * 100),
            "horas": len(r), "dias": int(len(pr))}


def ensamble_red(X, E, nom, modo, arq, parte):
    carpetas = [X.carpeta_corrida(C.PR_FV, s, "local", arquitectura=arq, modo=modo, nombre_sub=nom) for s in [42, 7, 123]]
    if not all((c / f"pronosticos_{parte}_{nom}.csv").exists() for c in carpetas):
        return None
    return E.ensamble([E.leer_pronosticos(c, nom, parte) for c in carpetas])


filas = []
for nom in ["S_HC", "S_WR"]:
    C.ACTIVA = nom; C.SUBESTACION = C.SUBESTACIONES[nom]; C.PR_FV = 0.70
    C.PERIODOS_EXCLUIDOS = C.SUBESTACION["periodos_excluidos"]       # config sets them on import:
    C.PERIODOS_MARCADOS = C.SUBESTACION["periodos_marcados"]         # they are updated for each substation
    C.CAMBIOS_PERMANENTES = C.SUBESTACION["cambios_permanentes"]     # (the S-HC ETS uses its permanent step)
    import datos as D, ets as T, evaluacion as E, experimentos as X
    for mod in (D, T, E, X):
        importlib.reload(mod)
    df, *_ = D.construir_dataset(C.SUBESTACION, verbose=False)
    ref, _ = T.referencia_mensual(df)
    df["ref_mes"] = ref
    df["u_rel"] = df["u"] / ref - 1.0
    # local level of each day = mean of u over the 168 h ending at 23:00 of the previous day
    media168 = df["u"].rolling(168, min_periods=168).mean()
    niv = media168[media168.index.hour == 23]
    niv.index = niv.index.normalize() + pd.Timedelta(days=1)
    df["nivel_local"] = niv.reindex(df.index.normalize()).to_numpy()
    df["u_loc"] = df["u"] / df["nivel_local"] - 1.0
    df["lag_rel"] = df["u_lag_semana"] / df["nivel_local"] - 1.0
    carpeta_res = C.DIR_SALIDA / nom / "resumen"; carpeta_res.mkdir(parents=True, exist_ok=True)

    for modo, col_y in [("pronostico_local", "u_loc")]:
        necesarias = ["temp", col_y, "lag_rel"]
        ok = df[necesarias].notna().all(axis=1)
        Xall = np.zeros((len(df), disenio(df.iloc[:5], modo).shape[1]))
        Xall[ok.to_numpy()] = disenio(df[ok], modo)
        tr = (ok & (df.index <= C.FIN_ENTRENAMIENTO)).to_numpy()
        beta, *_ = np.linalg.lstsq(Xall[tr], df[col_y].to_numpy()[tr], rcond=None)
        yhat = pd.Series(Xall @ beta, index=df.index).where(ok)
        u_pred = (yhat + 1.0) * df["nivel_local"]
        fv = df["fv_ac"] / 1000 if C.CARGA_BRUTA else 0.0
        p50 = u_pred * df["N_clientes"] / 1000 - fv
        real = df["carga_neta"] / 1000
        print(f"\n{nom} · {modo}: {tr.sum()} training hours, {len(beta)} coefficients")

        redes = [("TFT", "tft")]
        for parte, ini, fin in [("validacion", "2025-01-01", "2025-12-31 23:00"),
                                ("prueba", "2026-01-01", C.FECHA_FIN)]:
            ref_red = ensamble_red(X, E, nom, "pronostico", "tft", parte)
            if ref_red is not None:
                idx = ref_red.index
            else:   # without network forecasts: complete days of the partition
                sel = pd.DataFrame({"r": real, "p": p50}).loc[ini:fin].dropna()
                dias_ok = sel.groupby(sel.index.normalize()).size()
                idx = sel.index[sel.index.normalize().isin(dias_ok[dias_ok == 24].index)]
            reg = pd.DataFrame({"real_MVA": real.reindex(idx), "P50_MVA": p50.reindex(idx)}).dropna()
            reg.to_csv(carpeta_res / f"pronosticos_{parte}_regresion_{modo}.csv")
            fila = {"subestacion": nom, "modo": modo, "particion": parte,
                    **{f"REG_{k}": v for k, v in metricas(reg.real_MVA, reg.P50_MVA).items()}}
            for etq, arq in redes:
                red = ensamble_red(X, E, nom, "pronostico", arq, parte)
                if red is None:
                    continue
                com = red.index.intersection(reg.index)
                a, b = red.loc[com], reg.loc[com]
                mr = metricas(a.real_MVA, a.P50_MVA)
                dm_h = E.diebold_mariano(a, b)                                   # negative = network better
                dm_p = E.diebold_mariano(E.picos_diarios(a), E.picos_diarios(b), h=1)
                fila.update({f"{etq}_MAPE_%": mr["MAPE_%"], f"{etq}_error_pico_%": mr["error_pico_%"],
                             f"DM_horario_{etq}_vs_REG": dm_h["DM"], f"p_horario_{etq}": dm_h["valor_p"],
                             f"DM_pico_{etq}_vs_REG": dm_p["DM"], f"p_pico_{etq}": dm_p["valor_p"]})
            filas.append(fila)

res = pd.DataFrame(filas)
pd.set_option("display.width", 250)
print("\n", res.round(3).T.to_string())
for nom in ["S_HC", "S_WR"]:
    res[res.subestacion == nom].round(4).to_csv(C.DIR_SALIDA / nom / "resumen" / "regresion_pronostico.csv", index=False)
print("\nSaved in salidas/<SUBSTATION>/resumen/regresion_pronostico.csv")
