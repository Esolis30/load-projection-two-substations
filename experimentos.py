# -*- coding: utf-8 -*-
"""
experimentos.py — One complete "run" of a network for a given PR_FV and seed:
data → split → batches → model → training → evaluation on validation and test.

Variants (same data, same windows, same loss):
  arquitectura = "tft" | "lstm" | "mlp" | "tide"            → neural comparators
  ablacion     = None | "cultural" | "clima" | "rezago"     → that input group is removed
  modo         = "pronostico" | "proyeccion"
     forecasting: day ahead with the load of the previous week (local scaling)
     projection : NO observed load; target u / ref_mes − 1, with ref_mes = level of the
                  month at normal temperature (in the projection it comes from the ETS)

Each run saves everything in salidas/<SUBESTACION>/<name>/. If that folder already holds a
finished training, it is not retrained: the weights are loaded (useful if Colab disconnects).

Golden rule: PR and interval calibration are chosen on VALIDATION (2025); the TEST
(Jan–Aug 2026) is only looked at at the end.
"""
import json
import shutil
from pathlib import Path
import time
import numpy as np
import pandas as pd
import keras

import config as C
import datos as D
import ventanas as V
import modelo as M
import evaluacion as E


def carpeta_corrida(pr, semilla, escalado="global", arquitectura="tft", ablacion=None,
                    modo="pronostico", nombre_sub=C.SUBESTACION["nombre"], subcarpeta=None):
    """
    Folder of each run: salidas/<SUBESTACION>/[<subcarpeta>/]<name>.
      name: pr0.70_s42 (global scaling), local_pr0.70_s42 (local); variants:
      local_pr0.70_s42_lstm, local_pr0.70_s42_sin_cultural, proy_pr0.70_s42, proy_pr0.70_s42_lstm.
      subcarpeta: optional subfolder to keep a group of runs apart.
    Each substation has its own folder, so S-WR does not load the S-HC weights.
    """
    if modo == "proyeccion":
        pref = "proy_"
    else:
        pref = "" if escalado == "global" else f"{escalado}_"
    nombre = f"{pref}pr{pr:.2f}_s{semilla}"
    if arquitectura != "tft":
        nombre += f"_{arquitectura}"
    if ablacion:
        nombre += f"_sin_{ablacion}"
    base = C.DIR_SALIDA / nombre_sub
    return (base / subcarpeta if subcarpeta else base) / nombre


def preparar(pr, sub=C.SUBESTACION, lote=None, verbose=False, escalado=None, quitar=(),
             modo="pronostico"):
    """
    Data, normalisation and batches.
      quitar: known columns that are left out (ablation).
      modo "proyeccion": without u or u_lag; target u_rel = u / ref_mes − 1.
    """
    C.PR_FV = pr
    if escalado:
        C.ESCALADO = escalado
    lote = lote or C.TAMANO_LOTE
    df, ancho, banderas, eventos = D.construir_dataset(sub, verbose=verbose)
    entreno = df.loc[:C.FIN_ENTRENAMIENTO]
    if modo == "proyeccion":
        import ets as T
        ref, b_temp = T.referencia_mensual(df)
        df["ref_mes"] = ref
        df["u_rel"] = df["u"] / ref - 1.0
        df["valido"] = df["u_rel"].notna()
        cols_ps, col_y = [], "u_rel"
        cols_k = [c for c in D.COL_PROYECCION if c not in quitar]
        esc = D.Escalador(columnas=D.COL_METEO, modo="proyeccion")
        local, solo_dec = False, True
        if verbose:
            print(f"Projection mode: b_temp (training) = {b_temp:.3f} kVA/customer/°C")
    else:
        cols_ps, col_y = D.COL_SOLO_PASADO, D.COL_OBJETIVO
        cols_k = [c for c in D.COL_CONOCIDAS if c not in quitar]
        esc = D.Escalador()
        local, solo_dec = C.ESCALADO == "local", False
    esc.ajustar(entreno[entreno["valido"]])
    X_ps, X_k, y, valido = V.preparar_arreglos(esc.transformar(df), cols_ps, cols_k, col_y)
    f = df.index
    ini_val = pd.Timestamp(C.FIN_ENTRENAMIENTO) + pd.Timedelta(C.FRECUENCIA)
    ini_test = pd.Timestamp(C.FIN_VALIDACION) + pd.Timedelta(C.FRECUENCIA)
    kw = dict(solo_decoder=solo_dec)
    idx = {
        "tr": V.indices_ventanas(f, valido, C.FECHA_INICIO, C.FIN_ENTRENAMIENTO,
                                 paso=C.PASO_VENTANA_ENTRENO, **kw),
        # daily validation (00:00) for evaluation; the same one used by early stopping
        "va": V.indices_ventanas(f, valido, ini_val, C.FIN_VALIDACION,
                                 alinear_medianoche=True, **kw),
        "te": V.indices_ventanas(f, valido, ini_test, C.FECHA_FIN,
                                 alinear_medianoche=True, **kw),
    }
    ds = {k: V.crear_dataset(X_ps, X_k, y, i, sub["id_estatico"], lote=lote,
                             barajar=(k == "tr"), local=local, cols_k=cols_k)
          for k, i in idx.items()}
    # level of each window to undo u / ref − 1 in the evaluation (projection only)
    nivel = ({k: df["ref_mes"].to_numpy()[i + C.PASOS_HISTORIA] for k, i in idx.items()}
             if modo == "proyeccion" else {k: None for k in idx})
    return {"df": df, "esc": esc, "idx": idx, "ds": ds, "nivel": nivel, "cols_k": cols_k,
            "n_pasado": X_ps.shape[1] + X_k.shape[1], "n_futuro": X_k.shape[1]}


def correr(pr, semilla, sub=C.SUBESTACION, lote=None, verbose=True, escalado=None,
           arquitectura="tft", ablacion=None, modo="pronostico", subcarpeta=None):
    """
    Trains (or loads, if it finished before) and evaluates on validation and test.
    Returns a dict with the model, the forecasts and the metrics.
    subcarpeta: see carpeta_corrida (by default, the main runs).
    """
    escalado = escalado or C.ESCALADO
    carpeta = carpeta_corrida(pr, semilla, escalado, arquitectura, ablacion, modo, sub["nombre"],
                              subcarpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    nombre = sub["nombre"]
    print(f"\n=== {arquitectura.upper()} | {modo} | escalado = {escalado} | "
          f"without {ablacion or '—'} | PR_FV = {pr:.2f} | seed = {semilla} → {carpeta.name} ===")

    keras.utils.set_random_seed(semilla)
    quitar = D.GRUPOS_ABLACION[ablacion] if ablacion else ()
    P = preparar(pr, sub, lote, escalado=escalado, quitar=quitar, modo=modo)
    P["esc"].guardar(carpeta / f"escalador_{nombre}.json")
    print(f"Windows: training {len(P['idx']['tr'])}, validation {len(P['idx']['va'])}, "
          f"test {len(P['idx']['te'])} | past inputs {P['n_pasado']}, "
          f"future {P['n_futuro']}")
    construir = M.CONSTRUCTORES[arquitectura]

    keras.backend.clear_session()
    keras.utils.set_random_seed(semilla)
    modelo, interp = construir(P["n_pasado"], P["n_futuro"])
    M.compilar(modelo)

    marca = carpeta / "terminado.json"
    callbacks, ruta_pesos = E.callbacks_entrenamiento(carpeta, nombre)
    cargado = False
    if marca.exists() and ruta_pesos.exists():
        try:
            modelo.load_weights(ruta_pesos)
            info = json.loads(marca.read_text())
            cargado = True
            print(f"Already trained: loading the weights (best epoch {info['mejor_epoca']}).")
        except Exception as err:      # incomplete file on Drive or another Keras version
            print(f"The saved weights could not be loaded ({type(err).__name__}); "
                  "this run is retrained.")
            marca.unlink(missing_ok=True)
            shutil.rmtree(carpeta / "respaldo", ignore_errors=True)
            keras.backend.clear_session()
            keras.utils.set_random_seed(semilla)
            modelo, interp = construir(P["n_pasado"], P["n_futuro"])
            M.compilar(modelo)
            callbacks, ruta_pesos = E.callbacks_entrenamiento(carpeta, nombre)
    if not cargado:
        t0 = time.time()
        try:
            hist = modelo.fit(P["ds"]["tr"], validation_data=P["ds"]["va"],
                              epochs=C.EPOCAS_MAX, callbacks=callbacks,
                              verbose=2 if verbose else 0, shuffle=False)
        except ValueError as err:     # damaged backup (BackupAndRestore): deleted and repeated
            if "could not be loaded" not in str(err):
                raise
            print("The backup of a previous session is damaged; it is deleted and training "
                  "starts from scratch.")
            shutil.rmtree(carpeta / "respaldo", ignore_errors=True)
            callbacks, ruta_pesos = E.callbacks_entrenamiento(carpeta, nombre)
            hist = modelo.fit(P["ds"]["tr"], validation_data=P["ds"]["va"],
                              epochs=C.EPOCAS_MAX, callbacks=callbacks,
                              verbose=2 if verbose else 0, shuffle=False)
        vl = hist.history["val_loss"]
        info = {"pr": pr, "semilla": semilla, "escalado": escalado,
                "arquitectura": arquitectura, "ablacion": ablacion, "modo": modo,
                "parametros": int(modelo.count_params()), "epocas": len(vl),
                "mejor_epoca": int(np.argmin(vl)) + 1, "mejor_val_loss": float(np.min(vl)),
                "minutos": round((time.time() - t0) / 60, 1)}
        marca.write_text(json.dumps(info, indent=2))
        E.curva_aprendizaje(hist, carpeta / "curva_aprendizaje.png")
        print(f"Training: {info['minutos']} min, {info['epocas']} epochs, "
              f"best epoch {info['mejor_epoca']}")

    m_va, pron_va = E.evaluar(modelo, P["ds"]["va"], P["idx"]["va"], P["df"], P["esc"],
                              etiqueta="validation 2025", verbose=verbose,
                              nivel=P["nivel"]["va"])
    m_te, pron_te = E.evaluar(modelo, P["ds"]["te"], P["idx"]["te"], P["df"], P["esc"],
                              etiqueta="test Jan–Aug 2026", verbose=False,
                              nivel=P["nivel"]["te"])
    pron_va.to_csv(carpeta / f"pronosticos_validacion_{nombre}.csv")
    pron_te.to_csv(carpeta / f"pronosticos_prueba_{nombre}.csv")
    pd.Series({**info, **{f"val_{k}": v for k, v in m_va.items()},
               **{f"test_{k}": v for k, v in m_te.items()}}).to_csv(carpeta / "metricas.csv")
    return {"pr": pr, "semilla": semilla, "escalado": escalado, "carpeta": carpeta,
            "arquitectura": arquitectura, "ablacion": ablacion, "modo": modo,
            "modelo": modelo,
            "interp": interp, "prep": P, "info": info, "m_va": m_va, "m_te": m_te,
            "pron_va": pron_va, "pron_te": pron_te}


def tabla_validacion(corridas):
    """VALIDATION summary of several runs (to choose PR)."""
    filas = []
    for c in corridas:
        m = c["m_va"]
        filas.append({"escalado": c.get("escalado", "global"), "PR_FV": c["pr"],
                      "semilla": c["semilla"],
                      "mejor_epoca": c["info"]["mejor_epoca"],
                      "pinball": m["pinball"], "MAPE_%": m["MAPE_%"], "RMSE": m["RMSE"],
                      "error_pico_%": m["error_pico_diario_%"],
                      "sesgo_10_15h": m["sesgo_10_15h"], "sesgo_0_5h": m["sesgo_0_5h"],
                      "cobertura_%": m["cobertura_P10_P90_%"]})
    return pd.DataFrame(filas).round(3)


def dias_especiales(df, desde=None):
    """Days with a holiday, bridge day, eve, carnival, Holy Week, national holidays,
    Christmas–New Year or shopping season (where the cultural calendar matters)."""
    cols = ["feriado", "puente", "vispera_feriado", "carnaval", "semana_santa",
            "fiestas_patrias", "navidad_anio_nuevo", "temporada_compras"]
    d = df.loc[desde:, cols].max(axis=1).resample("D").max()
    return d.index[d > 0]


def tabla_variantes(grupos, nombre=C.SUBESTACION["nombre"], dias=None, particion="prueba"):
    """
    Compares variants on the TEST (or on "validacion") from the saved CSV files
    (models are not reloaded).
    grupos: {label: [folders of its seeds]}.
    Per variant: mean ± sd over the seeds and the ensemble (mean of the quantiles);
    with 'dias' (e.g. dias_especiales), also the ensemble MAPE on those days.
    Returns (table, ensemble forecasts per variant).
    """
    filas, ens = [], {}
    for etq, carpetas in grupos.items():
        prons = [E.leer_pronosticos(c, nombre, particion) for c in carpetas]
        ms = pd.DataFrame([E.metricas_pron(p) for p in prons])
        ens[etq] = E.ensamble(prons)
        me = E.metricas_pron(ens[etq])
        info = Path(carpetas[0]) / "terminado.json"
        fila = {"variante": etq, "semillas": len(prons),
                "parametros": json.loads(info.read_text()).get("parametros")
                if info.exists() else None}
        for k in ("MAPE_%", "RMSE", "error_pico_%", "pinball", "R2", "MAE_rel_persistencia"):
            fila[f"{k} media"] = ms[k].mean()
            fila[f"{k} desv"] = ms[k].std()
            fila[f"{k} ensamble"] = me[k]
        if dias is not None:
            e = ens[etq]
            sel = e.index.normalize().isin(dias)
            uni = e.columns[0].split("_")[-1]
            r, p = e.loc[sel, f"real_{uni}"], e.loc[sel, f"P50_{uni}"]
            fila["dias_especiales"] = int(e.index[sel].normalize().nunique())
            fila["MAPE_dias_especiales ensamble"] = float(np.mean(np.abs(p - r) / r) * 100)
        filas.append(fila)
    return pd.DataFrame(filas).set_index("variante").round(3), ens

