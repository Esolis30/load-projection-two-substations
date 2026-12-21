# -*- coding: utf-8 -*-
"""
ventanas.py — Turns the 2D table (time × variables) into 3D batches for the TFT.

Key idea: the windows are NOT all built in memory. The whole table is stored as a
tensor (T, F) together with a list of start indices only. In each batch, tf.gather
"cuts" the windows on the fly. This way 35 000 windows of 288 steps × 29 variables
(≈1.2 GB if materialised) take ~20 MB.
"""
import numpy as np
import pandas as pd
import tensorflow as tf

import config as C
import datos as D


def preparar_arreglos(df_esc, cols_ps=None, cols_k=None, col_y=None):
    """
    Converts the already normalised DataFrame into numpy float32 arrays.
    By default, the forecasting columns: u (past only), the 29 known inputs and u.
    Projection mode passes cols_ps=[] (no observed load), its columns and its target.
    """
    cols_ps = D.COL_SOLO_PASADO if cols_ps is None else cols_ps
    cols_k = D.COL_CONOCIDAS if cols_k is None else cols_k
    X_pasado_solo = df_esc[cols_ps].to_numpy(np.float32)            # (T, F_ps)
    X_conocidas = df_esc[cols_k].to_numpy(np.float32)               # (T, F_k)
    y = df_esc[col_y or D.COL_OBJETIVO].to_numpy(np.float32)        # (T,)
    valido = df_esc["valido"].to_numpy(bool)                        # (T,)
    # NaN cannot enter the network: they are set to 0, but those windows are discarded
    X_pasado_solo = np.nan_to_num(X_pasado_solo)
    X_conocidas = np.nan_to_num(X_conocidas)
    y = np.nan_to_num(y)
    return X_pasado_solo, X_conocidas, y, valido


def indices_ventanas(fechas, valido, desde, hasta, L=C.PASOS_HISTORIA,
                     H=C.PASOS_HORIZONTE, paso=1, alinear_medianoche=False,
                     solo_decoder=False):
    """
    Window start indices i such that:
      encoder = [i, i+L)   decoder (what is forecast) = [i+L, i+L+H)
      - the decoder lies entirely within [desde, hasta]
      - there is no invalid step in the whole window [i, i+L+H)
        (with solo_decoder=True, only in the decoder: in projection mode the encoder
        carries weather and calendar, which always exist)
    """
    W = L + H
    T = len(valido)
    # cumulative sum of invalid steps → number of invalid steps in [a, b) in O(1)
    inval = np.concatenate([[0], np.cumsum(~valido)])
    i = np.arange(0, T - W + 1)
    a = i + L if solo_decoder else i
    limpio = (inval[i + W] - inval[a]) == 0
    ini_dec = fechas[i + L]
    fin_dec = fechas[i + W - 1]
    en_rango = (ini_dec >= pd.Timestamp(desde)) & (fin_dec <= pd.Timestamp(hasta))
    ok = i[limpio & en_rango]
    if alinear_medianoche:            # day-ahead forecast starting at 00:00
        ok = ok[(fechas[ok + L].hour == 0) & (fechas[ok + L].minute == 0)]
    return ok[::paso] if not alinear_medianoche else ok


def nivel_ventanas(u, indices, L=C.PASOS_HISTORIA):
    """Mean of u over the L history steps of each window (local scaling)."""
    enc = indices[:, None] + np.arange(L)[None, :]
    return np.maximum(u[enc].mean(axis=1), 1e-3)


def crear_dataset(X_ps, X_k, y, indices, id_estatico=0, L=C.PASOS_HISTORIA,
                  H=C.PASOS_HORIZONTE, lote=None, barajar=False,
                  semilla=None, local=None, cols_k=None):
    """
    Returns a tf.data.Dataset that yields:
      inputs = {"pasado":   (B, L, F_ps + F_k),     past
                "futuro":   (B, H, F_k),            future
                "estatico": (B, 1)}                 static
      output = (B, H)
    With local=True (config.ESCALADO = "local"), u, u_lag_semana and the target are
    expressed relative to the window level: u / level − 1, with
    level = mean of u over the L history steps. cols_k (names of the columns of X_k)
    is used to locate u_lag_semana; if it was removed (ablation), it is not scaled.
    """
    lote = lote or C.TAMANO_LOTE
    semilla = C.SEMILLA if semilla is None else semilla
    local = (getattr(C, "ESCALADO", "global") == "local") if local is None else local
    cols_k = D.COL_CONOCIDAS if cols_k is None else list(cols_k)
    j_lag = cols_k.index("u_lag_semana") if "u_lag_semana" in cols_k else None
    Xps = tf.constant(X_ps)          # (T, F_ps)
    Xk = tf.constant(X_k)            # (T, F_k)
    Y = tf.constant(y)               # (T,)
    desplaz = tf.range(L + H)        # (W,) = 0, 1, ..., W-1

    def recortar(idx_lote):                          # idx_lote: (B,)
        mat = idx_lote[:, None] + desplaz[None, :]   # (B, W) absolute indices
        ps = tf.gather(Xps, mat)                     # (B, W, F_ps)
        k = tf.gather(Xk, mat)                       # (B, W, F_k)
        yy = tf.gather(Y, mat)                       # (B, W)
        if local:
            # level of each window = mean of u over the history: (B, 1)
            nivel = tf.maximum(tf.reduce_mean(ps[:, :L, 0], axis=1, keepdims=True), 1e-3)
            ps = ps / nivel[:, :, None] - 1.0                        # relative u
            if j_lag is not None:
                lag = k[:, :, j_lag] / nivel - 1.0                   # relative u_lag
                k = tf.concat([k[:, :, :j_lag], lag[:, :, None], k[:, :, j_lag + 1:]],
                              axis=-1)
            yy = yy / nivel - 1.0                                    # relative target
        pasado = tf.concat([ps[:, :L], k[:, :L]], axis=-1)   # (B, L, F_ps+F_k)
        futuro = k[:, L:]                                    # (B, H, F_k)
        est = tf.fill([tf.shape(idx_lote)[0], 1], id_estatico)  # (B, 1)
        return {"pasado": pasado, "futuro": futuro, "estatico": est}, yy[:, L:]

    ds = tf.data.Dataset.from_tensor_slices(indices.astype(np.int32))
    if barajar:
        ds = ds.shuffle(len(indices), seed=semilla, reshuffle_each_iteration=True)
    ds = ds.batch(lote).map(recortar, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
