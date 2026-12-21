# -*- coding: utf-8 -*-
"""
modelo.py — Temporal Fusion Transformer (TFT) in Keras 3, and the neural comparators.

Based on Lim et al. (2021), IJF 37(4). Blocks:
  GRN  : Gated Residual Network (basic gated non-linear block)
  VSN  : Variable Selection Network (weights each variable at each step)
  LSTM encoder–decoder (local patterns)
  Multi-head attention with a causal mask (long dependencies)
  Quantile output P10, P50, P90 with pinball loss

With config.USAR_GRN = True the VSN follows the original TFT: each variable goes through
its own linear projection and its own GRN (ξ_j = GRN_j(W_j·x_j + b_j)). The per-variable
GRNs are implemented "as a block" (weights with an extra axis per variable) so that they
run in parallel instead of in a Python loop. The VSN weights give the importance of each
variable. (Layer and weight names are kept in Spanish because the saved weights use them.)
"""
import keras
from keras import layers, ops

import config as C

# config.USAR_GRN = True  → full TFT of Lim et al. (2021): one GRN per variable in the VSN.
# config.USAR_GRN = False → linear projection per variable only (≈3x faster on CPU).
USAR_GRN = getattr(C, "USAR_GRN", True)


# =============================================================================
# Basic blocks
# =============================================================================
@keras.saving.register_keras_serializable(package="tft")
class GLU(layers.Layer):
    """Gated Linear Unit: Dense(x) ⊙ σ(Dense(x)). The gate can 'switch off' the block."""

    def __init__(self, d, **kw):
        super().__init__(**kw)
        self.d = d
        self.lin = layers.Dense(d)
        self.gate = layers.Dense(d, activation="sigmoid")

    def call(self, x):
        return self.lin(x) * self.gate(x)

    def get_config(self):
        return {**super().get_config(), "d": self.d}


@keras.saving.register_keras_serializable(package="tft")
class GateAddNorm(layers.Layer):
    """LayerNorm( GLU(x) + residual )."""

    def __init__(self, d, dropout=0.0, **kw):
        super().__init__(**kw)
        self.d, self.dropout = d, dropout
        self.drop = layers.Dropout(dropout)
        self.glu = GLU(d)
        self.norm = layers.LayerNormalization()

    def call(self, x, residuo, training=None):
        return self.norm(self.glu(self.drop(x, training=training)) + residuo)

    def get_config(self):
        return {**super().get_config(), "d": self.d, "dropout": self.dropout}


@keras.saving.register_keras_serializable(package="tft")
class GRN(layers.Layer):
    """
    Gated Residual Network:
        η2 = ELU(W2·a + W3·c + b2)      (c = static context, optional)
        η1 = W1·η2 + b1
        GRN(a, c) = LayerNorm( a' + GLU(η1) )   with a' = projection of a if the size changes
    """

    def __init__(self, d, d_salida=None, dropout=0.0, **kw):
        super().__init__(**kw)
        self.d, self.d_salida, self.dropout = d, d_salida or d, dropout
        self.capa2 = layers.Dense(self.d)
        self.ctx = layers.Dense(self.d, use_bias=False)
        self.elu = layers.Activation("elu")
        self.capa1 = layers.Dense(self.d)
        self.gan = GateAddNorm(self.d_salida, dropout)
        self.proy = None

    def build(self, a_shape, c_shape=None):
        if a_shape[-1] != self.d_salida:
            self.proy = layers.Dense(self.d_salida)

    def call(self, a, c=None, training=None):
        residuo = self.proy(a) if self.proy is not None else a
        h = self.capa2(a)
        if c is not None:
            hc = self.ctx(c)                       # (B, d)
            if len(a.shape) == 3:                  # a is (B, T, ·) → broadcast over time
                hc = ops.expand_dims(hc, 1)        # (B, 1, d)
            h = h + hc
        h = self.capa1(self.elu(h))
        return self.gan(h, residuo, training=training)

    def get_config(self):
        return {**super().get_config(), "d": self.d, "d_salida": self.d_salida,
                "dropout": self.dropout}


@keras.saving.register_keras_serializable(package="tft")
class GRNPorVariable(layers.Layer):
    """
    n independent GRNs (one per variable) applied in parallel.
      input  ξ_in: (B, T, n, d)   → output: (B, T, n, d)
    Each variable j has its own matrices W2_j, W1_j, W_glu_j (d × d).
    They are all computed at once with einsum('btnd,nde->btne'), without loops.
    """

    def __init__(self, n_vars, d, dropout=0.0, **kw):
        super().__init__(**kw)
        self.n_vars, self.d, self.dropout = n_vars, d, dropout
        self.drop = layers.Dropout(dropout)

    def build(self, x_shape):
        n, d = self.n_vars, self.d
        w = lambda nombre: self.add_weight(name=nombre, shape=(n, d, d),
                                           initializer="glorot_uniform")
        b = lambda nombre, ini="zeros": self.add_weight(name=nombre, shape=(n, d),
                                                        initializer=ini)
        self.W2, self.b2 = w("W2"), b("b2")
        self.W1, self.b1 = w("W1"), b("b1")
        self.Wl, self.bl = w("W_lineal"), b("b_lineal")
        self.Wg, self.bg = w("W_compuerta"), b("b_compuerta")
        self.gamma, self.beta = b("ln_gamma", "ones"), b("ln_beta")

    def call(self, x, training=None):
        e = lambda t, W: ops.einsum("btnd,nde->btne", t, W)
        h = ops.elu(e(x, self.W2) + self.b2)                 # η2
        h = e(h, self.W1) + self.b1                          # η1
        h = self.drop(h, training=training)
        glu = (e(h, self.Wl) + self.bl) * ops.sigmoid(e(h, self.Wg) + self.bg)
        z = x + glu                                          # residual
        media = ops.mean(z, axis=-1, keepdims=True)          # LayerNorm per variable
        var = ops.var(z, axis=-1, keepdims=True)
        return (z - media) / ops.sqrt(var + 1e-3) * self.gamma + self.beta

    def get_config(self):
        return {**super().get_config(), "n_vars": self.n_vars, "d": self.d,
                "dropout": self.dropout}


@keras.saving.register_keras_serializable(package="tft")
class VSN(layers.Layer):
    """
    Variable Selection Network.
      input x: (B, T, n)            n scalar variables per step
      1) each variable j → vector of size d with its own W_j, b_j:     (B, T, n, d)
      2) own GRN for each variable (if USAR_GRN):                       (B, T, n, d)
      3) weights v = softmax(GRN(flat x, context)):                     (B, T, n)
      4) output = Σ_j v_j · ξ_j :                                       (B, T, d)
    """

    def __init__(self, n_vars, d, dropout=0.0, **kw):
        super().__init__(**kw)
        self.n_vars, self.d, self.dropout = n_vars, d, dropout
        self.grn_pesos = GRN(d, d_salida=n_vars, dropout=dropout)
        self.grn_var = GRNPorVariable(n_vars, d, dropout) if USAR_GRN else None
        self.softmax = layers.Softmax(axis=-1)

    def build(self, x_shape, c_shape=None):
        self.W = self.add_weight(name="W", shape=(self.n_vars, self.d),
                                 initializer="glorot_uniform")
        self.b = self.add_weight(name="b", shape=(self.n_vars, self.d),
                                 initializer="zeros")

    def call(self, x, c=None, training=None):
        emb = ops.expand_dims(x, -1) * self.W + self.b       # (B, T, n, d)
        pesos = self.softmax(self.grn_pesos(x, c, training=training))   # (B, T, n)
        xi = self.grn_var(emb, training=training) if self.grn_var else emb  # (B, T, n, d)
        salida = ops.sum(ops.expand_dims(pesos, -1) * xi, axis=2)        # (B, T, d)
        return salida, pesos

    def get_config(self):
        return {**super().get_config(), "n_vars": self.n_vars, "d": self.d,
                "dropout": self.dropout}


# =============================================================================
# Quantile (pinball) loss
# =============================================================================
@keras.saving.register_keras_serializable(package="tft")
class PerdidaPinball(keras.losses.Loss):
    """L_q(y, ŷ) = max(q·(y−ŷ), (q−1)·(y−ŷ)), averaged over quantiles, steps and batch."""

    def __init__(self, cuantiles=C.CUANTILES, name="pinball", **kw):
        super().__init__(name=name, **kw)
        self.cuantiles = list(cuantiles)

    def call(self, y_true, y_pred):                 # y_true (B,H)  y_pred (B,H,Q)
        q = ops.convert_to_tensor(self.cuantiles, dtype=y_pred.dtype)
        e = ops.expand_dims(y_true, -1) - y_pred    # (B, H, Q)
        return ops.mean(ops.maximum(q * e, (q - 1.0) * e), axis=-1)

    def get_config(self):
        return {**super().get_config(), "cuantiles": self.cuantiles}


def mae_p50(y_true, y_pred):
    """Mean absolute error of the median (in normalised units)."""
    i50 = C.CUANTILES.index(0.5)
    return ops.mean(ops.abs(y_true - y_pred[..., i50]))


# =============================================================================
# Model assembly
# =============================================================================
def construir_tft(n_pasado, n_futuro, L=C.PASOS_HISTORIA, H=C.PASOS_HORIZONTE,
                  n_estaticos=2, d=C.D_MODELO, cabezas=C.N_CABEZAS,
                  dropout=C.DROPOUT, cuantiles=C.CUANTILES):
    """
    Returns (model, interpretation_model).
    The interpretation model shares the layers and outputs the VSN weights.
    """
    in_p = keras.Input((L, n_pasado), name="pasado")          # (B, L, n_pasado)
    in_f = keras.Input((H, n_futuro), name="futuro")          # (B, H, n_futuro)
    in_s = keras.Input((1,), dtype="int32", name="estatico")  # (B, 1)

    # --- Static context (substation) → 4 context vectors ---------------------
    s = layers.Flatten()(layers.Embedding(n_estaticos, d)(in_s))   # (B, d)
    c_sel = GRN(d, dropout=dropout, name="ctx_seleccion")(s)
    c_enr = GRN(d, dropout=dropout, name="ctx_enriquecimiento")(s)
    c_h = GRN(d, dropout=dropout, name="ctx_estado_h")(s)
    c_c = GRN(d, dropout=dropout, name="ctx_estado_c")(s)

    # --- Variable selection ------------------------------------------------
    xp, w_p = VSN(n_pasado, d, dropout, name="vsn_pasado")(in_p, c_sel)   # (B, L, d)
    xf, w_f = VSN(n_futuro, d, dropout, name="vsn_futuro")(in_f, c_sel)   # (B, H, d)

    # --- LSTM encoder–decoder ------------------------------------------------
    enc, h, c = layers.LSTM(d, return_sequences=True, return_state=True,
                            name="lstm_encoder")(xp, initial_state=[c_h, c_c])  # (B, L, d)
    dec = layers.LSTM(d, return_sequences=True,
                      name="lstm_decoder")(xf, initial_state=[h, c])            # (B, H, d)
    lstm_out = layers.Concatenate(axis=1)([enc, dec])         # (B, L+H, d)
    vsn_out = layers.Concatenate(axis=1)([xp, xf])            # (B, L+H, d)
    temporal = GateAddNorm(d, dropout, name="gan_lstm")(lstm_out, vsn_out)

    # --- Static enrichment + causal attention ------------------------------
    enr = GRN(d, dropout=dropout, name="enriquecimiento")(temporal, c_enr)
    att = layers.MultiHeadAttention(cabezas, key_dim=d // cabezas, dropout=dropout,
                                    name="atencion")(enr, enr, use_causal_mask=True)
    att = GateAddNorm(d, dropout, name="gan_atencion")(att, enr)
    ff = GRN(d, dropout=dropout, name="feedforward")(att)
    salida = GateAddNorm(d, 0.0, name="gan_final")(ff, temporal)  # (B, L+H, d)

    # --- Only the H future steps → quantiles -------------------------------
    futuro = salida[:, L:, :]                                  # (B, H, d)
    y = layers.Dense(len(cuantiles), name="cuantiles")(futuro)  # (B, H, Q)

    modelo = keras.Model([in_p, in_f, in_s], y, name="TFT")
    interp = keras.Model([in_p, in_f, in_s], [w_p, w_f], name="TFT_pesos_VSN")
    return modelo, interp


# ============================================================================
# Neural comparators: same inputs, same target and same loss as the TFT, so that the
# comparison measures only the architecture.
# ============================================================================
def _entradas(n_pasado, n_futuro, L, H, n_estaticos, d):
    in_p = keras.Input((L, n_pasado), name="pasado")
    in_f = keras.Input((H, n_futuro), name="futuro")
    in_s = keras.Input((1,), dtype="int32", name="estatico")
    s = layers.Flatten()(layers.Embedding(n_estaticos, d)(in_s))   # (B, d)
    return in_p, in_f, in_s, s


def construir_lstm(n_pasado, n_futuro, L=C.PASOS_HISTORIA, H=C.PASOS_HORIZONTE,
                   n_estaticos=2, d=2 * C.D_MODELO, dropout=C.DROPOUT,
                   cuantiles=C.CUANTILES, **_):
    """
    Simple encoder–decoder LSTM (no VSN, no GRN, no attention).
    d = 64 (twice the TFT) so that it does not lose just because it has fewer parameters.
    """
    in_p, in_f, in_s, s = _entradas(n_pasado, n_futuro, L, H, n_estaticos, d)
    _, h, c = layers.LSTM(d, return_state=True, name="lstm_encoder")(
        in_p, initial_state=[s, s])
    dec = layers.LSTM(d, return_sequences=True, name="lstm_decoder")(
        in_f, initial_state=[h, c])                                   # (B, H, d)
    out = layers.Dense(len(cuantiles), name="cuantiles")(layers.Dropout(dropout)(dec))
    return keras.Model([in_p, in_f, in_s], out, name="LSTM"), None


def construir_mlp(n_pasado, n_futuro, L=C.PASOS_HISTORIA, H=C.PASOS_HORIZONTE,
                  n_estaticos=2, d=C.D_MODELO, dropout=C.DROPOUT, cuantiles=C.CUANTILES,
                  ocultas=128, **_):
    """Multilayer perceptron: flattens history and future, 2 hidden layers → (H, quantiles)."""
    in_p, in_f, in_s, s = _entradas(n_pasado, n_futuro, L, H, n_estaticos, d)
    x = layers.Concatenate()([layers.Flatten()(in_p), layers.Flatten()(in_f), s])
    for i in range(2):
        x = layers.Dropout(dropout)(layers.Dense(ocultas, activation="relu",
                                                 name=f"oculta_{i + 1}")(x))
    out = layers.Reshape((H, len(cuantiles)))(layers.Dense(H * len(cuantiles))(x))
    return keras.Model([in_p, in_f, in_s], out, name="MLP"), None


def _bloque_residual(x, oculto, salida, dropout, nombre):
    """TiDE residual block: Dense(ReLU) → Dense → dropout, + linear shortcut.
    LayerNorm is optional in the paper and in the reference implementations
    (use_layer_norm); it is not used here. Applied to every block, including the 3 output
    quantiles, it normalises them against each other at each hour and gives the P10–P90
    band the same shape at every hour."""
    h = layers.Dense(oculto, activation="relu", name=f"{nombre}_oculta")(x)
    h = layers.Dropout(dropout)(layers.Dense(salida, name=f"{nombre}_salida")(h))
    atajo = layers.Dense(salida, name=f"{nombre}_atajo")(x)
    return layers.Add(name=f"{nombre}_suma")([h, atajo])


def construir_tide(n_pasado, n_futuro, L=C.PASOS_HISTORIA, H=C.PASOS_HORIZONTE,
                   n_estaticos=2, d=C.D_MODELO, dropout=C.DROPOUT, cuantiles=C.CUANTILES,
                   oculto=128, r=4, p=8, oculto_temporal=32, **_):
    """
    TiDE (Das et al., 2023, TMLR): encoder–decoder MLP with covariates.
    Own reimplementation of the paper's architecture, with the same quantile output and
    the same horizon as the other models:
      1. covariate projection: residual block per hour → r dimensions;
      2. dense encoder: observed history + projected covariates (past and future)
         + static, flattened → residual block;
      3. dense decoder → one p-dimensional vector per horizon hour;
      4. temporal decoder: residual block per hour on [vector, covariates of that hour];
      5. global linear shortcut from the observed history to the horizon (absent in
         projection mode, where there is no observed load).
    """
    Q = len(cuantiles)
    in_p, in_f, in_s, s = _entradas(n_pasado, n_futuro, L, H, n_estaticos, d)
    n_obs = n_pasado - n_futuro       # observed history (u, …); 0 in projection mode
    cov_p, cov_f = in_p[:, :, n_obs:], in_f               # known covariates
    proy = lambda x, nom: _bloque_residual(x, oculto_temporal, r, dropout, nom)
    pp, pf = proy(cov_p, "proy_pasado"), proy(cov_f, "proy_futuro")   # (B, L, r), (B, H, r)
    partes = [layers.Flatten()(pp), layers.Flatten()(pf), s]
    if n_obs:
        obs = layers.Flatten()(in_p[:, :, :n_obs])        # (B, L · n_obs)
        partes.insert(0, obs)
    x = layers.Concatenate()(partes)
    e = _bloque_residual(x, oculto, oculto, dropout, "codificador")
    g = _bloque_residual(e, oculto, H * p, dropout, "decodificador")
    g = layers.Reshape((H, p))(g)
    t = _bloque_residual(layers.Concatenate()([g, pf]), oculto_temporal, Q, dropout, "temporal")
    if not n_obs:                     # without observed load there is no history shortcut
        return keras.Model([in_p, in_f, in_s], t, name="TiDE"), None
    lin = layers.Reshape((H, Q))(layers.Dense(H * Q, name="atajo_global")(obs))
    out = layers.Add(name="cuantiles")([t, lin])
    return keras.Model([in_p, in_f, in_s], out, name="TiDE"), None


CONSTRUCTORES = {"tft": construir_tft, "lstm": construir_lstm, "mlp": construir_mlp,
                "tide": construir_tide}


def compilar(modelo, lr=C.TASA_APRENDIZAJE, cuantiles=C.CUANTILES):
    modelo.compile(optimizer=keras.optimizers.Adam(lr, clipnorm=1.0),
                   loss=PerdidaPinball(cuantiles), metrics=[mae_p50])
    return modelo
