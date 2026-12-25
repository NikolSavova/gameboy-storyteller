"""Ternary GRU language model whose forward pass simulates the Game Boy integer pipeline.

Integer pipeline (per step, single layer, hidden size d):
  h16      int16 state, h_real = h16 / 2^14
  hq       = Q6LUT[clamp(h16 >> 7)]                     int6 in [-31, 31]
  a_*      = T_* @ hq                                     exact ints (ternary T)
  r, z     = SIGLUT[clamp((a + e[tok]) >> k)]             uint8, real = q / 256
  u8       = clamp(a_u >> k_u)                            int8
  idx_n    = clamp(e_n[tok] + ((r_q * u8) >> 8))          int8
  n_q      = TANHLUT[idx_n]                               int8, real = q / 128
  h16'     = n_q*128 + ((z_q * (h16 - n_q*128) + 128) >> 8)
  logits   = a_o + bias (+ bigram[tok])                   int16, real = alpha_o * logits
The training forward pass computes the same quantities in real units with
straight-through estimators, so the exported integer model matches it.
"""
import math
import numpy as np
import jax
import jax.numpy as jnp

SIG_DELTA = 1.0 / 16   # target LUT bin width for sigmoid inputs (range ~ +-8)
TANH_DELTA = 1.0 / 32  # target LUT bin width for tanh inputs (range ~ +-4)
QMAX = 31              # int6 activations
BIGRAM_DELTA = 0.1     # bigram logit table resolution (nats), int8


def q6_table():
    i = np.arange(-128, 128)
    return np.clip(np.floor((i + 0.5) * QMAX / 128 + 0.5), -QMAX, QMAX).astype(np.int32)


Q6LUT = q6_table()


def sg(x):
    return jax.lax.stop_gradient(x)


def round_ste(x):
    return x + sg(jnp.round(x) - x)


def floor_ste(x):
    return x + sg(jnp.floor(x) - x)


def ternarize(w):
    """BitNet b1.58 absmean ternarization. Returns (T_ste, beta)."""
    beta = sg(jnp.mean(jnp.abs(w)) + 1e-8)
    t = jnp.clip(jnp.round(w / beta), -1, 1)
    return w / beta + sg(t - w / beta), beta


def pow2_shift(alpha, delta):
    """integer k with alpha * 2^k ~ delta (alpha: scalar)."""
    return sg(jnp.round(jnp.log2(delta / alpha)))


def q6_ste(h):
    """h_real -> int6 (as float) via the Q6 LUT applied to floor(h * 128)."""
    i = jnp.clip(jnp.floor(h * 128.0), -128, 127)
    q = jnp.clip(jnp.floor((i + 0.5) * QMAX / 128 + 0.5), -QMAX, QMAX)
    return QMAX * h + sg(q - QMAX * h)


def init_params(key, d, V, bigram=False):
    ks = jax.random.split(key, 6)
    p = {
        'W': jax.random.normal(ks[0], (3 * d, d)) / math.sqrt(d),   # rows: r | z | u
        'Wo': jax.random.normal(ks[1], (V, d)) / math.sqrt(d),
        'E': jax.random.normal(ks[2], (V, 3 * d)) * 0.5,           # token -> pre-activations r|z|n
        'bo': jnp.zeros((V,)),
        'lg': jnp.zeros((4,)),   # log-gains for r, z, u, o
    }
    p['E'] = p['E'].at[:, d:2 * d].add(1.0)  # bias z towards keeping state early on
    if bigram:
        p['B'] = jnp.zeros((V, V))
    return p


def scales(p, d):
    """Effective per-block scales: alpha = gain * beta / 31, plus derived LUT bin widths."""
    Tr, br = ternarize(p['W'][:d])
    Tz, bz = ternarize(p['W'][d:2 * d])
    Tu, bu = ternarize(p['W'][2 * d:])
    To, bo_ = ternarize(p['Wo'])
    g = jnp.exp(p['lg'])
    a_r = g[0] * br / QMAX
    a_z = g[1] * bz / QMAX
    a_u = g[2] * bu / QMAX
    a_o = g[3] * bo_ / QMAX
    k_r = pow2_shift(sg(a_r), SIG_DELTA)
    k_z = pow2_shift(sg(a_z), SIG_DELTA)
    k_u = pow2_shift(sg(a_u), TANH_DELTA)
    k_b = pow2_shift(sg(a_o), BIGRAM_DELTA)
    return dict(Tr=Tr, Tz=Tz, Tu=Tu, To=To, a_r=a_r, a_z=a_z, a_u=a_u, a_o=a_o,
                k_r=k_r, k_z=k_z, k_u=k_u, k_b=k_b)


def lut_sigmoid(acc, e8, alpha, k):
    """acc: integer matmul result (units alpha); e8: int8 embedding in LUT-bin units.
    idx = clamp((acc >> k) + e8); returns sigmoid(bin centre) quantized to /256."""
    step = 2.0 ** k
    idx = jnp.clip(floor_ste(acc / step) + e8, -128, 127)
    s = jax.nn.sigmoid(alpha * step * (idx + 0.5))
    return jnp.clip(round_ste(s * 256.0), 0, 255) / 256.0


def make_forward(d, V, quant=True, bigram=False):
    def forward(p, tokens, h0):
        """tokens: [T+1, B] int32 (inputs tokens[:-1], targets tokens[1:]); h0: [B, d]."""
        inp = tokens[:-1]
        if quant:
            s = scales(p, d)
            Tcat = jnp.concatenate([s['Tr'], s['Tz'], s['Tu']], 0)        # [3d, d]
            delta_n = s['a_u'] * 2.0 ** s['k_u']
            div = jnp.concatenate([jnp.full((d,), s['a_r'] * 2.0 ** s['k_r']), jnp.full((d,), s['a_z'] * 2.0 ** s['k_z']),
                                   jnp.full((d,), delta_n)])
            e_all = jnp.clip(round_ste(p['E'][inp] / div), -127, 127)  # [T, B, 3d] int8, LUT-bin units
        else:
            g = jnp.exp(p['lg'])
            e_all = p['E'][inp]
        is_eos = (inp == 0)

        def cell(h, x):
            e, eos = x
            h = jnp.where(eos[:, None], 0.0, h)
            if quant:
                hq = q6_ste(h)
                a = hq @ Tcat.T
                r = lut_sigmoid(a[:, :d], e[:, :d], s['a_r'], s['k_r'])
                z = lut_sigmoid(a[:, d:2 * d], e[:, d:2 * d], s['a_z'], s['k_z'])
                u8 = jnp.clip(floor_ste(a[:, 2 * d:] / 2.0 ** s['k_u']), -128, 127)
                rq = r * 256.0
                t = floor_ste(rq * u8 / 256.0)
                idx = jnp.clip(e[:, 2 * d:] + t, -128, 127)
                n = jnp.clip(round_ste(128.0 * jnp.tanh(delta_n * (idx + 0.5))), -127, 127) / 128.0
                hn = n + z * (h - n)
                hn = round_ste(hn * 16384.0) / 16384.0
                out = q6_ste(hn)
            else:
                a = h @ p['W'].T
                r = jax.nn.sigmoid(g[0] * a[:, :d] + e[:, :d])
                z = jax.nn.sigmoid(g[1] * a[:, d:2 * d] + e[:, d:2 * d])
                n = jnp.tanh(e[:, 2 * d:] + r * (g[2] * a[:, 2 * d:]))
                hn = n + z * (h - n)
                out = hn
            return hn, out

        hT, outs = jax.lax.scan(cell, h0, (e_all, is_eos))   # outs: [T, B, d]
        if quant:
            logits = s['a_o'] * (outs @ s['To'].T) + p['bo']
        else:
            logits = g[3] * (outs @ p['Wo'].T) + p['bo']
        if bigram:
            if quant:
                bstep = s['a_o'] * 2.0 ** s['k_b']
                logits = logits + jnp.clip(round_ste(p['B'][inp] / bstep), -127, 127) * bstep
            else:
                logits = logits + p['B'][inp]
        tgt = tokens[1:]
        lp = jax.nn.log_softmax(logits, axis=-1)
        nll = -jnp.take_along_axis(lp, tgt[..., None], axis=-1)[..., 0]
        return nll.mean(), sg(hT)
    return forward
