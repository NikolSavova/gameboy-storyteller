"""Convert trained float params into the exact integer model the Game Boy runs."""
import math
import pickle
import numpy as np
from bpe import EOS
from model import SIG_DELTA, TANH_DELTA, BIGRAM_DELTA, QMAX, Q6LUT

SAMPLE_RES = 0.05          # nats per exp-table bin (before temperature)
TEMPS = [0.5, 0.7, 0.8, 0.9, 1.0]


def ternarize_np(w):
    beta = np.float32(np.mean(np.abs(w)) + 1e-8)
    t = np.clip(np.round(w / beta), -1, 1).astype(np.int8)
    return t, float(beta)


def pow2_shift_np(alpha, delta):
    return int(np.round(np.log2(np.float32(delta) / np.float32(alpha))))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def export(params, d, eos_bias=0.0):
    """eos_bias: nats added to the end-of-story logit (story-length calibration, 0 = off)."""
    """Quantize exactly as the training forward pass does (reuse the JAX code)."""
    import jax.numpy as jnp
    import model as M
    p = {k: jnp.asarray(v) for k, v in params.items()}
    sc = M.scales(p, d)
    Tr = np.asarray(sc['Tr']).astype(np.int8)
    Tz = np.asarray(sc['Tz']).astype(np.int8)
    Tu = np.asarray(sc['Tu']).astype(np.int8)
    To = np.asarray(sc['To']).astype(np.int8)
    V = To.shape[0]
    a_r, a_z, a_u, a_o = (np.float32(sc[k]) for k in ('a_r', 'a_z', 'a_u', 'a_o'))
    k_r, k_z, k_u, k_b = (int(sc[k]) for k in ('k_r', 'k_z', 'k_u', 'k_b'))
    k_s = pow2_shift_np(a_o, SAMPLE_RES)
    for name, k in [('k_r', k_r), ('k_z', k_z), ('k_u', k_u), ('k_b', k_b), ('k_s', k_s)]:
        assert 0 <= k <= 12, (name, k)
    d_r = np.float32(np.asarray(sc['a_r'] * 2.0 ** sc['k_r']))
    d_z = np.float32(np.asarray(sc['a_z'] * 2.0 ** sc['k_z']))
    d_n = np.float32(np.asarray(sc['a_u'] * 2.0 ** sc['k_u']))
    div = jnp.concatenate([jnp.full((d,), sc['a_r'] * 2.0 ** sc['k_r']), jnp.full((d,), sc['a_z'] * 2.0 ** sc['k_z']),
                           jnp.full((d,), sc['a_u'] * 2.0 ** sc['k_u'])])
    E8 = np.asarray(jnp.clip(jnp.round(p['E'] / div), -127, 127)).astype(np.int8)          # [V, 3d]
    bo = np.asarray(params['bo'], dtype=np.float32)

    idx = np.arange(-128, 128, dtype=np.float32)
    lut_r = np.clip(np.round(sigmoid(np.float32(d_r) * (idx + 0.5)) * 256.0), 0, 255).astype(np.uint8)
    lut_z = np.clip(np.round(sigmoid(np.float32(d_z) * (idx + 0.5)) * 256.0), 0, 255).astype(np.uint8)
    lut_n = np.clip(np.round(128.0 * np.tanh(np.float32(d_n) * (idx + 0.5))), -127, 127).astype(np.int8)

    if 'B' in params:
        bstep = sc['a_o'] * 2.0 ** sc['k_b']
        Bg8 = np.asarray(jnp.clip(jnp.round(p['B'] / bstep), -127, 127)).astype(np.int8)
    else:
        Bg8 = np.zeros((V, V), np.int8)
    bias16 = np.round(bo / a_o).astype(np.int32)
    bias16[EOS] += int(round(eos_bias / float(a_o)))
    bias16 = np.clip(bias16, -12000, 12000)

    # exp tables for sampling: w = round(127 * exp(-i * res / T)), res = a_o * 2^k_s
    res = float(a_o) * 2.0 ** k_s
    exp_tabs = []
    for T in TEMPS:
        i = np.arange(256)
        w = np.round(127.0 * np.exp(-i * res / T)).astype(np.int32)
        w[255] = 0
        exp_tabs.append(w.astype(np.uint8))

    return dict(d=d, V=V, Tr=Tr, Tz=Tz, Tu=Tu, To=To, k_r=k_r, k_z=k_z, k_u=k_u, k_b=k_b, k_s=k_s,
                a_r=float(a_r), a_z=float(a_z), a_u=float(a_u), a_o=float(a_o),
                E8=E8, lut_r=lut_r, lut_z=lut_z, lut_n=lut_n, q6=Q6LUT.astype(np.int8),
                Bg8=Bg8, bias16=bias16, exp_tabs=np.stack(exp_tabs), temps=np.array(TEMPS), res=res,
                eos_bias=float(eos_bias))


if __name__ == '__main__':
    import sys
    run = sys.argv[1]
    d = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    eos_bias = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    params = pickle.load(open(f'{run}/params.pkl', 'rb'))
    m = export(params, d, eos_bias)
    np.savez(f'{run}/intmodel.npz', **m)
    print({k: m[k] for k in ('k_r', 'k_z', 'k_u', 'k_b', 'k_s', 'a_r', 'a_z', 'a_u', 'a_o', 'res', 'eos_bias')})
    print('ternary density', [float(np.mean(m[t] != 0)) for t in ('Tr', 'Tz', 'Tu', 'To')])
    print('E8 clip frac', float(np.mean(np.abs(m['E8']) == 127)), 'Bg8 clip frac', float(np.mean(np.abs(m['Bg8']) == 127)))
