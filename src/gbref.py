"""Bit-exact integer reference of the Game Boy inference (numpy).

Mirrors the SM83 code step by step: int16 state, int6 activations, LUT gates,
ternary matmuls, int16 logits, exp-table sampling with a 16-bit xorshift RNG.
"""
import numpy as np

EOS = 0


class IntModel:
    def __init__(self, path_or_dict):
        m = dict(np.load(path_or_dict)) if isinstance(path_or_dict, str) else dict(path_or_dict)
        self.m = m
        self.d = int(m['d'])
        self.V = int(m['V'])
        self.Tg = np.concatenate([m['Tr'], m['Tz'], m['Tu']], 0).astype(np.int32)   # [3d, d]
        self.To = m['To'].astype(np.int32)                                           # [V, d]
        self.E8 = m['E8'].astype(np.int32)
        self.k_r, self.k_z, self.k_u, self.k_b, self.k_s = (int(m[k]) for k in ('k_r', 'k_z', 'k_u', 'k_b', 'k_s'))
        self.lut_r = m['lut_r'].astype(np.int32)
        self.lut_z = m['lut_z'].astype(np.int32)
        self.lut_n = m['lut_n'].astype(np.int32)
        self.q6 = m['q6'].astype(np.int32)
        self.Bg = (m['Bg8'].astype(np.int32) << self.k_b)
        self.bias16 = m['bias16'].astype(np.int32)
        self.exp_tabs = m['exp_tabs'].astype(np.int32)
        self.a_o = float(m['a_o'])

    # ---- batched step: h16 [B, d] int32, tok [B] int ----
    def step(self, h16, tok):
        d = self.d
        h16 = np.where((tok == EOS)[:, None], 0, h16)
        hq = self.q6[(h16 >> 7) + 128]
        a = hq @ self.Tg.T                                   # [B, 3d] exact
        e = self.E8[tok]                                     # [B, 3d]
        ir = np.clip((a[:, :d] >> self.k_r) + e[:, :d], -128, 127)
        iz = np.clip((a[:, d:2 * d] >> self.k_z) + e[:, d:2 * d], -128, 127)
        rq = self.lut_r[ir + 128]
        zq = self.lut_z[iz + 128]
        u8 = np.clip(a[:, 2 * d:] >> self.k_u, -128, 127)
        t = (rq * u8) >> 8
        idn = np.clip(e[:, 2 * d:] + t, -128, 127)
        nq = self.lut_n[idn + 128]
        n16 = nq * 128
        h16n = n16 + ((zq * (h16 - n16) + 128) >> 8)
        hqn = self.q6[(h16n >> 7) + 128]
        logits = hqn @ self.To.T + self.bias16[None, :] + self.Bg[tok]
        return h16n, hqn, logits

    def loss(self, tokens, n_streams=64, chunk=1024):
        """Mean NLL (nats/token) of the integer model on a token stream (state carried per stream)."""
        L = (len(tokens) - 1) // n_streams
        L = min(L, chunk)
        h = np.zeros((n_streams, self.d), np.int32)
        starts = np.arange(n_streams) * ((len(tokens) - 1) // n_streams)
        tot, cnt = 0.0, 0
        for t in range(L):
            x = tokens[starts + t].astype(np.int64)
            y = tokens[starts + t + 1].astype(np.int64)
            h, _, lg = self.step(h, x)
            z = lg * self.a_o
            z = z - z.max(1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(1, keepdims=True))
            if t >= 128:   # skip warm-up (state starts at zero mid-stream)
                tot += -lp[np.arange(n_streams), y].sum()
                cnt += n_streams
        return tot / cnt

    def story_loss(self, tokens, n_streams=256, n_steps=640):
        """Mean NLL (nats/token) scored the way the ROM runs: every stream starts on an <eos>
        with state 0, then reads on through the following stories with its state carried."""
        e = np.flatnonzero(np.asarray(tokens[:len(tokens) - n_steps - 2]) == EOS)
        starts = e[np.linspace(0, len(e) - 1, n_streams).astype(int)]
        h = np.zeros((n_streams, self.d), np.int32)
        tot = 0.0
        for t in range(n_steps):
            x = np.asarray(tokens[starts + t]).astype(np.int64)
            y = np.asarray(tokens[starts + t + 1]).astype(np.int64)
            h, _, lg = self.step(h, x)
            z = lg * self.a_o
            z = z - z.max(1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(1, keepdims=True))
            tot += -lp[np.arange(n_streams), y].sum()
        return tot / (n_streams * n_steps)


def xorshift16(x):
    x ^= (x << 7) & 0xFFFF
    x ^= x >> 9
    x ^= (x << 8) & 0xFFFF
    return x


def sample(logits, exp_tab, k_s, rng):
    """logits: int array [V] (int16 range). Returns (token, rng). Mirrors the SM83 sampler."""
    mx = int(logits.max())
    dlt = (mx - logits.astype(np.int64)) >> k_s
    w = exp_tab[np.minimum(dlt, 255)]
    S = int(w.sum())
    rng = xorshift16(rng)
    target = (rng * S) >> 16
    c = np.cumsum(w)
    tok = int(np.argmax(c > target))
    return tok, rng


def generate(model, prompt_ids, n_max=400, temp_idx=2, seed=0xACE1, stop_eos=True):
    """Single-stream generation exactly as on the Game Boy. Returns list of generated ids."""
    h = np.zeros((1, model.d), np.int32)
    rng = seed
    toks = [EOS] + list(prompt_ids)
    for t in toks:
        h, _, lg = model.step(h, np.array([t]))
    out = []
    for _ in range(n_max):
        nt, rng = sample(lg[0], model.exp_tabs[temp_idx], model.k_s, rng)
        out.append(nt)
        if nt == EOS and stop_eos:
            break
        h, _, lg = model.step(h, np.array([nt]))
    return out
