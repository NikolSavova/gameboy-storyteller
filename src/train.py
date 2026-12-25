"""Train the ternary GRU LM (JAX, CPU). Truncated BPTT over B parallel streams."""
import argparse, json, math, os, pickle, time
import numpy as np
import jax
import jax.numpy as jnp
import optax
from model import init_params, make_forward

ap = argparse.ArgumentParser()
ap.add_argument('--d', type=int, default=256)
ap.add_argument('--V', type=int, default=512)
ap.add_argument('--B', type=int, default=128)
ap.add_argument('--T', type=int, default=128)
ap.add_argument('--steps', type=int, default=2000)
ap.add_argument('--lr', type=float, default=3e-3)
ap.add_argument('--wd', type=float, default=0.0)
ap.add_argument('--warmup', type=int, default=200)
ap.add_argument('--quant', type=int, default=1)
ap.add_argument('--bigram', type=int, default=0)
ap.add_argument('--init', type=str, default='')
ap.add_argument('--out', type=str, default='../runs/test')
ap.add_argument('--eval_every', type=int, default=500)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--data_offset', type=float, default=0.0, help='fraction of train stream to skip')
ap.add_argument('--train_file', type=str, default='')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
json.dump(vars(args), open(f'{args.out}/args.json', 'w'), indent=1)

train = np.memmap(args.train_file or f'../data/train{args.V}.u16', dtype=np.uint16, mode='r')
valid = np.memmap(f'../data/valid{args.V}.u16', dtype=np.uint16, mode='r')
d, V, B, T = args.d, args.V, args.B, args.T
print(f'train tokens {len(train):,}  valid {len(valid):,}', flush=True)

key = jax.random.PRNGKey(args.seed)
params = init_params(key, d, V, bigram=bool(args.bigram))
if args.init:
    loaded = pickle.load(open(args.init, 'rb'))
    for k in params:
        if k in loaded:
            params[k] = jnp.asarray(loaded[k])
    print('initialized from', args.init, flush=True)

sched = optax.warmup_cosine_decay_schedule(0.0, args.lr, args.warmup, args.steps, end_value=args.lr * 0.05)
opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.99, weight_decay=args.wd,
                  mask=lambda p: {k: (k in ('W', 'Wo')) for k in p}))
opt_state = opt.init(params)
fwd = make_forward(d, V, quant=bool(args.quant), bigram=bool(args.bigram))


@jax.jit
def train_step(params, opt_state, tokens, h0):
    (loss, hT), grads = jax.value_and_grad(fwd, has_aux=True)(params, tokens, h0)
    updates, opt_state = opt.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss, hT


eval_fwd = jax.jit(fwd)


def evaluate(params, n_streams=64, n_chunks=8):
    L = len(valid) // n_streams
    starts = np.arange(n_streams) * L
    h = jnp.zeros((n_streams, d))
    losses = []
    for c in range(n_chunks):
        idx = starts[:, None] + c * T + np.arange(T + 1)[None, :]
        toks = jnp.asarray(valid[idx].T.astype(np.int32))
        loss, h = eval_fwd(params, toks, h)
        losses.append(float(loss))
    return float(np.mean(losses[1:]))


off0 = int(args.data_offset * len(train))
L = (len(train) - off0) // B
pos = off0 + np.arange(B) * L
h = jnp.zeros((B, d))
t0 = time.time()
ema = None
log = open(f'{args.out}/log.txt', 'a')
for step in range(1, args.steps + 1):
    idx = pos[:, None] + np.arange(T + 1)[None, :]
    toks = jnp.asarray(train[idx].T.astype(np.int32))
    params, opt_state, loss, h = train_step(params, opt_state, toks, h)
    pos += T
    if step % 25 == 0 or step == 1:
        lv = float(loss)
        ema = lv if ema is None else 0.9 * ema + 0.1 * lv
        el = time.time() - t0
        msg = f'step {step} loss {lv:.4f} ema {ema:.4f} lr {float(sched(step)):.2e} tok/s {step * B * T / el:,.0f} elapsed {el / 60:.1f}m'
        print(msg, flush=True)
        log.write(msg + '\n'); log.flush()
    if step % args.eval_every == 0 or step == args.steps:
        vl = evaluate(params)
        msg = f'== step {step} val_loss {vl:.4f} (bpc {vl / math.log(2) / 2.766:.4f})'
        print(msg, flush=True)
        log.write(msg + '\n'); log.flush()
        pickle.dump({k: np.asarray(v) for k, v in params.items()}, open(f'{args.out}/params.pkl', 'wb'))
