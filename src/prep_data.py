"""Train the BPE tokenizer and encode TinyStories into uint16 token streams."""
import sys, time
import numpy as np
from collections import Counter
from multiprocessing import Pool
from textnorm import iter_stories
from bpe import pretokenize, train_bpe, BPE, EOS

V = int(sys.argv[1]) if len(sys.argv) > 1 else 512
N_TRAIN = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
OUT = '../data'

_bpe = None
def _init(path):
    global _bpe
    _bpe = BPE.load(path)

def _enc(stories):
    out = []
    for s in stories:
        out.append(EOS)
        out.extend(_bpe.encode(s))
    return np.array(out, dtype=np.uint16)

if __name__ == '__main__':
    t0 = time.time()
    sample = list(iter_stories(f'{OUT}/train.txt', limit=200000))
    pc = Counter()
    for s in sample:
        pc.update(pretokenize(s))
    charset = set(''.join(pc.keys()))
    vocab, merges = train_bpe(pc, V, charset)
    tok = BPE(vocab, merges)
    tok.save(f'{OUT}/bpe{V}.json')
    print('tokenizer trained', len(vocab), time.time() - t0, flush=True)
    for split, path, limit in [('valid', f'{OUT}/valid.txt', None), ('train', f'{OUT}/train.txt', N_TRAIN)]:
        stories = list(iter_stories(path, limit=limit))
        chunks = [stories[i:i + 20000] for i in range(0, len(stories), 20000)]
        with Pool(4, initializer=_init, initargs=(f'{OUT}/bpe{V}.json',)) as pool:
            arrs = pool.map(_enc, chunks)
        arr = np.concatenate(arrs + [np.array([EOS], dtype=np.uint16)])
        arr.tofile(f'{OUT}/{split}{V}.u16')
        nchar = sum(len(s) + 1 for s in stories)
        print(split, len(stories), 'stories', len(arr), 'tokens', f'{nchar/len(arr):.3f} chars/tok', time.time() - t0, flush=True)
