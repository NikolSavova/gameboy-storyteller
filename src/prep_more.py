"""Encode the TinyStories stories after the first N (fresh data for continued training)."""
import sys, time
import numpy as np
from multiprocessing import Pool
from textnorm import iter_stories
import prep_data

SKIP = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
if __name__ == '__main__':
    t0 = time.time()
    stories = []
    for i, s in enumerate(iter_stories('../data/train.txt')):
        if i >= SKIP:
            stories.append(s)
    chunks = [stories[i:i + 20000] for i in range(0, len(stories), 20000)]
    with Pool(3, initializer=prep_data._init, initargs=('../data/bpe512.json',)) as pool:
        arrs = pool.map(prep_data._enc, chunks)
    arr = np.concatenate(arrs + [np.array([0], dtype=np.uint16)])
    arr.tofile('../data/train512b.u16')
    print(len(stories), 'stories', len(arr), 'tokens', time.time() - t0)
