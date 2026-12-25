"""Tiny character-level BPE (GPT-2 style pre-tokenization) for ASCII TinyStories."""
import re
import json
from collections import Counter, defaultdict

PAT = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+|\n| +")
EOS = 0


def pretokenize(text):
    return PAT.findall(text)


def train_bpe(piece_counts, vocab_size, charset):
    """piece_counts: Counter of pre-tokenized pieces. Returns (vocab list of strings, merges list)."""
    vocab = ['<eos>'] + sorted(charset)
    tok_id = {s: i for i, s in enumerate(vocab)}
    words = []  # list of [list of token strings, count]
    for p, n in piece_counts.items():
        words.append([list(p), n])
    pair_counts = Counter()
    pair_where = defaultdict(set)
    for wi, (syms, n) in enumerate(words):
        for a, b in zip(syms, syms[1:]):
            pair_counts[(a, b)] += n
            pair_where[(a, b)].add(wi)
    merges = []
    while len(vocab) < vocab_size and pair_counts:
        (a, b), cnt = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
        if cnt <= 0:
            break
        new = a + b
        merges.append((a, b))
        vocab.append(new)
        tok_id[new] = len(vocab) - 1
        for wi in list(pair_where[(a, b)]):
            syms, n = words[wi]
            # remove old pair counts of this word
            for x, y in zip(syms, syms[1:]):
                pair_counts[(x, y)] -= n
                if pair_counts[(x, y)] <= 0:
                    del pair_counts[(x, y)]
                pair_where[(x, y)].discard(wi)
            out = []
            i = 0
            while i < len(syms):
                if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                    out.append(new)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            words[wi][0] = out
            for x, y in zip(out, out[1:]):
                pair_counts[(x, y)] += n
                pair_where[(x, y)].add(wi)
        pair_where.pop((a, b), None)
    return vocab, merges


class BPE:
    def __init__(self, vocab, merges):
        self.vocab = vocab
        self.merges = [tuple(m) for m in merges]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.tok_id = {s: i for i, s in enumerate(vocab)}
        self.cache = {}

    def encode_piece(self, p):
        r = self.cache.get(p)
        if r is not None:
            return r
        syms = list(p)
        while len(syms) > 1:
            best = None
            for i in range(len(syms) - 1):
                rk = self.rank.get((syms[i], syms[i + 1]))
                if rk is not None and (best is None or rk < best[0]):
                    best = (rk, i)
            if best is None:
                break
            i = best[1]
            syms = syms[:i] + [syms[i] + syms[i + 1]] + syms[i + 2:]
        ids = [self.tok_id[s] for s in syms if s in self.tok_id]
        self.cache[p] = ids
        return ids

    def encode(self, text):
        out = []
        for p in pretokenize(text):
            out.extend(self.encode_piece(p))
        return out

    def decode(self, ids):
        return ''.join(self.vocab[i] if i != EOS else '\n<eos>\n' for i in ids)

    def save(self, path):
        json.dump({'vocab': self.vocab, 'merges': self.merges}, open(path, 'w'))

    @staticmethod
    def load(path):
        d = json.load(open(path))
        return BPE(d['vocab'], d['merges'])
