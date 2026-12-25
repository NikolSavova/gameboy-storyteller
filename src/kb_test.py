"""PyBoy test of typed openings: the ROM's tokenizer must give the same ids as BPE.encode().

Types random and real-text openings into the keyboard screen through the HRAM mailbox
(the same path the web page uses), presses done, and reads back the prompt record that
the ROM stores in WRAM bank 2.

usage: python3 kb_test.py [n_cases] [rom] [sym]
"""
import io
import json
import random
import sys
from pyboy import PyBoy
from bpe import BPE
from emu_test import load_syms

INJ_DEL, INJ_DONE = 8, 13


class KbRom:
    def __init__(self, rom, sym):
        self.S = load_syms(sym)
        self.pb = PyBoy(rom, window='null', cgb=True, sound_emulated=False)
        self.pb.set_emulation_speed(0)
        self.m = self.pb.memory
        self.pb.tick(120, False)

    def open_keyboard(self, n_prompts):
        for _ in range(n_prompts):
            self.pb.button('down'); self.pb.tick(4, False)
        self.pb.button('a')
        for _ in range(60):
            self.pb.tick(1, False)
            if self.m[self.S['hOskOn']] == 1:
                return
        raise RuntimeError('keyboard screen did not open')

    def inject(self, code):
        a = self.S['hInj']
        while self.m[a]:
            self.pb.tick(1, False)
        self.m[a] = code
        self.pb.tick(1, False)

    def type_text(self, text):
        for c in text:
            self.inject(ord(c))
        while self.m[self.S['hInj']]:
            self.pb.tick(1, False)

    def done(self):
        self.inject(INJ_DONE)
        for _ in range(600):
            self.pb.tick(1, False)
            if self.m[self.S['wPhase']] == 1:
                return
        raise RuntimeError('story did not start')

    def record(self):
        a = self.S['wCustRec']
        rec = [self.m[2, a + i] for i in range(190)]
        n_text = rec[1]
        text = bytes(rec[2:2 + n_text]).decode('ascii')
        n = rec[2 + n_text]
        ids = [rec[3 + n_text + 2 * i] | (rec[4 + n_text + 2 * i] << 8) for i in range(n)]
        return text, ids


def cases(n, tok, seed=1):
    rng = random.Random(seed)
    chars = [c for c in tok.vocab[1:85] if c != '\n']
    letters = [c for c in chars if c.isalpha()]
    punct = [c for c in chars if not c.isalnum() and c != ' ']
    fixed = ['', ' ', '   ', 'a', "'", "''", "'s", "'ll", "'re'", " 's", "x'ss", "'sun", "'r", "'l",
             "don't", "I'm", "you're", "we've", "they'll", "she'd", "Tom's dog's toy", '123', ' 1 2',
             '!!!', ' ?!', 'a  b', '  leading', 'trailing  ', '  both  ', 'Hello, world!',
             '"Hi," said Mom.', 'x' * 60, 'ab' * 30, 'The end. ' * 6, '9 lives', 'a-b_c(d)e[f]g',
             'Once upon a time', 'One day,', 'Lily and Ben', '(surprise me)',
             ('abcdefghij ' * 6)[:60], 'a' * 20 + ' b', 'Twenty letters here! And then more words after it']
    out = list(fixed)
    try:                     # real text, if the TinyStories validation file is there (see the README)
        valid = open('../data/valid.txt', encoding='utf-8').read(400000)
        lines = [l for l in valid.split('\n') if l.strip()]
    except FileNotFoundError:
        lines = []
    while len(out) < n:
        r = rng.random()
        if r < 0.4 and lines:                         # real text: a slice of a validation line
            l = rng.choice(lines)
            i = rng.randrange(len(l))
            s = ''.join(c for c in l[i:i + rng.randint(1, 60)] if c in chars)
        else:                                         # random mix with the awkward cases
            s = ''
            while len(s) < rng.randint(1, 60):
                k = rng.random()
                if k < 0.45:
                    s += ''.join(rng.choice(letters) for _ in range(rng.randint(1, 9)))
                elif k < 0.7:
                    s += ' ' * rng.choice([1, 1, 1, 2, 3])
                elif k < 0.8:
                    s += "'" + rng.choice(['s', 't', 're', 've', 'm', 'll', 'd', 'r', 'l', 'x', ''])
                elif k < 0.9:
                    s += ''.join(rng.choice(punct) for _ in range(rng.randint(1, 3)))
                else:
                    s += rng.choice('0123456789') * rng.randint(1, 3)
            s = s[:60]
        out.append(s)
    return out[:n]


def main(n=400, rom='../gb/build/storyteller.gbc', sym='../gb/build/storyteller.sym'):
    tok = BPE.load('../data/bpe512.json')
    meta = json.load(open(sym.replace('storyteller.sym', 'meta.json')))
    kb = KbRom(rom, sym)
    kb.open_keyboard(len(meta['prompts']))    # the menu entry after the fixed prompts
    state = io.BytesIO()
    kb.pb.save_state(state)
    ok = differ = 0
    fails = []
    for s in cases(n, tok):
        state.seek(0)
        kb.pb.load_state(state)
        kb.type_text(s)
        kb.done()
        text, ids = kb.record()
        if ids != tok.encode(text):
            fails.append((s, text, ids, tok.encode(text)))
        else:
            ok += 1
        if text != s.strip(' '):
            differ += 1        # the ROM refused a character: not in the vocabulary, or the field was full
    kb.pb.stop(save=False)
    print(f'tokenizer: {ok}/{n} typed openings give the same ids as BPE.encode '
          f'({differ} changed on the way in: a character outside the vocabulary, or a full field)')
    for f in fails[:5]:
        print('  MISMATCH', repr(f[0]), '->', repr(f[1]), f[2], 'expected', f[3])
    return not fails


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    args = sys.argv[2:4]
    sys.exit(0 if main(n, *args) else 1)
