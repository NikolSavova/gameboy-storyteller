"""Run the ROM in PyBoy, capture generated tokens, compare with the bit-exact numpy reference."""
import sys, time, json
import numpy as np
from pyboy import PyBoy
from gbref import IntModel, generate, xorshift16
from bpe import BPE

ROM = '../gb/build/storyteller.gbc'
SYM = '../gb/build/storyteller.sym'


def load_syms(path):
    syms = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith(';'):
            continue
        a, name = line.split()
        bank, addr = a.split(':')
        syms[name] = int(addr, 16)
    return syms


def main(npz, n_tokens=40, prompt_sel=0, shots=None, seed_override=None, custom_text=None):
    """custom_text: type this opening on the keyboard screen instead of picking prompt_sel."""
    S = load_syms(SYM)
    meta = json.load(open(SYM.replace('storyteller.sym', 'meta.json')))
    pb = PyBoy(ROM, window='null', cgb=True, sound_emulated=False)
    pb.set_emulation_speed(0)
    mem = pb.memory
    for _ in range(120):
        pb.tick(1, False)
    print('KEY1 (speed):', hex(mem[0xFF4D]), 'LCDC', hex(mem[0xFF40]))
    if shots:
        pb.tick(1, True)
        pb.screen.image.convert('RGB').save(f'{shots}_menu.png')
    if custom_text is None:
        for _ in range(prompt_sel):
            pb.button('down'); pb.tick(4, False)
        pb.button('a')
        pb.tick(2, False)
        prompt_text = meta['prompts'][prompt_sel][1]
    else:                       # the entry after the fixed prompts opens the keyboard screen
        for _ in range(len(meta['prompts'])):
            pb.button('down'); pb.tick(4, False)
        pb.button('a')
        while mem[S['hOskOn']] != 1:
            pb.tick(1, False)
        for c in custom_text + '\r':       # typed through the mailbox; \r = done
            while mem[S['hInj']]:
                pb.tick(1, False)
            mem[S['hInj']] = ord(c)
            pb.tick(1, False)
        while mem[S['wPhase']] != 1:
            pb.tick(1, False)
        pb.tick(1, False)
        prompt_text = custom_text.strip(' ')
    frame0 = pb.frame_count if hasattr(pb, 'frame_count') else 0
    seed = mem[S['wSeed']] | (mem[S['wSeed'] + 1] << 8)
    print('seed', hex(seed), 'phase', mem[S['wPhase']])
    toks, frames = [], []
    last = 0
    f = 0
    t0 = time.time()
    while len(toks) < n_tokens:
        pb.tick(1, False)
        f += 1
        cnt = mem[S['wTokCount']] | (mem[S['wTokCount'] + 1] << 8)
        if cnt != last:
            assert cnt == last + 1, (cnt, last)
            last = cnt
            toks.append(mem[S['hTokL']] | (mem[S['hTokH']] << 8))
            frames.append(f)
            if toks[-1] == 0:
                break
        if f > 60 * 60 * 10:
            print('timeout'); break
    el = time.time() - t0
    if shots:
        pb.tick(1, True)
        pb.screen.image.convert('RGB').save(f'{shots}_story.png')
    pb.stop(save=False)
    m = IntModel(npz)
    tok = BPE.load('../data/bpe512.json')
    ids = tok.encode(prompt_text) if prompt_text else []
    ref = generate(m, ids, n_max=len(toks), temp_idx=meta['default_temp'], seed=seed)
    ok = ref[:len(toks)] == toks
    df = np.diff([0] + frames)
    print(f'emulated {f} frames in {el:.1f}s; frames/token: first {df[0]}, median {np.median(df[1:]):.1f}')
    print(f'=> {59.73 / np.median(df[1:]):.2f} tokens/s on hardware')
    print('GB :', repr(prompt_text + tok.decode([t for t in toks if t])))
    print('REF:', repr(prompt_text + tok.decode([t for t in ref if t])))
    print('MATCH' if ok else 'MISMATCH', len(toks), 'tokens')
    if not ok:
        for i, (a, b) in enumerate(zip(toks, ref)):
            if a != b:
                print('first mismatch at', i, a, b); break
    return ok


if __name__ == '__main__':
    npz = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    main(npz, n_tokens=n, shots='emu_shot')   # writes emu_shot_menu.png and emu_shot_story.png here
