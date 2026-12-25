"""Print sample stories from the exact integer model (what the cartridge would write)."""
import sys
import numpy as np
from gbref import IntModel, generate
from bpe import BPE

m = IntModel(sys.argv[1])
tok = BPE.load('../data/bpe512.json')
prompts = ['Once upon a time', 'One day,', 'Lily and Ben', 'The little dog', 'Tom wanted', '']
temps = list(m.m['temps'])
for ti in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '2').split(',')]:
    print(f'===== temperature {temps[ti]} =====')
    for i, p in enumerate(prompts[:int(sys.argv[3]) if len(sys.argv) > 3 else 3]):
        out = generate(m, tok.encode(p) if p else [], n_max=400, temp_idx=ti, seed=1000 + 7 * i)
        txt = p + tok.decode([t for t in out if t])
        print(f'--- [{len(out)} tokens{", ended" if out and out[-1] == 0 else ""}]\n{txt}\n')
