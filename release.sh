#!/bin/bash
# usage: [EOS_BIAS=nats] release.sh <run_dir> <out_dir>
# export the trained params -> integer model -> ROM, then verify it in two emulators.
set -e
RUN=$(realpath "$1"); OUT=$(realpath -m "$2")
ROOT=$(dirname "$(realpath "$0")")
mkdir -p "$OUT"
cd "$ROOT/src"
python3 export.py "$RUN" 256 "${EOS_BIAS:-0}"   # EOS_BIAS: nats added to the end-of-story logit
python3 -c "
import numpy as np
from gbref import IntModel
m = IntModel('$RUN/intmodel.npz')
v = np.fromfile('../data/valid512.u16', dtype=np.uint16)
print('integer model val loss, scored from story starts (nats/token):', round(m.story_loss(v), 4))
"
cd "$ROOT/gb" && ./build.sh "$RUN/intmodel.npz"
cp build/storyteller.gbc build/storyteller.sym build/meta.json "$OUT/"
cd "$ROOT/src"
python3 - <<EOF 2>&1 | grep -v -i "warning\|sdl" | grep -v "^GB \|^REF"
import emu_test
emu_test.ROM = '$OUT/storyteller.gbc'; emu_test.SYM = '$OUT/storyteller.sym'
assert emu_test.main('$RUN/intmodel.npz', n_tokens=400, prompt_sel=0, shots='$OUT/pyboy')
assert emu_test.main('$RUN/intmodel.npz', n_tokens=400, prompt_sel=5)
EOF
cd "$ROOT/web"
node test_node.js "$OUT/storyteller.gbc" "$OUT/storyteller.sym" 300 1 > "$OUT/node.json"
cd "$ROOT/src"
python3 - <<EOF
import json
from gbref import IntModel, generate
from bpe import BPE
r = json.load(open('$OUT/node.json'))
m = IntModel('$RUN/intmodel.npz'); tok = BPE.load('../data/bpe512.json')
meta = json.load(open('$OUT/meta.json'))
ref = generate(m, tok.encode('One day,'), n_max=len(r['toks']), temp_idx=meta['default_temp'], seed=r['seed'])
assert ref == r['toks'], 'gbc.js mismatch'
print('gbc.js emulator: MATCH', len(ref), 'tokens')
EOF
python3 samples.py "$RUN/intmodel.npz" 1,2 6 > "$OUT/samples.txt"
python3 record_gif.py "$OUT/storyteller.gbc" "$OUT/demo.gif" 45 0
echo "release ok -> $OUT"
