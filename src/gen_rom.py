"""Generate the Game Boy ROM data (binary blobs + include files) from an exported integer model."""
import os
import sys
import json
import numpy as np
from bpe import BPE
from font import font_bytes

BANK_STR = 1
BANK_HEAD = 2      # 2 banks
BANK_GATE = 4      # 3 banks
BANK_EMB = 8       # 32 banks, 16 tokens x 1024 bytes
BANK_BIG = 40      # 16 banks, 32 tokens x 512 bytes

PROMPTS = [
    ('Once upon a time', 'Once upon a time'),
    ('One day,', 'One day,'),
    ('Lily and Ben', 'Lily and Ben'),
    ('The little dog', 'The little dog'),
    ('Tom wanted', 'Tom wanted'),
    ('(surprise me)', ''),
]


def stream_bytes(T):
    """T: ternary [rows, 256] -> 64 index bytes per row: (k%3)*81 + sum_j (w_j+1)*3^j."""
    rows, n = T.shape
    assert n == 256 and rows == 256
    W = (T.astype(np.int32) + 1).reshape(rows, 64, 4)
    code = W[:, :, 0] + 3 * W[:, :, 1] + 9 * W[:, :, 2] + 27 * W[:, :, 3]
    k = np.arange(64)
    idx = (k % 3)[None, :] * 81 + code
    assert idx.max() < 243
    return idx.astype(np.uint8).tobytes()


def quarter_squares():
    n = np.arange(512)
    qs = (n * n) // 4
    return (qs & 0xFF).astype(np.uint8).tobytes(), (qs >> 8).astype(np.uint8).tobytes()


def main(npz, bpe_path, out):
    os.makedirs(out, exist_ok=True)
    m = dict(np.load(npz))
    d, V = int(m['d']), int(m['V'])
    assert d == 256 and V == 512
    tok = BPE.load(bpe_path)

    def w(name, data):
        open(f'{out}/{name}', 'wb').write(bytes(data))

    # matmul weight streams
    w('head0.bin', stream_bytes(m['To'][:256]))
    w('head1.bin', stream_bytes(m['To'][256:]))
    w('gate0.bin', stream_bytes(m['Tr']))
    w('gate1.bin', stream_bytes(m['Tz']))
    w('gate2.bin', stream_bytes(m['Tu']))

    # embeddings: per token [er | ez | en | pad] 1024 bytes, 16 tokens per bank
    E8 = m['E8'].astype(np.int8)
    emb = np.zeros((V, 1024), np.uint8)
    emb[:, :768] = E8.view(np.uint8)
    w('emb.bin', emb.tobytes())

    # bigram int8 rows, 512 bytes per token
    w('bigram.bin', m['Bg8'].astype(np.int8).view(np.uint8).tobytes())

    # bias16 split lo/hi pages: [lo v0..255][lo v256..511][hi v0..255][hi v256..511]
    b = m['bias16'].astype(np.int64) & 0xFFFF
    w('bias.bin', np.concatenate([(b & 0xFF), (b >> 8)]).astype(np.uint8).tobytes())

    # LUTs indexed by (idx + 128)
    w('lut_r.bin', m['lut_r'].astype(np.uint8).tobytes())
    w('lut_z.bin', m['lut_z'].astype(np.uint8).tobytes())
    w('lut_n.bin', m['lut_n'].astype(np.int8).view(np.uint8).tobytes())
    w('q6.bin', m['q6'].astype(np.int8).view(np.uint8).tobytes())
    # SH tables indexed by raw byte b: sext(b) << k_b
    bb = np.arange(256)
    sb = np.where(bb >= 128, bb - 256, bb) << int(m['k_b'])
    sb = sb & 0xFFFF
    w('sh.bin', np.concatenate([sb & 0xFF, sb >> 8]).astype(np.uint8).tobytes())
    qlo, qhi = quarter_squares()
    w('qs.bin', qlo + qhi)
    w('exp.bin', m['exp_tabs'].astype(np.uint8).tobytes())
    w('font.bin', font_bytes())

    # token strings: offset table (512 x 2, absolute $4000-based) + strings (len-prefixed)
    strs = bytearray()
    offs = []
    base = 0x4000 + 2 * V
    for i, s in enumerate(tok.vocab):
        if i == 0:
            s = ''
        bs = s.encode('ascii')
        offs.append(base + len(strs))
        strs.append(len(bs))
        strs += bs
    tbl = bytearray()
    for o in offs:
        tbl += bytes([o & 0xFF, o >> 8])
    assert len(tbl) + len(strs) <= 0x2000      # the tokenizer tables start at $6000
    w('tokstr.bin', tbl + strs)

    # tokenizer tables for typed openings, bank BANK_STR at $6000:
    #   $6000 char -> base token id (0 = not in the vocabulary)
    #   $6080 per left token id: pointer to its merge list (0 = no merges)
    #   $6480 merge lists: (right id, result id) as little-endian words, ended by $FFFF
    # The ROM picks the pair with the smallest result id, which only equals BPE's
    # lowest-rank-first rule because result ids are assigned in merge order:
    nbase = len(tok.vocab) - len(tok.merges)
    assert all(tok.tok_id[a + b] == nbase + r for r, (a, b) in enumerate(tok.merges))
    char_tok = bytearray(128)
    for i in range(1, nbase):
        char_tok[ord(tok.vocab[i])] = i
    by_left = {}
    for a, b in tok.merges:
        by_left.setdefault(tok.tok_id[a], []).append((tok.tok_id[b], tok.tok_id[a + b]))
    idx = bytearray(2 * V)
    lists = bytearray()
    for left in sorted(by_left):
        p = 0x6480 + len(lists)
        idx[2 * left], idx[2 * left + 1] = p & 0xFF, p >> 8
        for right, res in by_left[left]:
            lists += bytes([right & 0xFF, right >> 8, res & 0xFF, res >> 8])
        lists += b'\xff\xff'
    blob = char_tok + idx + lists
    assert len(char_tok) + len(idx) == 0x480 and 0x6000 + len(blob) <= 0x8000
    w('merges.bin', blob)

    # prompts
    lines = ['; generated prompts', 'SECTION "Prompts", ROM0', 'PromptTable:']
    for i in range(len(PROMPTS)):
        lines.append(f'    dw Prompt{i}')
    for i, (label, text) in enumerate(PROMPTS):
        ids = tok.encode(text) if text else []
        assert tok.decode(ids) == text
        lines.append(f'Prompt{i}:')
        lines.append(f'    db {len(label)}, "{label}"')
        lines.append(f'    db {len(text)}, "{text}"' if text else '    db 0')
        lines.append(f'    db {len(ids)}')
        if ids:
            lines.append('    dw ' + ', '.join(str(x) for x in ids))
    lines.append(f'DEF NUM_PROMPTS EQU {len(PROMPTS)}')
    open(f'{out}/prompts.inc', 'w').write('\n'.join(lines) + '\n')

    temps = [float(t) for t in m['temps']]
    inc = f"""; generated model constants
DEF HID EQU {d}
DEF VOCAB EQU {V}
DEF K_R EQU {int(m['k_r'])}
DEF K_Z EQU {int(m['k_z'])}
DEF K_U EQU {int(m['k_u'])}
DEF K_S EQU {int(m['k_s'])}
DEF NUM_TEMPS EQU {len(temps)}
DEF DEFAULT_TEMP EQU {temps.index(0.7)}
DEF BANK_STR EQU {BANK_STR}
DEF BANK_HEAD EQU {BANK_HEAD}
DEF BANK_GATE EQU {BANK_GATE}
DEF BANK_EMB EQU {BANK_EMB}
DEF BANK_BIG EQU {BANK_BIG}
"""
    open(f'{out}/model.inc', 'w').write(inc)
    temp_txt = ['SECTION "TempNames", ROM0', 'TempNames:']
    for t in temps:
        temp_txt.append(f'    db "{t:.1f}"')
    open(f'{out}/temps.inc', 'w').write('\n'.join(temp_txt) + '\n')
    json.dump({'temps': temps, 'prompts': PROMPTS, 'default_temp': temps.index(0.7)}, open(f'{out}/meta.json', 'w'))
    print('rom data written to', out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
