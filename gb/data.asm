; =============================================================================
;  ROM data: lookup tables (bank 0) and model banks
; =============================================================================
SECTION "QS", ROM0, ALIGN[8]
QSTab:   INCBIN "build/qs.bin"          ; quarter squares: lo[0..511], hi[0..511]
SECTION "LutR", ROM0, ALIGN[8]
LutR:    INCBIN "build/lut_r.bin"
SECTION "LutZ", ROM0, ALIGN[8]
LutZ:    INCBIN "build/lut_z.bin"
SECTION "LutN", ROM0, ALIGN[8]
LutN:    INCBIN "build/lut_n.bin"
SECTION "Q6", ROM0, ALIGN[8]
Q6Tab:   INCBIN "build/q6.bin"
SECTION "Sh", ROM0, ALIGN[8]
ShTab:   INCBIN "build/sh.bin"          ; bigram scale table: lo page, hi page
SECTION "Bias", ROM0, ALIGN[8]
BiasTab: INCBIN "build/bias.bin"        ; lo v0-255, lo v256-511, hi v0-255, hi v256-511
SECTION "Exp", ROM0, ALIGN[8]
ExpTab:  INCBIN "build/exp.bin"         ; one page per temperature
SECTION "Font", ROM0
FontData: INCBIN "build/font.bin"

INCLUDE "build/prompts.inc"
INCLUDE "build/temps.inc"

SECTION "TokStr", ROMX[$4000], BANK[BANK_STR]
    INCBIN "build/tokstr.bin"
SECTION "Head0", ROMX[$4000], BANK[BANK_HEAD]
    INCBIN "build/head0.bin"
SECTION "Head1", ROMX[$4000], BANK[BANK_HEAD + 1]
    INCBIN "build/head1.bin"
SECTION "Gate0", ROMX[$4000], BANK[BANK_GATE]
    INCBIN "build/gate0.bin"
SECTION "Gate1", ROMX[$4000], BANK[BANK_GATE + 1]
    INCBIN "build/gate1.bin"
SECTION "Gate2", ROMX[$4000], BANK[BANK_GATE + 2]
    INCBIN "build/gate2.bin"

FOR N, 32
SECTION "Emb{d:N}", ROMX[$4000], BANK[BANK_EMB + N]
    INCBIN "build/emb.bin", N * 16384, 16384
ENDR

FOR N, 16
SECTION "Big{d:N}", ROMX[$4000], BANK[BANK_BIG + N]
    INCBIN "build/bigram.bin", N * 16384, 16384
ENDR

; tokenizer tables for typed openings (see gen_rom.py): bank BANK_STR, after the token strings
SECTION "Tokenizer", ROMX[$6000], BANK[BANK_STR]
CharTok::    INCBIN "build/merges.bin", 0, 128          ; ASCII -> base token id, 0 = unknown
MergeIdx::   INCBIN "build/merges.bin", 128, 1024       ; left id -> merge list pointer, 0 = none
MergeLists:: INCBIN "build/merges.bin", 1152            ; (right, result) words, ended by $FFFF
