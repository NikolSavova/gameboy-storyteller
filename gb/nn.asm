; =============================================================================
;  Neural network: ternary GRU step, lookup-table matmul, sampling
; =============================================================================

; ModelReset: h = 0, hq = 0, tables built from zeros
ModelReset:
    ld hl, wH16L
    ld bc, $300
    xor a
    call MemFill
    jp BuildTables

; ModelStep: input token in hTok; A = 1 to also compute next-token logits.
; Uses the tables built from hq(h_{t-1}); leaves tables built from hq(h_t).
ModelStep:
    ld [wDoHead], a
    ; gates: r, z (with token embedding) and U_n h
    ld a, BANK_GATE
    ld b, OUTP
    call MatmulJob
    call PollJoy
    ld a, BANK_GATE + 1
    ld b, OUTP + 2
    call MatmulJob
    call PollJoy
    ld a, BANK_GATE + 2
    ld b, OUTP + 4
    call MatmulJob
    call PollJoy
    call CopyEmb
    call GateUpdate
    call BuildTables
    ld a, [wDoHead]
    or a
    ret z
    ld a, BANK_HEAD
    ld b, OUTP
    call MatmulJob
    call PollJoy
    ld a, BANK_HEAD + 1
    ld b, OUTP + 2
    call MatmulJob
    call PollJoy
    jp HeadPost

; -----------------------------------------------------------------------------
; MatmulJob: 256 output rows of a ternary matrix against the current tables.
;   A = ROM bank holding the row stream (64 index bytes per row, from $4000)
;   B = output page: low bytes go to page B, high bytes to page B+1
; Each index byte selects one of 81 sums of 4 inputs (all ternary patterns),
; so one 8-bit add with carry handles four weights at once.
; -----------------------------------------------------------------------------
MatmulJob:
    ld [rROMB0], a
    ld a, b
    ldh [hOutPage], a
    di
    ld [wSavedSP], sp
    ld sp, $4000
    ld c, 0
    ld a, LOW(KINIT)
    ld b, HIGH(KINIT)
    ld h, TBASE
.row:
    FOR K, 0, 64, 2
        pop de
        ld l, e
        add a, [hl]
        jr nc, :+
        inc b
:
        IF (K + 1) % 3 == 0
            inc h
        ENDC
        ld l, d
        add a, [hl]
        jr nc, :+
        inc b
:
        IF (K + 2) % 3 == 0 && K + 2 < 64
            inc h
        ENDC
    ENDR
    ld e, a
    ldh a, [hOutPage]
    ld h, a
    ld l, c
    ld [hl], e
    inc h
    ld [hl], b
    inc c
    jr z, .done
    ld a, LOW(KINIT)
    ld b, HIGH(KINIT)
    ld h, TBASE
    jp .row
.done:
    ld hl, wSavedSP
    ld a, [hl+]
    ld h, [hl]
    ld l, a
    ld sp, hl
    ei
    ret

; -----------------------------------------------------------------------------
; BuildTables: for each group of 4 inputs x0..x3 of hq, write the 81 values
;   T[c] = 128 + sum_j (d_j - 1) * x_j,  c = d0 + 3 d1 + 9 d2 + 27 d3
; Groups are packed 3 per page (offsets 0, 81, 162) starting at TBASE.
; -----------------------------------------------------------------------------
BuildTables:
    xor a
    ldh [hSrc], a
    ld a, 64
    ldh [hGrp], a
    ld hl, TBASE << 8
.group:
    ld a, l
    cp 243
    jr nz, .samepage
    ld l, 0
    inc h
.samepage:
    push hl
    ldh a, [hSrc]
    ld l, a
    ld h, HQP
    ld a, [hl+]
    ld c, a                 ; x0
    ld a, [hl+]
    ld d, a                 ; x1
    ld a, [hl+]
    ld e, a                 ; x2
    ld a, [hl+]
    ld b, a                 ; x3
    ld a, l
    ldh [hSrc], a
    ld a, c
    add a, d
    add a, e
    add a, b
    ld h, a                 ; s = x0+x1+x2+x3
    ld a, b
    add a, a
    add a, b
    sub h
    sub h
    ld b, a                 ; B = x3 - 2(x0+x1+x2) = 3 x3 - 2 s
    ld a, c
    add a, d
    add a, a
    ld l, a
    ld a, e
    sub l
    ld e, a                 ; E = x2 - 2(x0+x1)
    ld a, d
    sub c
    sub c
    ld d, a                 ; D = x1 - 2 x0
    ld a, 128
    sub h                   ; base = 128 - s
    pop hl
    FOR D3, 3
        FOR D2, 3
            FOR D1, 3
                ld [hl+], a
                add a, c
                ld [hl+], a
                add a, c
                ld [hl+], a
                IF D1 < 2
                    add a, d
                ELIF D2 < 2
                    add a, e
                ELIF D3 < 2
                    add a, b
                ENDC
            ENDR
        ENDR
    ENDR
    ldh a, [hGrp]
    dec a
    ldh [hGrp], a
    jp nz, .group
    ret

; -----------------------------------------------------------------------------
; CopyEmb: copy the token's int8 gate embeddings (er | ez | en) to $C000-$C2FF
;   ROM: bank BANK_EMB + tok/16, address $4000 + (tok % 16) * 1024
; -----------------------------------------------------------------------------
CopyEmb:
    ldh a, [hTokL]
    ld c, a
    ldh a, [hTokH]
    ld b, a
    ld a, c
    swap a
    and $0F
    ld d, a
    ld a, b
    swap a
    and $F0
    or d
    add a, BANK_EMB
    ld [rROMB0], a
    ld a, c
    and $0F
    add a, a
    add a, a
    add a, $40
    ld h, a
    ld l, 0
    ld de, EMBR << 8
    ld b, 3
.page:
    ld c, 0
.byte:
    REPT 8
        ld a, [hl+]
        ld [de], a
        inc e
    ENDR
    ld a, e
    or a
    jr nz, .byte
    inc d
    dec b
    jr nz, .page
    ret

; -----------------------------------------------------------------------------
; GateUpdate: per channel i (in L), compute r, z, n and the new state h16, hq
; -----------------------------------------------------------------------------
GateUpdate:
    ld l, 0
.chan:
    ; ---- r = LUT_R[clamp((a_r >> K_R) + er)] ----
    ld h, OUTP + 1
    ld b, [hl]
    dec h
    ld c, [hl]
    SRA16_BC K_R
    ld h, EMBR
    ld a, [hl]
    ADD_SEXT_BC
    CLAMP8_BC
    xor $80
    ld e, a
    ld d, HIGH(LutR)
    ld a, [de]
    ldh [hR], a
    ; ---- z ----
    ld h, OUTP + 3
    ld b, [hl]
    dec h
    ld c, [hl]
    SRA16_BC K_Z
    ld h, EMBZ
    ld a, [hl]
    ADD_SEXT_BC
    CLAMP8_BC
    xor $80
    ld e, a
    ld d, HIGH(LutZ)
    ld a, [de]
    ldh [hZ], a
    ; ---- u8 = clamp(a_u >> K_U) ----
    ld h, OUTP + 5
    ld b, [hl]
    dec h
    ld c, [hl]
    SRA16_BC K_U
    CLAMP8_BC
    ; ---- t = (r * u8) >> 8 (signed) ----
    ld c, a
    ldh a, [hR]
    ld b, a
    push hl
    MUL8
    pop hl
    ld a, d
    bit 7, c
    jr z, .tpos
    sub b
.tpos:
    ; ---- n = LUT_N[clamp(en + t)] ----
    xor $80
    ld b, a
    ld h, EMBN
    ld a, [hl]
    xor $80
    add a, b
    jr c, .nhi
    sub 128
    jr nc, .nok
    xor a
    jr .nok
.nhi:
    add a, 128
    jr nc, .nok
    ld a, 255
.nok:
    ld e, a
    ld d, HIGH(LutN)
    ld a, [de]
    ; ---- n16 = n << 7 ----
    ld c, a
    sra a
    ldh [hN16H], a
    ld b, a
    ld a, c
    rrca
    and $80
    ldh [hN16L], a
    ld c, a
    ; ---- diff = h16 - n16 ----
    ld h, H16L
    ld a, [hl]
    sub c
    ldh [hDL], a
    inc h
    ld a, [hl]
    sbc a, b
    ldh [hDH], a
    ; ---- res = (z * diff + 128) >> 8 ----
    push hl
    ldh a, [hZ]
    ld b, a
    ldh a, [hDL]
    ld c, a
    MUL8
    ld a, e
    add a, 128
    ld a, d
    adc a, 0
    ldh [hT1], a
    ldh a, [hDH]
    ld c, a
    MUL8
    bit 7, c
    jr z, .dhpos
    ld a, d
    sub b
    ld d, a
.dhpos:
    ldh a, [hT1]
    add a, e
    ld e, a
    jr nc, .nc1
    inc d
.nc1:
    ; ---- h16 = n16 + res ----
    ldh a, [hN16L]
    add a, e
    ld e, a
    ldh a, [hN16H]
    adc a, d
    ld d, a
    pop hl
    ld h, H16L
    ld [hl], e
    inc h
    ld [hl], d
    ; ---- hq = Q6[h16 >> 7] ----
    ld a, e
    rla
    ld a, d
    rla
    xor $80
    ld e, a
    ld d, HIGH(Q6Tab)
    ld a, [de]
    ld h, HQP
    ld [hl], a
    inc l
    jp nz, .chan
    ret

; -----------------------------------------------------------------------------
; HeadPost: logits += SH[bigram[tok][v]] + bias[v]; track the max logit
; logits: v 0..255 at pages OUTP/OUTP+1, v 256..511 at OUTP+2/OUTP+3
; -----------------------------------------------------------------------------
HeadPost:
    ldh a, [hTokL]
    ld c, a
    ldh a, [hTokH]
    ld b, a
    ; bank = BANK_BIG + tok/32, address = $4000 + (tok % 32) * 512
    ld a, c
    swap a
    srl a
    and $07
    ld d, a
    ld a, b
    add a, a
    add a, a
    add a, a
    or d
    add a, BANK_BIG
    ld [rROMB0], a
    ld a, c
    and 31
    add a, a
    add a, $40
    ld d, a
    ld e, 0
    ; pass 1: add the bigram term
    ld a, OUTP
    call .bigram
    ld a, OUTP + 2
    call .bigram
    ; pass 2: add the bias, find the max
    xor a
    ldh [hMaxL], a
    ldh [hMaxH], a          ; biased: -32768
    ld a, OUTP
    ldh [hTmp], a
    ld a, HIGH(BiasTab)
    ldh [hTmp + 1], a
    call .bias
    ld a, OUTP + 2
    ldh [hTmp], a
    ld a, HIGH(BiasTab) + 1
    ldh [hTmp + 1], a
    jp .bias

.bigram:                    ; A = logit lo page; DE = bigram pointer
    ldh [hTmp], a
    ld l, 0
    ld b, HIGH(ShTab)
.bg:
    ld a, [de]
    inc de
    ld c, a
    ldh a, [hTmp]
    ld h, a
    ld a, [bc]
    add a, [hl]
    ld [hl], a
    inc b                   ; inc keeps the carry flag
    inc h
    ld a, [bc]
    adc a, [hl]
    ld [hl], a
    dec b
    inc l
    jr nz, .bg
    ret

.bias:
    ld l, 0
.bs:
    ldh a, [hTmp + 1]
    ld h, a
    ld c, [hl]              ; bias lo
    inc h
    inc h
    ld b, [hl]              ; bias hi
    ldh a, [hTmp]
    ld h, a
    ld a, [hl]
    add a, c
    ld [hl], a
    ld c, a
    inc h
    ld a, [hl]
    adc a, b
    ld [hl], a
    xor $80
    ld b, a                 ; biased hi
    ldh a, [hMaxH]
    cp b
    jr c, .newmax
    jr nz, .nomax
    ldh a, [hMaxL]
    cp c
    jr nc, .nomax
.newmax:
    ld a, b
    ldh [hMaxH], a
    ld a, c
    ldh [hMaxL], a
.nomax:
    inc l
    jr nz, .bs
    ret

; -----------------------------------------------------------------------------
; Sample: w_v = EXP[min((max - l_v) >> K_S, 255)], draw from sum(w), -> hTok
; -----------------------------------------------------------------------------
Sample:
    ld a, [wTempSel]
    add a, HIGH(ExpTab)
    ldh [hExpPage], a
    ldh a, [hMaxH]
    xor $80
    ldh [hMaxH], a          ; unbiased max hi
    xor a
    ldh [hSumL], a
    ldh [hSumH], a
    ld a, OUTP
    call .weights
    ld a, OUTP + 2
    call .weights
    call Rand16
    call Mul16Hi            ; BC = (rand * sum) >> 16
    ld a, c
    ldh [hTgtL], a
    ld a, b
    ldh [hTgtH], a
    ; scan cumulative weights
    ld de, 0
    ld h, OUTP
    call .scan
    jr c, .found0
    ld h, OUTP + 2
    call .scan
    jr c, .found1
    ld a, 255               ; fallback (cannot happen): last token
    ldh [hTokL], a
    ld a, 1
    ldh [hTokH], a
    ret
.found0:
    ld a, l
    ldh [hTokL], a
    xor a
    ldh [hTokH], a
    ret
.found1:
    ld a, l
    ldh [hTokL], a
    ld a, 1
    ldh [hTokH], a
    ret

.weights:                   ; A = logit lo page
    ld h, a
    ld l, 0
.w:
    ldh a, [hMaxL]
    sub [hl]
    ld c, a
    inc h
    ldh a, [hMaxH]
    sbc a, [hl]
    ld b, a
    dec h
    SRL16_BC K_S
    ld a, b
    or a
    ld a, c
    jr z, .inrange
    ld a, 255
.inrange:
    ld c, a
    ldh a, [hExpPage]
    ld b, a
    ld a, [bc]
    ld [hl], a              ; weight replaces the logit low byte
    ld b, a
    ldh a, [hSumL]
    add a, b
    ldh [hSumL], a
    jr nc, .ns
    ldh a, [hSumH]
    inc a
    ldh [hSumH], a
.ns:
    inc l
    jr nz, .w
    ret

.scan:                      ; H = page; DE = running sum. Returns carry set + L on hit
    ld l, 0
.s:
    ld a, [hl]
    add a, e
    ld e, a
    jr nc, .sn
    inc d
.sn:
    ldh a, [hTgtH]
    cp d
    jr c, .hit              ; d > tgtH
    jr nz, .next
    ldh a, [hTgtL]
    cp e
    jr c, .hit              ; e > tgtL
.next:
    inc l
    jr nz, .s
    and a                   ; clear carry
    ret
.hit:
    scf
    ret

; Rand16: 16-bit xorshift (7, 9, 8) on hRandH:hRandL -> HL
Rand16:
    ldh a, [hRandH]
    ld h, a
    ldh a, [hRandL]
    ld l, a
    ld a, h
    rra
    ld a, l
    rra
    xor h
    ld h, a
    ld a, l
    rra
    ld a, h
    rra
    xor l
    ld l, a
    xor h
    ld h, a
    ld a, l
    ldh [hRandL], a
    ld a, h
    ldh [hRandH], a
    ret

; Mul16Hi: BC = (HL * hSum) >> 16
Mul16Hi:
    ld bc, 0
    ld de, 0
    ld a, 16
    ldh [hCnt], a
.loop:
    sla e
    rl d
    rl c
    rl b
    add hl, hl
    jr nc, .skip
    ldh a, [hSumL]
    add a, e
    ld e, a
    ldh a, [hSumH]
    adc a, d
    ld d, a
    jr nc, .skip
    inc bc
.skip:
    ldh a, [hCnt]
    dec a
    ldh [hCnt], a
    jr nz, .loop
    ret
