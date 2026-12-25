; =============================================================================
;  Typed openings: an on-screen keyboard, and a tokenizer that matches src/bpe.py
; =============================================================================
DEF KB_TXT     EQU 1        ; first screen row of the text field (5 rows, word wrapped)
DEF KB_TXTROWS EQU 5
DEF KB_TOP     EQU 7        ; screen row of the first row of character keys
DEF KB_ROWS    EQU 5        ; rows of character keys; row 5 holds SHIFT SPACE DEL GO
DEF KB_SPEC    EQU 13       ; screen row of the special keys
DEF INJ_DEL    EQU 8        ; mailbox codes written to hInj by the web page
DEF INJ_DONE   EQU 13

; Scratch in the matmul table area, which is free while the model is not running.
DEF sText   EQU $C000       ; typed text, CUSTOM_MAX bytes
DEF sLen    EQU $C040
DEF sRow    EQU $C041       ; selected key
DEF sCol    EQU $C042
DEF sShift  EQU $C043
DEF sAttr   EQU $C044
DEF sPos    EQU $C045       ; tokenizer state
DEF sStart  EQU $C046
DEF sEnd    EQU $C047
DEF sNSym   EQU $C048
DEF sNIds   EQU $C049
DEF sI      EQU $C04A
DEF sBestI  EQU $C04B
DEF sBest   EQU $C04C       ; 2 bytes
DEF sIds    EQU $C100       ; token ids of the whole text, 2 bytes each
DEF sSym    EQU $C200       ; symbols of the piece being merged, 2 bytes each
DEF sRec    EQU $C300       ; staging copy of the prompt record

Keyboard:
    ld a, 3
    ld [wPhase], a
    call ScreenClear
    call KbLoad
    xor a
    ld [sRow], a
    ld [sCol], a
    ldh [hInj], a
    ld a, [sLen]            ; capitals on for the first letter
    or a
    ld a, 0
    jr nz, .sh
    inc a
.sh:
    ld [sShift], a
    ld hl, StrKbTitle
    ld bc, (0 << 8) | 1
    call DrawStrZ
    ld hl, StrKbSpecial
    ld bc, (KB_SPEC << 8) | 0
    call DrawStrZ
    ld hl, StrKbHint
    ld bc, (15 << 8) | 1
    call DrawStrZ
    call KbDrawKeys
    call KbDrawText
    ld hl, StrKbStatus
    call DrawStatus
    ld a, 1
    call KbMark
    ld a, 1
    ldh [hOskOn], a
.loop:
    halt
    nop
    ld a, [wFrame]
    ld b, a
    ldh a, [hRandL]
    add a, b
    ldh [hRandL], a
    ldh a, [hInj]           ; a character typed on the web page's keyboard?
    or a
    jr z, .pad
    ld b, a
    xor a
    ldh [hInj], a
    ld a, b
    cp INJ_DEL
    jr z, .del
    cp INJ_DONE
    jp z, KbDone
    call KbInsert
    jr .loop
.pad:
    call ReadJoy
    ld a, [wJoyNew]
    bit B_PAD_UP, a
    jr nz, .up
    bit B_PAD_DOWN, a
    jr nz, .down
    bit B_PAD_LEFT, a
    jr nz, .left
    bit B_PAD_RIGHT, a
    jp nz, .right
    bit B_PAD_A, a
    jr nz, .press
    bit B_PAD_B, a
    jr nz, .del
    bit B_PAD_START, a
    jp nz, KbDone
    bit B_PAD_SELECT, a
    jr nz, .shiftkey
    jr .loop
.del:
    ld a, [sLen]
    or a
    jp z, KbExit            ; B with nothing typed goes back to the menu
    call KbDelete
    jr .loop
.shiftkey:
    call KbToggleShift
    jr .loop
.press:
    ld a, [sRow]
    cp KB_ROWS
    jr z, .special
    call KbKeyChar
    call KbInsert
    jr .loop
.special:
    call KbSpecialIdx
    or a
    jr z, .shiftkey
    dec a
    jr z, .space
    dec a
    jr z, .del
    jp KbDone
.space:
    ld a, ' '
    call KbInsert
    jp .loop
.up:
    ld a, [sRow]
    or a
    jp z, .loop
    dec a
    jr .setrow
.down:
    ld a, [sRow]
    cp KB_ROWS
    jp z, .loop
    inc a
.setrow:
    push af
    xor a
    call KbMark
    pop af
    ld [sRow], a
    jr .mark
.left:
    ld a, [sRow]
    cp KB_ROWS
    jr z, .sleft
    ld a, [sCol]
    or a
    jp z, .loop
    dec a
    jr .setcol
.sleft:
    call KbSpecialIdx
    or a
    jp z, .loop
    dec a
    jr .setspec
.right:
    ld a, [sRow]
    cp KB_ROWS
    jr z, .sright
    ld a, [sCol]
    cp 9
    jp z, .loop
    inc a
    jr .setcol
.sright:
    call KbSpecialIdx
    cp 3
    jp z, .loop
    inc a
.setspec:
    ld e, a
    ld d, 0
    ld hl, SpecStart
    add hl, de
    ld a, [hl]
.setcol:
    push af
    xor a
    call KbMark
    pop af
    ld [sCol], a
.mark:
    ld a, 1
    call KbMark
    jp .loop

KbExit:
    xor a
    call KbMark
    xor a
    ldh [hOskOn], a
    ld [sNIds], a           ; sLen is 0 here
    call KbSave
    jp Menu

KbDone:
    xor a
    call KbMark
    xor a
    ldh [hOskOn], a
    call KbTrim
    call Tokenize
    call KbSave
    ld a, NUM_PROMPTS
    ld [wPromptSel], a
    call SeedRng
    jp Story

; KbKeyChar: A = character of the selected key, with capitals applied
KbKeyChar:
    ld a, [sRow]
    ld b, a
    add a, a
    add a, a
    add a, b
    add a, a                ; 10 * row
    ld b, a
    ld a, [sCol]
    add a, b
    ld e, a
    ld d, 0
    ld hl, KbRows
    add hl, de
    ld b, [hl]
    ld a, [sShift]
    or a
    ld a, b
    ret z
ToUpper:                    ; A: a-z -> A-Z
    cp 'a'
    ret c
    cp 'z' + 1
    ret nc
    sub 32
    ret

; KbInsert: A = character; ignored if the text is full or the vocabulary lacks it
KbInsert:
    ld e, a
    cp 128
    ret nc
    cp ' '                  ; no control characters (a newline would split pieces differently)
    ret c
    ld a, [sLen]
    cp CUSTOM_MAX
    ret nc
    ld a, BANK_STR
    ld [rROMB0], a
    ld h, HIGH(CharTok)
    ld l, e
    ld a, [hl]
    or a
    ret z
    ld a, [sLen]
    ld l, a
    ld h, HIGH(sText)
    ld [hl], e
    inc a
    ld [sLen], a
    push de
    call KbDrawText
    pop de
    ld a, [wCurRow]         ; wrapped past the last row of the field: take it back
    cp KB_TXT + KB_TXTROWS
    jr c, .fits
    ld hl, sLen
    dec [hl]
    jp KbDrawText
.fits:
    ld a, [sShift]          ; capitals last for one letter
    or a
    ret z
    ld a, e
    call IsLetter
    ret nc
    xor a
    ld [sShift], a
    jp KbDrawKeys

KbDelete:
    ld a, [sLen]
    or a
    ret z
    dec a
    ld [sLen], a
    call KbDrawText
    ld a, [sLen]            ; back to an empty line: capitals on again
    or a
    ret nz
    ld a, [sShift]
    or a
    ret nz
KbToggleShift:
    ld a, [sShift]
    xor 1
    ld [sShift], a
    ; fall through
KbDrawKeys:
    ld hl, KbRows
    ld b, KB_TOP
.row:
    ld c, 1
.key:
    ld a, [hl+]
    push hl
    push bc
    ld d, a
    ld a, [sShift]
    or a
    ld a, d
    call nz, ToUpper
    call DrawChar
    pop bc
    pop hl
    inc c
    inc c
    ld a, c
    cp 21
    jr nz, .key
    inc b
    ld a, b
    cp KB_TOP + KB_ROWS
    jr nz, .row
    ret

; KbDrawText: the typed text, word wrapped by the story screen's own text
; engine (so it looks the way the story will print it), then the cursor
KbDrawText:
    ld b, KB_TXT
.clr:
    push bc
    call ClearRow
    pop bc
    inc b
    ld a, b
    cp KB_TXT + KB_TXTROWS + 1      ; also the spare row an overflow may touch
    jr nz, .clr
    call TextInit
    ld a, KB_TXT
    ld [wCurRow], a
    ld a, [sLen]
    or a
    jp z, ShowCursor
    ld c, a
    ld hl, sText
.l:
    ld a, [hl+]
    push hl
    push bc
    call PutChar
    pop bc
    pop hl
    dec c
    jr nz, .l
    jp ShowCursor

; KbMark: A = 1 to highlight the selected key (palette 1), 0 to clear it
KbMark:
    ld [sAttr], a
    ld a, [sRow]
    cp KB_ROWS
    jr z, .spec
    add a, KB_TOP
    ld b, a
    ld a, [sCol]
    add a, a
    ld c, a
    ld d, 3
    jr .go
.spec:
    call KbSpecialIdx
    ld e, a
    ld d, 0
    ld hl, SpecCol
    add hl, de
    ld c, [hl]
    ld hl, SpecW
    add hl, de
    ld d, [hl]
    ld b, KB_SPEC
.go:
    call MapAddr
    ld a, 1
    ldh [rVBK], a
.l:
    VRAM_WAIT
    ld a, [sAttr]
    ld [hl+], a
    dec d
    jr nz, .l
    xor a
    ldh [rVBK], a
    ret

KbSpecialIdx:               ; A = special key under sCol: 0 SHIFT, 1 SPACE, 2 DEL, 3 GO
    ld a, [sCol]
    ld e, a
    ld d, 0
    ld hl, GridToSpec
    add hl, de
    ld a, [hl]
    ret

; KbTrim: drop leading and trailing spaces
KbTrim:
    ld a, [sLen]
    or a
    ret z
    dec a
    ld l, a
    ld h, HIGH(sText)
    ld a, [hl]
    cp ' '
    jr nz, .lead
    ld a, l
    ld [sLen], a
    jr KbTrim
.lead:
    ld hl, sText
    ld b, 0
.c:
    ld a, [hl+]
    cp ' '
    jr nz, .move
    inc b
    jr .c
.move:
    ld a, b
    or a
    ret z
    ld a, [sLen]
    sub b
    ld [sLen], a
    ld c, a
    ld h, HIGH(sText)
    ld l, b
    ld de, sText
.m:
    ld a, [hl+]
    ld [de], a
    inc de
    dec c
    jr nz, .m
    ret

; KbSave: store [0][len][text][n][ids] as the custom prompt record in WRAM bank 2
KbSave:
    ld hl, sRec
    xor a
    ld [hl+], a
    ld a, [sLen]
    ld [hl+], a
    or a
    jr z, .notext
    ld c, a
    ld de, sText
.t:
    ld a, [de]
    inc de
    ld [hl+], a
    dec c
    jr nz, .t
.notext:
    ld a, [sNIds]
    ld [hl+], a
    or a
    jr z, .copy
    add a, a
    ld c, a
    ld de, sIds
.i:
    ld a, [de]
    inc de
    ld [hl+], a
    dec c
    jr nz, .i
.copy:
    ld b, l                 ; record size: sRec is page aligned
    ld hl, sRec
    ld de, wCustRec
    jp CopyB2

; KbLoad: sText/sLen from the saved record
KbLoad:
    ld hl, wCustRec
    ld de, sRec
    ld b, CUSTOM_MAX + 2
    call CopyB2
    ld a, [sRec + 1]
    cp CUSTOM_MAX + 1
    jr c, .ok
    xor a
.ok:
    ld [sLen], a
    or a
    ret z
    ld c, a
    ld hl, sRec + 2
    ld de, sText
.l:
    ld a, [hl+]
    ld [de], a
    inc de
    dec c
    jr nz, .l
    ret

; CopyB2: copy B bytes (1-255) from HL to DE with WRAM bank 2 at $D000.
; No calls inside: the stack lives at $DFxx in bank 1.
CopyB2:
    ld a, 2
    ldh [rWBK], a
.l:
    ld a, [hl+]
    ld [de], a
    inc de
    dec b
    jr nz, .l
    ld a, 1
    ldh [rWBK], a
    ret

; =============================================================================
;  Tokenizer: sText[0..sLen) -> sIds[0..sNIds), the same ids as BPE.encode().
;  Pieces follow bpe.py's PAT: 's 't 're 've 'm 'll 'd | ?letters | ?digit |
;  ?punctuation run | spaces. Each piece then merges its lowest-rank pair first.
; =============================================================================
Tokenize:
    ld a, BANK_STR
    ld [rROMB0], a
    xor a
    ld [sNIds], a
    ld [sPos], a
.piece:
    ld a, [sPos]
    ld b, a
    ld a, [sLen]
    cp b
    ret z
    ld a, b
    ld [sStart], a
    call CharAt
    cp 39                   ; apostrophe
    jr nz, .general
    inc b                   ; contractions
    call CharAt
    ld c, a
    inc b
    call CharAt
    ld d, a
    ld a, c
    cp 's'
    jr z, .two
    cp 't'
    jr z, .two
    cp 'm'
    jr z, .two
    cp 'd'
    jr z, .two
    ld e, 'e'
    cp 'r'
    jr z, .three
    cp 'v'
    jr z, .three
    ld e, 'l'
    cp 'l'
    jr nz, .general
.three:
    ld a, d
    cp e
    jr nz, .general
    ld a, [sStart]
    add a, 3
    jr .emit
.two:
    ld a, [sStart]
    add a, 2
    jr .emit
.general:
    ld a, [sStart]
    ld b, a
    call CharAt
    cp ' '
    jr nz, .cls
    inc b                   ; a space joins the piece that follows it
    call CharAt
    or a
    jr z, .spaces
    cp ' '
    jr z, .spaces
.cls:
    call CharAt
    call IsLetter
    jr c, .letters
    call IsDigit
    jr c, .digit
.punct:
    inc b
    call CharAt
    call IsPunct
    jr c, .punct
    ld a, b
    jr .emit
.letters:
    inc b
    call CharAt
    call IsLetter
    jr c, .letters
    ld a, b
    jr .emit
.digit:
    inc b
    ld a, b
    jr .emit
.spaces:
    ld a, [sStart]
    ld b, a
.sp:
    inc b
    call CharAt
    cp ' '
    jr z, .sp
    ld a, b
.emit:
    ld [sEnd], a
    call EncodePiece
    ld a, [sEnd]
    ld [sPos], a
    jp .piece

; CharAt: A = sText[B], or 0 past the end (keeps BC, DE)
CharAt:
    ld hl, sLen
    ld a, b
    cp [hl]
    jr nc, .z
    ld h, HIGH(sText)
    ld l, b
    ld a, [hl]
    ret
.z:
    xor a
    ret

IsLetter:                   ; carry if A is A-Z or a-z (keeps A)
    cp 'A'
    jr c, .no
    cp 'Z' + 1
    ret c
    cp 'a'
    jr c, .no
    cp 'z' + 1
    ret
.no:
    and a
    ret

IsDigit:                    ; carry if A is 0-9 (keeps A)
    cp '0'
    jr c, .no
    cp '9' + 1
    ret
.no:
    and a
    ret

IsPunct:                    ; carry if A is neither 0, space, letter nor digit
    or a
    ret z
    cp ' '
    jr z, .no
    call IsLetter
    jr c, .no
    call IsDigit
    jr c, .no
    scf
    ret
.no:
    and a
    ret

; EncodePiece: BPE-encode sText[sStart..sEnd) and append the ids to sIds
EncodePiece:
    ld a, [sStart]
    ld b, a
    ld a, [sEnd]
    sub b
    ld [sNSym], a
    ld c, a
    ld de, sSym
.init:
    ld h, HIGH(sText)
    ld l, b
    ld a, [hl]
    ld h, HIGH(CharTok)
    ld l, a
    ld a, [hl]
    ld [de], a
    inc e
    xor a
    ld [de], a
    inc e
    inc b
    dec c
    jr nz, .init
.merge:
    ld a, [sNSym]
    cp 2
    jr c, .emit
    ld a, $FF
    ld [sBest], a
    ld [sBest + 1], a
    ld [sBestI], a
    xor a
    ld [sI], a
.scan:
    ld a, [sI]
    add a, a
    ld l, a
    ld h, HIGH(sSym)
    ld c, [hl]
    inc l
    ld b, [hl]
    inc l
    ld e, [hl]
    inc l
    ld d, [hl]
    call MergeLookup        ; BC = merged id, or $FFFF
    ld a, [sBest + 1]
    cp b
    jr c, .next
    jr nz, .take
    ld a, [sBest]
    cp c
    jr c, .next
    jr z, .next
.take:
    ld a, c
    ld [sBest], a
    ld a, b
    ld [sBest + 1], a
    ld a, [sI]
    ld [sBestI], a
.next:
    ld a, [sI]
    inc a
    ld [sI], a
    ld b, a
    ld a, [sNSym]
    dec a
    cp b
    jr nz, .scan
    ld a, [sBestI]
    cp $FF
    jr z, .emit
    add a, a                ; sSym[best] = merged id, then drop sSym[best + 1]
    ld l, a
    ld h, HIGH(sSym)
    ld a, [sBest]
    ld [hl+], a
    ld a, [sBest + 1]
    ld [hl+], a
    ld d, h
    ld e, l
    inc e
    inc e
    ld a, [sBestI]
    ld b, a
    ld a, [sNSym]
    sub b
    sub 2
    add a, a
    jr z, .shrunk
    ld b, a
.mv:
    ld a, [de]
    ld [hl+], a
    inc e
    dec b
    jr nz, .mv
.shrunk:
    ld hl, sNSym
    dec [hl]
    jp .merge
.emit:
    ld a, [sNSym]
    or a
    ret z
    ld c, a
    ld a, [sNIds]
    ld b, a
    add a, c
    ld [sNIds], a
    ld a, b
    add a, a
    ld e, a
    ld d, HIGH(sIds)
    ld hl, sSym
.ap:
    ld a, [hl+]
    ld [de], a
    inc e
    ld a, [hl+]
    ld [de], a
    inc e
    dec c
    jr nz, .ap
    ret

; MergeLookup: BC = left id, DE = right id -> BC = merged id, or $FFFF if no merge
MergeLookup:
    ld h, b
    ld l, c
    add hl, hl
    ld a, l
    add a, LOW(MergeIdx)
    ld l, a
    ld a, h
    adc a, HIGH(MergeIdx)
    ld h, a
    ld a, [hl+]
    ld h, [hl]
    ld l, a
    or h
    jr z, .none
.l:
    ld a, [hl+]
    ld c, a
    ld a, [hl+]
    cp $FF
    jr z, .none
    cp d
    jr nz, .skip
    ld a, c
    cp e
    jr nz, .skip
    ld a, [hl+]
    ld c, a
    ld b, [hl]
    ret
.skip:
    inc hl
    inc hl
    jr .l
.none:
    ld bc, $FFFF
    ret

KbRows:
    db "abcdefghij"
    db "klmnopqrst"
    db "uvwxyz,.!?"
    db "1234567890"
    db "'", 34, "-:;()&/+"
GridToSpec:     db 0, 0, 0, 1, 1, 1, 2, 2, 3, 3
SpecStart:      db 0, 3, 6, 8
SpecCol:        db 0, 6, 12, 16
SpecW:          db 7, 7, 5, 4
StrKbTitle:     db "Your opening line:", 0
StrKbSpecial:   db " SHIFT SPACE DEL GO", 0
StrKbHint:      db "SELECT: capitals", 0
StrKbStatus:    db "A:key B:del START:go", 0
StrCustomLbl:   db "(type your own)", 0
