; =============================================================================
;  STORYTELLER - a ternary-weight GRU language model running on a Game Boy Color
; =============================================================================
INCLUDE "hardware.inc"
INCLUDE "build/model.inc"

; ---- WRAM layout (WRAM bank 1 always mapped at $D000) ----------------------
DEF TBASE   EQU $C0     ; 22 pages $C000-$D5FF: lookup tables for the matmul
DEF EMBR    EQU $C0     ; token embedding copy (only during the gate update)
DEF EMBZ    EQU $C1
DEF EMBN    EQU $C2
DEF OUTP    EQU $D6     ; matmul outputs: lo/hi page pairs $D6..$DB
DEF H16L    EQU $DC     ; GRU state h (int16), lo bytes
DEF H16H    EQU $DD     ;                      hi bytes
DEF HQP     EQU $DE     ; int6 quantized state

DEF TEXT_ROWS   EQU 17  ; text rows above the status bar
DEF LINE_W      EQU 20
DEF MAX_TOKENS  EQU 700
DEF CUSTOM_MAX  EQU 60   ; characters in a typed opening
DEF TILE_CURSOR EQU 95
DEF KINIT       EQU (-128 * 64) & $FFFF   ; removes the +128 bias of 64 table entries


SECTION "WRAM0 tables", WRAM0[$C000]
wTables0:: ds $1000

SECTION "WRAMX work", WRAMX[$D000], BANK[1]
wTables1:: ds $600
wOut::     ds $600
wH16L::    ds 256
wH16H::    ds 256
wHQ::      ds 256

; the typed opening, as a prompt record [0][len][text][n][ids], read through PRead
SECTION "Custom prompt", WRAMX[$D000], BANK[2]
wCustRec::    ds 3 + 3 * CUSTOM_MAX

SECTION "WRAMX vars", WRAMX[$DF00], BANK[1]
wSavedSP::    ds 2
wLine::       ds LINE_W
wMoveBuf::    ds LINE_W
wCurRow::     ds 1
wCurCol::     ds 1
wTopRow::     ds 1
wWordStart::  ds 1
wCursorOn::   ds 1
wTokCount::   ds 2      ; generated tokens in this story (read by the test harness)
wPromptSel::  ds 1
wTempSel::    ds 1
wJoyPrev::    ds 1
wJoyNew::     ds 1
wDoHead::     ds 1
wPromptLeft:: ds 1
wPromptPtr::  ds 2
wFrame::      ds 1
wSeed::       ds 2      ; RNG seed of the current story (for verification)
wPhase::      ds 1      ; 0 menu, 1 thinking, 2 story ended
wSound::      ds 1
wJoyLatch::   ds 1
wPromptBank:: ds 1      ; WRAM bank of the current prompt record (2 = typed opening)

; fixed addresses, so the web page can type into the keyboard screen
SECTION "Mailbox", HRAM[$FFFC]
hInj::   ds 1           ; character to insert, 8 = delete, 13 = done, 0 = nothing
hOskOn:: ds 1           ; 1 while the keyboard screen is shown

SECTION "HRAM vars", HRAM
hOutPage:: ds 1
hSrc::     ds 1
hGrp::     ds 1
hR::       ds 1
hZ::       ds 1
hN16L::    ds 1
hN16H::    ds 1
hDL::      ds 1
hDH::      ds 1
hT1::      ds 1
hTokL::    ds 1
hTokH::    ds 1
hRandL::   ds 1
hRandH::   ds 1
hMaxL::    ds 1
hMaxH::    ds 1     ; stored biased (xor $80) for unsigned compare
hSumL::    ds 1
hSumH::    ds 1
hTgtL::    ds 1
hTgtH::    ds 1
hExpPage:: ds 1
hCnt::     ds 1
hTmp::     ds 4

; =============================================================================
;  Macros
; =============================================================================
MACRO VRAM_WAIT
.vw\@:
    ldh a, [rSTAT]
    and STAT_BUSY
    jr nz, .vw\@
ENDM

MACRO SRA16_BC      ; arithmetic BC >>= \1
    REPT \1
        sra b
        rr c
    ENDR
ENDM

MACRO SRL16_BC      ; logical BC >>= \1
    REPT \1
        srl b
        rr c
    ENDR
ENDM

MACRO ADD_SEXT_BC   ; BC += sign_extend(A); clobbers A, D
    ld d, a
    rla
    sbc a, a
    add a, b
    ld b, a
    ld a, d
    add a, c
    ld c, a
    jr nc, .nc\@
    inc b
.nc\@:
ENDM

MACRO CLAMP8_BC     ; A = clamp(BC, -128, 127)
    ld a, c
    rla
    ld a, b
    adc a, 0
    jr nz, .sat\@
    ld a, c
    jr .done\@
.sat\@:
    bit 7, b
    ld a, $7F
    jr z, .done\@
    ld a, $80
.done\@:
ENDM

MACRO MUL8          ; DE = B * C (unsigned, quarter squares); clobbers A, H, L
    ld a, b
    add a, c
    ld l, a
    ld a, HIGH(QSTab)
    adc a, 0
    ld h, a
    ld e, [hl]
    inc h
    inc h
    ld d, [hl]
    ld a, b
    sub c
    jr nc, .pos\@
    cpl
    inc a
.pos\@:
    ld l, a
    ld h, HIGH(QSTab)
    ld a, e
    sub [hl]
    ld e, a
    inc h
    inc h
    ld a, d
    sbc a, [hl]
    ld d, a
ENDM

; =============================================================================
;  Vectors and header
; =============================================================================
SECTION "VBlank vector", ROM0[$40]
    push af
    ld a, [wFrame]
    inc a
    ld [wFrame], a
    pop af
    reti

SECTION "Header", ROM0[$100]
    nop
    jp Start
    ds $150 - @, 0

; =============================================================================
;  Init
; =============================================================================
SECTION "Start", ROM0
Start:
    di
    ld sp, $E000
    ld a, 1
    ldh [rWBK], a
    ldh a, [rSPD]
    bit 7, a
    jr nz, .fast
    xor a
    ldh [rIE], a
    ldh [rIF], a
    ld a, SPD_PREPARE
    ldh [rSPD], a
    ld a, JOYP_GET_NONE
    ldh [rJOYP], a
    stop
.fast:
    call LcdOff
    call LoadTiles
    call ClearAllMaps
    call SetPalettes
    xor a
    ldh [rSCY], a
    ldh [rSCX], a
    ld [wFrame], a
    ld [wPromptSel], a
    ld [wJoyPrev], a
    ld [wPhase], a
    ld a, 7
    ldh [rWX], a
    ld a, 136
    ldh [rWY], a
    ld a, LCDC_ON | LCDC_WIN_9C00 | LCDC_WIN_ON | LCDC_BLOCK01 | LCDC_BG_9800 | LCDC_OBJ_OFF | 1
    ldh [rLCDC], a
    ld a, IE_VBLANK
    ldh [rIE], a
    xor a
    ldh [rIF], a
    ei
    ld a, $E1
    ldh [hRandL], a
    ld a, $AC
    ldh [hRandH], a
    ld a, DEFAULT_TEMP
    ld [wTempSel], a
    xor a
    ldh [hInj], a
    ldh [hOskOn], a
    ld a, 2                 ; empty typed opening
    ldh [rWBK], a
    xor a
    ld [wCustRec], a
    ld [wCustRec + 1], a
    ld [wCustRec + 2], a
    ld a, 1
    ldh [rWBK], a
    call SoundInit
    jp Menu

LcdOff:
    ldh a, [rLCDC]
    bit 7, a
    ret z
.wait:
    ldh a, [rLY]
    cp 144
    jr c, .wait
    xor a
    ldh [rLCDC], a
    ret

LoadTiles:
    ld hl, $8000
    ld de, FontData
    ld bc, 95 * 8
.f:
    ld a, [de]
    inc de
    ld [hl+], a
    ld [hl+], a
    dec bc
    ld a, b
    or c
    jr nz, .f
    ld de, ExtraTiles
    ld b, ExtraTilesEnd - ExtraTiles
.e:
    ld a, [de]
    inc de
    ld [hl+], a
    dec b
    jr nz, .e
    ret

ExtraTiles:
    REPT 7              ; tile 95: cursor block (colour 2)
        db $00, $7C
    ENDR
    db $00, $00
ExtraTilesEnd:

ClearAllMaps:
    ld a, 1
    ldh [rVBK], a
    ld hl, $9800
    ld bc, $400
    xor a
    call MemFill
    ld hl, $9C00
    ld bc, $400
    ld a, 1
    call MemFill
    xor a
    ldh [rVBK], a
    ld hl, $9800
    ld bc, $800
    xor a
    jp MemFill

; MemFill: fill BC bytes at HL with A (clobbers D)
MemFill:
    ld d, a
.l:
    ld a, d
    ld [hl+], a
    dec bc
    ld a, b
    or c
    jr nz, .l
    ret

SetPalettes:
    ld a, BGPI_AUTOINC
    ldh [rBGPI], a
    ld hl, BgPalettes
    ld b, BgPalettesEnd - BgPalettes
.l:
    ld a, [hl+]
    ldh [rBGPD], a
    dec b
    jr nz, .l
    ret

MACRO RGB
    dw (\1) | ((\2) << 5) | ((\3) << 10)
ENDM
BgPalettes:
    RGB 30, 29, 25      ; palette 0: paper
    RGB 22, 20, 17
    RGB 15, 13, 13
    RGB 4, 4, 8         ;            ink
    RGB 5, 5, 9         ; palette 1: status bar background
    RGB 10, 10, 14
    RGB 20, 19, 18
    RGB 30, 29, 25      ;            status bar text
BgPalettesEnd:

; =============================================================================
;  Joypad
; =============================================================================
ReadJoy:
    ld a, JOYP_GET_CTRL_PAD
    ldh [rJOYP], a
    ldh a, [rJOYP]
    ldh a, [rJOYP]
    cpl
    and $0F
    swap a
    ld b, a
    ld a, JOYP_GET_BUTTONS
    ldh [rJOYP], a
    ldh a, [rJOYP]
    ldh a, [rJOYP]
    ldh a, [rJOYP]
    ldh a, [rJOYP]
    cpl
    and $0F
    or b
    ld b, a
    ld a, [wJoyPrev]
    cpl
    and b
    ld [wJoyNew], a
    ld a, b
    ld [wJoyPrev], a
    ld a, JOYP_GET_NONE
    ldh [rJOYP], a
    ret

; =============================================================================
;  Text output
; =============================================================================
; MapAddr: B = row (0-31), C = col -> HL = $9800 + row*32 + col
MapAddr:
    ld a, b
    and 31
    ld l, a
    ld h, 0
    add hl, hl
    add hl, hl
    add hl, hl
    add hl, hl
    add hl, hl
    ld a, l
    add a, c
    ld l, a
    ld a, h
    adc a, $98
    ld h, a
    ret

; DrawChar: A = ASCII, B = row, C = col (preserves B, C, D)
DrawChar:
    sub 32
    ld e, a
    call MapAddr
    VRAM_WAIT
    ld [hl], e
    ret

; DrawStrZ: HL = zero-terminated string, B = row, C = col
DrawStrZ:
    ld a, [hl+]
    or a
    ret z
    push hl
    push bc
    call DrawChar
    pop bc
    pop hl
    inc c
    jr DrawStrZ

; DrawStatus: HL = zero-terminated string (<= 20 chars), drawn on the window row, padded
DrawStatus:
    ld de, $9C00
    ld b, LINE_W
.l:
    ld a, [hl]
    or a
    jr z, .pad
    inc hl
    sub 32
    ld c, a
    VRAM_WAIT
    ld a, c
    ld [de], a
    inc de
    dec b
    jr nz, .l
    ret
.pad:
    VRAM_WAIT
    xor a
    ld [de], a
    inc de
    dec b
    jr nz, .pad
    ret

; ClearRow: B = map row
ClearRow:
    ld c, 0
    call MapAddr
    ld b, LINE_W
.l:
    VRAM_WAIT
    xor a
    ld [hl+], a
    dec b
    jr nz, .l
    ret

ScreenClear:
    xor a
    ldh [rSCY], a
    ld b, 0
.r:
    push bc
    call ClearRow
    pop bc
    inc b
    ld a, b
    cp 32
    jr nz, .r
    ret

TextInit:
    xor a
    ld [wCurRow], a
    ld [wCurCol], a
    ld [wTopRow], a
    ld [wCursorOn], a
    ldh [rSCY], a
    ld a, $FF
    ld [wWordStart], a
ClearLineBuf:
    ld hl, wLine
    ld b, LINE_W
    ld a, ' '
.c:
    ld [hl+], a
    dec b
    jr nz, .c
    ret

NewLine:
    ld a, [wCurRow]
    inc a
    and 31
    ld [wCurRow], a
    xor a
    ld [wCurCol], a
    ld a, $FF
    ld [wWordStart], a
    call ClearLineBuf
    ld a, [wCurRow]
    ld b, a
    call ClearRow
    ld a, [wTopRow]
    ld b, a
    ld a, [wCurRow]
    sub b
    and 31
    cp TEXT_ROWS
    ret c
    ld a, [wTopRow]
    inc a
    and 31
    ld [wTopRow], a
    add a, a
    add a, a
    add a, a
    ldh [rSCY], a
    ret

; StoreChar: A = char, B = row, C = col: draw it and remember it in wLine
StoreChar:
    ld e, a
    ld hl, wLine
    ld a, l
    add a, c
    ld l, a
    jr nc, .nc
    inc h
.nc:
    ld [hl], e
    ld a, e
    jp DrawChar

; PutChar: A = ASCII char; handles newline, spaces and word wrap
PutChar:
    cp 10
    jp z, NewLine
    cp ' '
    jr nz, .notspace
    ld a, $FF
    ld [wWordStart], a
    ld a, [wCurCol]
    or a
    ret z
    cp LINE_W
    jp nc, NewLine
    ld c, a
    ld a, [wCurRow]
    ld b, a
    ld a, ' '
    call StoreChar
    ld hl, wCurCol
    inc [hl]
    ret
.notspace:
    ldh [hTmp], a
    ld a, [wCurCol]
    cp LINE_W
    call nc, WrapWord
    ld a, [wWordStart]
    cp $FF
    jr nz, .inword
    ld a, [wCurCol]
    ld [wWordStart], a
.inword:
    ld a, [wCurCol]
    ld c, a
    ld a, [wCurRow]
    ld b, a
    ldh a, [hTmp]
    call StoreChar
    ld hl, wCurCol
    inc [hl]
    ret

; WrapWord: the line is full and a word continues: move the partial word down
WrapWord:
    ld a, [wWordStart]
    cp $FF
    jp z, NewLine
    or a
    jp z, NewLine
    ld c, a
    ld a, LINE_W
    sub c
    ldh [hCnt], a
    ld hl, wLine
    ld a, l
    add a, c
    ld l, a
    jr nc, .nc
    inc h
.nc:
    ld de, wMoveBuf
    ldh a, [hCnt]
    ld b, a
.cp:
    ld a, [hl+]
    ld [de], a
    inc de
    dec b
    jr nz, .cp
    ld a, [wWordStart]
    ld c, a
.er:
    ld a, [wCurRow]
    ld b, a
    push bc
    ld a, ' '
    call DrawChar
    pop bc
    inc c
    ld a, c
    cp LINE_W
    jr nz, .er
    call NewLine
    ld hl, wMoveBuf
    ldh a, [hCnt]
    ld b, a
    ld c, 0
.pr:
    ld a, [hl+]
    push hl
    push bc
    ld d, a
    ld a, [wCurRow]
    ld b, a
    ld a, d
    call StoreChar
    pop bc
    pop hl
    inc c
    dec b
    jr nz, .pr
    ld a, c
    ld [wCurCol], a
    xor a
    ld [wWordStart], a
    ret

ShowCursor:
    ld a, [wCurCol]
    cp LINE_W
    ret nc
    ld c, a
    ld a, [wCurRow]
    ld b, a
    call MapAddr
    VRAM_WAIT
    ld [hl], TILE_CURSOR
    ld a, 1
    ld [wCursorOn], a
    ret

HideCursor:
    ld a, [wCursorOn]
    or a
    ret z
    xor a
    ld [wCursorOn], a
    ld a, [wCurCol]
    cp LINE_W
    ret nc
    ld c, a
    ld a, [wCurRow]
    ld b, a
    call MapAddr
    VRAM_WAIT
    ld [hl], 0
    ret

; PrintToken: print the string of token hTok
PrintToken:
    ld a, BANK_STR
    ld [rROMB0], a
    ldh a, [hTokL]
    ld l, a
    ldh a, [hTokH]
    ld h, a
    add hl, hl
    ld de, $4000
    add hl, de
    ld a, [hl+]
    ld h, [hl]
    ld l, a
    ld a, [hl+]
    or a
    ret z
    ld b, a
.l:
    ld a, [hl+]
    push hl
    push bc
    call PutChar
    pop bc
    pop hl
    dec b
    jr nz, .l
    ret

; PrintLStr: HL = length-prefixed string in the current prompt record
PrintLStr:
    call PRead
    or a
    ret z
    ld b, a
.l:
    call PRead
    push hl
    push bc
    call PutChar
    pop bc
    pop hl
    dec b
    jr nz, .l
    ret

; =============================================================================
;  Menu
; =============================================================================
Menu:
    xor a
    ld [wPhase], a
    call ScreenClear
    ld hl, StrMenu1
    ld bc, (1 << 8) | 2
    call DrawStrZ
    ld hl, StrMenu2
    ld bc, (3 << 8) | 1
    call DrawStrZ
    ld hl, StrMenu3
    ld bc, (4 << 8) | 1
    call DrawStrZ
    ld hl, StrMenu4
    ld bc, (5 << 8) | 1
    call DrawStrZ
    ld hl, StrMenu5
    ld bc, (7 << 8) | 1
    call DrawStrZ
    ; prompt labels
    ld b, 0
.pl:
    push bc
    ld a, b
    call PromptAddr         ; HL = prompt record (label first)
    pop bc
    push bc
    ld a, b
    add a, 8
    ld b, a
    ld c, 3
    ld a, [hl+]             ; label length
    ld d, a
.plc:
    ld a, [hl+]
    push hl
    push de
    push bc
    call DrawChar
    pop bc
    pop de
    pop hl
    inc c
    dec d
    jr nz, .plc
    pop bc
    inc b
    ld a, b
    cp NUM_PROMPTS
    jr nz, .pl
    ld hl, StrCustomLbl
    ld bc, ((8 + NUM_PROMPTS) << 8) | 3
    call DrawStrZ
    ld hl, StrTempLbl
    ld bc, (16 << 8) | 1
    call DrawStrZ
    ld hl, StrMenuStatus
    call DrawStatus
.redraw:
    call DrawMenuSel
.loop:
    halt
    nop
    ld a, [wFrame]
    ld b, a
    ldh a, [hRandL]
    add a, b
    ldh [hRandL], a
    call ReadJoy
    ld a, [wJoyNew]
    bit B_PAD_UP, a
    jr nz, .up
    bit B_PAD_DOWN, a
    jr nz, .down
    bit B_PAD_LEFT, a
    jr nz, .left
    bit B_PAD_RIGHT, a
    jr nz, .right
    and PAD_A | PAD_START
    jr nz, .go
    jr .loop
.up:
    ld a, [wPromptSel]
    or a
    jr z, .loop
    dec a
    ld [wPromptSel], a
    jr .redraw
.down:
    ld a, [wPromptSel]
    inc a
    cp NUM_PROMPTS + 1
    jr z, .loop
    ld [wPromptSel], a
    jr .redraw
.left:
    ld a, [wTempSel]
    or a
    jr z, .loop
    dec a
    ld [wTempSel], a
    jr .redraw
.right:
    ld a, [wTempSel]
    inc a
    cp NUM_TEMPS
    jr z, .loop
    ld [wTempSel], a
    jr .redraw
.go:
    ld a, [wPromptSel]
    cp NUM_PROMPTS
    jp z, Keyboard
    call SeedRng
    jp Story

SeedRng:
    ldh a, [rDIV]
    ld b, a
    ldh a, [hRandH]
    xor b
    ldh [hRandH], a
    ld b, a
    ldh a, [hRandL]
    or b
    ret nz
    ld a, 1
    ldh [hRandL], a
    ret

; PromptAddr: A = index -> HL = record; sets the record's WRAM bank for PRead
PromptAddr:
    cp NUM_PROMPTS
    jr nz, .rom
    ld a, 2
    ld [wPromptBank], a
    ld hl, wCustRec
    ret
.rom:
    ld e, a
    ld a, 1
    ld [wPromptBank], a
    ld a, e
    add a, a
    ld e, a
    ld d, 0
    ld hl, PromptTable
    add hl, de
    ld a, [hl+]
    ld h, [hl]
    ld l, a
    ret

DrawMenuSel:
    ld b, 0
.l:
    push bc
    ld a, [wPromptSel]
    cp b
    ld a, ' '
    jr nz, .sp
    ld a, '>'
.sp:
    ld c, a
    ld a, b
    add a, 8
    ld b, a
    ld a, c
    ld c, 1
    call DrawChar
    pop bc
    inc b
    ld a, b
    cp NUM_PROMPTS + 1
    jr nz, .l
    ; temperature value: TempNames + 3*sel
    ld a, [wTempSel]
    ld b, a
    add a, a
    add a, b
    ld e, a
    ld d, 0
    ld hl, TempNames
    add hl, de
    ld bc, (16 << 8) | 15
    ld d, 3
.t:
    ld a, [hl+]
    push hl
    push de
    push bc
    call DrawChar
    pop bc
    pop de
    pop hl
    inc c
    dec d
    jr nz, .t
    ret

StrMenu1:      db "* STORYTELLER *", 0
StrMenu2:      db "A tiny language", 0
StrMenu3:      db "model that lives", 0
StrMenu4:      db "in this cartridge.", 0
StrMenu5:      db "Start a story:", 0
StrTempLbl:    db "Temperature: <   >", 0
StrMenuStatus: db " Pad:choose   A:go", 0
StrStory:      db " B:back to menu", 0
StrTheEnd:     db 15, "  ~ The End ~  "
StrEndStatus:  db " A:again  B:menu", 0

; PRead: A = [HL+] from the current prompt record (ROM, or WRAM bank 2); keeps BC, D
PRead:
    ld a, [wPromptBank]
    ldh [rWBK], a
    ld e, [hl]
    inc hl
    ld a, 1
    ldh [rWBK], a
    ld a, e
    ret

INCLUDE "story.asm"
INCLUDE "keyboard.asm"
INCLUDE "nn.asm"
INCLUDE "data.asm"
