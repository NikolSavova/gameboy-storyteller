; =============================================================================
;  Story screen: feed the prompt through the model, then sample token by token
; =============================================================================
Story:
    ld a, 1
    ld [wPhase], a
    ldh a, [hRandL]
    ld [wSeed], a
    ldh a, [hRandH]
    ld [wSeed + 1], a
    xor a
    ld [wTokCount], a
    ld [wTokCount + 1], a
    xor a
    ld [wJoyLatch], a
    call ScreenClear
    call TextInit
    call DrawStoryStatus
    ; locate prompt record: [len, label][len, text][n, ids...]
    ld a, [wPromptSel]
    call PromptAddr
    ld a, [hl+]
    ld e, a
    ld d, 0
    add hl, de              ; skip label
    push hl
    call PrintLStr          ; print prompt text
    pop hl
    ld a, [hl+]
    ld e, a
    ld d, 0
    add hl, de              ; skip text
    ld a, [hl+]             ; number of prompt tokens
    ld [wPromptLeft], a
    ld a, l
    ld [wPromptPtr], a
    ld a, h
    ld [wPromptPtr + 1], a
    call ShowCursor
    ; story start: state = 0, feed <eos>
    call ModelReset
    xor a
    ldh [hTokL], a
    ldh [hTokH], a
    ld a, [wPromptLeft]
    or a
    ld a, 1
    jr z, .eoshead
    xor a
.eoshead:
    call ModelStep
.prompt:
    ld a, [wPromptLeft]
    or a
    jr z, .gen
    dec a
    ld [wPromptLeft], a
    ld hl, wPromptPtr
    ld a, [hl+]
    ld h, [hl]
    ld l, a
    ld a, [hl+]
    ldh [hTokL], a
    ld a, [hl+]
    ldh [hTokH], a
    ld a, l
    ld [wPromptPtr], a
    ld a, h
    ld [wPromptPtr + 1], a
    ld a, [wPromptLeft]
    or a
    ld a, 1
    jr z, .lasthead
    xor a
.lasthead:
    call ModelStep
    jr .prompt

.gen:
    call Sample
    ld hl, wTokCount
    inc [hl]
    jr nz, .nc
    inc hl
    inc [hl]
.nc:
    ldh a, [hTokL]
    ld b, a
    ldh a, [hTokH]
    or b
    jr z, .theend
    call HideCursor
    call Blip
    call PrintToken
    call ShowCursor
    call PollJoy
    ld a, [wJoyLatch]
    ld b, a
    xor a
    ld [wJoyLatch], a
    bit B_PAD_B, b
    jp nz, Menu
    bit B_PAD_SELECT, b
    call nz, ToggleSound
    ld a, [wTokCount + 1]
    cp HIGH(MAX_TOKENS)
    jr c, .more
    ld a, [wTokCount]
    cp LOW(MAX_TOKENS)
    jr nc, .theend
.more:
    ld a, 1
    call ModelStep
    jr .gen

.theend:
    ld a, 2
    ld [wPhase], a
    call HideCursor
    ld a, [wCurCol]
    or a
    call nz, NewLine
    call NewLine
    ld a, [wCurRow]
    ld b, a
    ld c, 4
    ld hl, StrTheEndZ
    call DrawStrZ
    ld hl, StrEndStatus
    call DrawStatus
.wait:
    halt
    nop
    call ReadJoy
    ld a, [wJoyNew]
    bit B_PAD_B, a
    jp nz, Menu
    and PAD_A | PAD_START
    jr z, .wait
    ldh a, [rDIV]
    ld b, a
    ldh a, [hRandL]
    xor b
    ldh [hRandL], a
    ld b, a
    ldh a, [hRandH]
    or b
    jr nz, .ok
    ld a, 1
    ldh [hRandH], a
.ok:
    jp Story

; ---- sound: a short pentatonic blip per token --------------------------------
SoundInit:
    ld a, $80
    ldh [rNR52], a
    ld a, $44
    ldh [rNR50], a
    ld a, $22
    ldh [rNR51], a
    ld a, 1
    ld [wSound], a
    ret

ToggleSound:
    ld a, [wSound]
    xor 1
    ld [wSound], a
DrawStoryStatus:
    ld hl, StrStorySndOn
    ld a, [wSound]
    or a
    jr nz, .on
    ld hl, StrStorySndOff
.on:
    jp DrawStatus

Blip:
    ld a, [wSound]
    or a
    ret z
    ldh a, [hTokL]
    and 7
    add a, a
    ld e, a
    ld d, 0
    ld hl, BlipFreqs
    add hl, de
    ld a, $80
    ldh [rNR21], a
    ld a, $41
    ldh [rNR22], a
    ld a, [hl+]
    ldh [rNR23], a
    ld a, [hl]
    or $80
    ldh [rNR24], a
    ret

BlipFreqs:      ; C5 D5 E5 G5 A5 C6 D6 E6
    dw 1798, 1825, 1849, 1881, 1899, 1923, 1936, 1949

; PollJoy: latch newly pressed buttons (called between matmul jobs)
PollJoy:
    call ReadJoy
    ld a, [wJoyNew]
    ld b, a
    ld a, [wJoyLatch]
    or b
    ld [wJoyLatch], a
    ret

StrTheEndZ:     db "~ The End ~", 0
StrStorySndOn:  db " B:menu  SEL:sound"
                db 0
StrStorySndOff: db " B:menu  SEL:quiet", 0
