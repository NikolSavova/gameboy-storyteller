# Storyteller: a language model in a Game Boy Color cartridge

`storyteller.gbc` is a 1 MB Game Boy Color ROM. It contains a small recurrent language model trained on TinyStories, and it writes children's stories on the console's own 8-bit CPU. It runs on a Game Boy Color or a ModRetro Chromatic from any MBC5 flash cartridge.

- **Model:** single-layer GRU, hidden size 256, 512-token BPE vocabulary. The 327,680 matrix weights are ternary (-1, 0, +1). Per-token gate embeddings and a bigram score table are stored in ROM as int8 lookup tables.
- **Quality:** 2.01 nats per token (about 1.05 bits per character) on the TinyStories validation split, after about 330M training tokens. Each test sequence starts on a story boundary from a blank state, the way the ROM runs. Stories are grammatical most of the time, but plots wander and names change mid-story.
- **Speed:** about 2.4 tokens per second (25 frames per token), roughly 6 to 7 characters per second, in CGB double-speed mode.
- **Exactness:** the SM83 program computes the same integers as `src/gbref.py`, bit for bit. Whole stories were compared token by token in PyBoy and in `web/gbc.js`.

## Playing it

1. Copy `storyteller.gbc` to a flash cart: EverDrive GB X5/X7, ModRetro's Codex Cartridge (untested), or any reflashable MBC5 cart with at least 1 MB, written with a programmer such as a GBxCart RW.
2. On the menu, the d-pad picks an opening line and the temperature, and A starts a story. The last entry, "(type your own)", lets you write the opening line yourself.
3. While a story is running, B goes back to the menu and SELECT turns the typing blips on or off. When a story ends, A writes another one from the same opening.

Chromatic owners report the EverDrive GB X7 working. The EZ-Flash Junior reportedly has trouble with Color ROMs over 128 KB on the Chromatic.

Example, written by the integer model at temperature 0.7 with no opening line given (the first such sample from `src/samples.py`, not hand-picked):

> Once upon a time, there was a little boy named Tim. Tim had a big box and he wanted to play. He would play with his ball and have fun. One day, he found a big ball in the big bottle. Spot liked to play with his friends and the race. One day, it was a little fish. They played with the ball all day long. Tim and his friends were surprised.
>
> Then, something unexpected happened. The mole was stirrong! Tom and Sue became the best of friends. They played every day together and had lots of fun.

## Typing your own opening

Pick "(type your own)" on the menu and an on-screen keyboard appears. The d-pad moves between keys and A types the one that is highlighted. B deletes, SELECT (or the SHIFT key) makes the next letter a capital, and START (or the GO key) begins the story. Capitals start out on for the first letter. An opening can be up to 60 characters long. Press B on an empty line to go back to the menu. The Game Boy keeps your line, so you can come back to it, change it, or press A at the end of a story for another one from the same opening.

![The menu, the keyboard screen, and a story from a typed opening](release/v2/typed_opening.png)

The keys are the letters, the digits and `, . ! ? ' " - : ; ( ) & / +`. In the web demo you can type on your computer's keyboard instead, or paste, and use the model's other characters too (`# $ * [ _` and the backtick). Characters the model never saw in training (`% < = > @ \ ] ^ { | } ~`) are skipped.

The Game Boy tokenizes your text itself, with the same rules as `src/bpe.py`. It first cuts the text into pieces: contractions such as 's and 'll, a word with the space before it, a single digit, a run of punctuation, or a run of spaces. Then it merges pairs of symbols inside each piece, lowest merge rank first, using a 3 KB merge table in ROM. `src/kb_test.py` types 1,000 openings into the ROM in PyBoy, random strings and pieces of real stories, and checks every token against `bpe.py`.

## How it fits

| Part | ROM |
|---|---|
| Gate embeddings: 512 tokens x (r, z, n) x 256, int8 | 512 KB |
| Bigram logit table: 512 x 512, int8 | 256 KB |
| Ternary weight streams: 1280 rows x 64 bytes | 80 KB |
| Code, font, token strings, merge table, math tables | 32 KB |
| Free | 144 KB |

Per token, the CPU runs one GRU step plus the output layer:

1. **Quantize the state.** `h` is kept as int16 (scale 2^14). Its int6 version (-31..31) feeds the matrices.
2. **Matrix products without multiplies.** For each group of 4 inputs, all 81 ternary sums are written into a table: 64 tables, 3 per 256-byte page. Each weight row is a stream of 64 bytes, one per group, and each byte indexes the precomputed sum. The kernel reads the stream with `pop de` and does one 8-bit add with carry per 4 weights, about 2 machine cycles per weight. It processes 1280 rows per token: r, z and U_n h (768 rows), plus 512 output logits.
3. **Gates.** The sigmoid and tanh lookups take `clamp((acc >> k) + emb[token])` as their index. The products r*u and z*(h-n) use quarter-square tables.
4. **Sampling.** Logits plus `bias + (bigram[token] << k)` give a max, an exponential-table weight per token at the chosen temperature, and a 16-bit xorshift draw.

## Poster

[`poster/storyteller_poster.pdf`](poster/storyteller_poster.pdf) is a one-page poster on how this was made: the model's architecture, training, the multiply-free matrix maths, what the CPU does for each token, and where everything sits in ROM and RAM.

[![The poster: architecture, training, optimization, the CPU and memory](poster/preview.png)](poster/storyteller_poster.pdf)

## Files

```
src/
  textnorm.py   ASCII normalisation of TinyStories
  bpe.py        small BPE tokenizer (GPT-2 style pre-tokenisation)
  prep_data.py  trains the 512-token BPE and encodes the dataset
  prep_more.py  encodes the stories after the first million (v2 training data)
  model.py      JAX GRU whose forward pass simulates the integer pipeline (QAT)
  train.py      truncated-BPTT training on CPU
  export.py     float params -> exact integer model (intmodel.npz)
  gbref.py      bit-exact NumPy reference of the Game Boy inference + sampler
  gen_rom.py    writes ROM data: weight streams, LUTs, embeddings, strings
  font.py       8x8 font
  emu_test.py   PyBoy test: runs the ROM, compares tokens with gbref
  kb_test.py    PyBoy test: types openings, compares the ROM's tokens with bpe.py
  samples.py    prints sample stories from an integer model
  record_gif.py records the demo GIF from the ROM in PyBoy
gb/
  main.asm      init, menu, text engine (word wrap, scrolling), status bar
  story.asm     story loop, sound blips
  keyboard.asm  on-screen keyboard and the BPE tokenizer for typed openings
  nn.asm        matmul kernel, table build, GRU update, sampler, RNG
  data.asm      ROM layout
  build.sh      builds build/storyteller.gbc from an intmodel.npz
web/
  gbc.js        small Game Boy Color emulator (enough for this ROM)
  index.html    browser demo page
  test_node.js  headless check of gbc.js against the reference
runs/           training logs and weights for both runs (params.pkl, intmodel.npz)
release.sh      export, build, emulator and tokenizer checks, samples and GIF in one go
release/v1/     the first ROM, kept for comparison
release/v2/     the current ROM with its samples and emulator screenshots
poster/         one-page PDF poster on how it was made, with a PNG preview
```

## Training

Two runs, both in JAX on the same 4-core CPU:

1. **v1:** 4000 steps of 256 streams x 128 tokens (131M tokens) on the first million stories, from scratch. About 70 minutes. It scores 2.05 on the test above.
2. **v2, shipped:** 3000 more steps of 512 x 128 tokens (197M tokens) on stories v1 had not seen, starting from v1's weights. About 90 minutes. It scores 2.01.

At temperature 0.7, v2 wrote longer stories than real ones: a median of over 300 tokens against 254, and about one story in ten ran into the ROM's 700-token cap. Its end-of-story probability is fine when it reads real text, so the drift comes from sampling. Adding 1.0 nat to the end-of-story logit (`EOS_BIAS=1.0` below) brings the median back to about 250 tokens, and about 95% of stories end on their own, at a cost of 0.0005 nats per token on the test.

One quirk: started from a blank state in the middle of a story, the model sometimes gets stuck predicting `[` or `#` for hundreds of tokens. From a story boundary, which is how the ROM always starts, this did not happen once in about 1,500 generated stories. It made the older mid-story validation test noisy, which is why the numbers above use story starts.

## Rebuilding

You need Python 3 with NumPy, JAX, optax and PyBoy, RGBDS to assemble the ROM (it was built with a development snapshot, commit 6dce9f0), and Node.js for `web/test_node.js`. Training also needs the TinyStories text, which is not in this repository: download `TinyStoriesV2-GPT4-train.txt` and `TinyStoriesV2-GPT4-valid.txt` from the `roneneldan/TinyStories` dataset on Hugging Face and save them as `data/train.txt` and `data/valid.txt`.

```bash
cd gb && ./build.sh ../runs/d256_q2/intmodel.npz
```

```bash
cd src && python3 emu_test.py ../runs/d256_q2/intmodel.npz 200
```

```bash
cd src && python3 kb_test.py 1000
```

The whole pipeline, from trained weights to a checked ROM with samples and a GIF:

```bash
EOS_BIAS=1.0 ./release.sh runs/d256_q2 release/v2
```

Training from scratch, from `src/` after running `prep_data.py` and `prep_more.py`:

```bash
python3 train.py --d 256 --B 256 --T 128 --steps 4000 --quant 1 --bigram 1 --out ../runs/d256_q
```

```bash
python3 train.py --d 256 --B 512 --T 128 --steps 3000 --lr 1.5e-3 --warmup 150 --quant 1 --bigram 1 --init ../runs/d256_q/params.pkl --train_file ../data/train512b.u16 --out ../runs/d256_q2
```
