// Headless test: run the ROM in gbc.js, start a story, record sampled tokens.
const fs = require('fs');
const GBC = require('./gbc.js');
const rom = new Uint8Array(fs.readFileSync(process.argv[2]));
const sym = {};
for (const line of fs.readFileSync(process.argv[3], 'utf8').split('\n')) {
  const m = line.match(/^([0-9a-f]+):([0-9a-f]+) (\S+)/i);
  if (m) sym[m[3]] = parseInt(m[2], 16);
}
const nTok = parseInt(process.argv[4] || '30');
const promptSel = parseInt(process.argv[5] || '0');
const gb = new GBC(rom);
const t0 = Date.now();
for (let i = 0; i < 120; i++) gb.runFrame();
for (let k = 0; k < promptSel; k++) {
  gb.buttons = 0x80; for (let i = 0; i < 3; i++) gb.runFrame();
  gb.buttons = 0; for (let i = 0; i < 3; i++) gb.runFrame();
}
gb.buttons = 0x01; for (let i = 0; i < 3; i++) gb.runFrame();
gb.buttons = 0;
const custom = process.argv[6];   // optional: type this opening on the keyboard screen
if (custom !== undefined) {
  let f = 0;
  while (gb.read(sym.hOskOn) !== 1 && f++ < 600) gb.runFrame();
  for (const ch of custom + '\r') {
    while (gb.read(sym.hInj) !== 0) gb.runFrame();
    gb.write(sym.hInj, ch.charCodeAt(0)); gb.runFrame();
  }
  while (gb.read(sym.wPhase) !== 1 && f++ < 2400) gb.runFrame();
  gb.runFrame();
}
const rd = (a) => gb.read(a);
const seed = rd(sym.wSeed) | (rd(sym.wSeed + 1) << 8);
const toks = [], frames = [];
let last = 0, f = 0;
while (toks.length < nTok && f < 60 * 60 * 20) {
  gb.runFrame(); f++;
  const cnt = rd(sym.wTokCount) | (rd(sym.wTokCount + 1) << 8);
  if (cnt !== last) {
    last = cnt;
    toks.push(rd(sym.hTokL) | (rd(sym.hTokH) << 8));
    frames.push(f);
    if (toks[toks.length - 1] === 0) break;
  }
}
// save a screenshot as raw RGBA for inspection
fs.writeFileSync(require('path').join(require('os').tmpdir(), 'storyteller_frame.rgba'), Buffer.from(gb.frame.buffer));
console.log(JSON.stringify({ seed, toks, frames, speed: gb.doubleSpeed, ms: Date.now() - t0 }));
