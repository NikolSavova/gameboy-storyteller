// Minimal Game Boy Color emulator: SM83 CPU, MBC5, CGB double speed, BG/window
// rendering with CGB palettes, joypad, VBlank interrupt and a pulse channel blip.
// Written for the STORYTELLER ROM; enough of the hardware to run it faithfully.
(function (root) {
  'use strict';

  function GBC(rom, opts) {
    opts = opts || {};
    this.rom = rom;                       // Uint8Array
    this.romBanks = rom.length >> 14;
    this.vram = new Uint8Array(0x4000);   // 2 banks
    this.wram = new Uint8Array(0x8000);   // 8 banks
    this.hram = new Uint8Array(0x80);
    this.oam = new Uint8Array(0xA0);
    this.io = new Uint8Array(0x80);
    this.bgpal = new Uint8Array(64);
    this.obpal = new Uint8Array(64);
    this.frame = new Uint32Array(160 * 144);  // ABGR pixels
    this.onBlip = opts.onBlip || null;
    this.reset();
  }

  GBC.prototype.reset = function () {
    // CGB post-boot register state
    this.a = 0x11; this.f = 0x80; this.b = 0x00; this.c = 0x00;
    this.d = 0xFF; this.e = 0x56; this.h = 0x00; this.l = 0x0D;
    this.sp = 0xFFFE; this.pc = 0x0100;
    this.ime = 0; this.eiDelay = 0; this.halted = 0;
    this.romb = 1; this.vbk = 0; this.svbk = 1;
    this.doubleSpeed = 0; this.key1 = 0;
    this.ie = 0;
    this.lcdc = 0x91; this.stat = 0; this.scy = 0; this.scx = 0; this.ly = 0;
    this.wy = 0; this.wx = 0; this.bgpi = 0; this.obpi = 0;
    this.dot = 0;             // dot within the current line
    this.divCounter = 0; this.div = 0;
    this.joySel = 0x30; this.buttons = 0;   // bits: 7 down 6 up 5 left 4 right 3 start 2 select 1 b 0 a
    this.frameDone = false;
    this.frames = 0;
    this.winLine = 0;
    this.nr21 = 0; this.nr22 = 0; this.nr23 = 0; this.nr24 = 0;
  };

  // ------------------------------------------------------------------ memory
  GBC.prototype.read = function (addr) {
    if (addr < 0x4000) return this.rom[addr];
    if (addr < 0x8000) return this.rom[((this.romb % this.romBanks) << 14) | (addr & 0x3FFF)];
    if (addr < 0xA000) return this.vram[(this.vbk << 13) | (addr & 0x1FFF)];
    if (addr < 0xC000) return 0xFF;
    if (addr < 0xD000) return this.wram[addr & 0x0FFF];
    if (addr < 0xE000) return this.wram[(this.svbk << 12) | (addr & 0x0FFF)];
    if (addr < 0xFE00) return this.read(addr - 0x2000);
    if (addr < 0xFEA0) return this.oam[addr - 0xFE00];
    if (addr < 0xFF00) return 0xFF;
    if (addr < 0xFF80) return this.readIO(addr & 0x7F);
    if (addr < 0xFFFF) return this.hram[addr & 0x7F];
    return this.ie;
  };

  GBC.prototype.write = function (addr, v) {
    v &= 0xFF;
    if (addr < 0x8000) {
      if (addr >= 0x2000 && addr < 0x3000) this.romb = (this.romb & 0x100) | v;
      else if (addr >= 0x3000 && addr < 0x4000) this.romb = (this.romb & 0xFF) | ((v & 1) << 8);
      return;
    }
    if (addr < 0xA000) { this.vram[(this.vbk << 13) | (addr & 0x1FFF)] = v; return; }
    if (addr < 0xC000) return;
    if (addr < 0xD000) { this.wram[addr & 0x0FFF] = v; return; }
    if (addr < 0xE000) { this.wram[(this.svbk << 12) | (addr & 0x0FFF)] = v; return; }
    if (addr < 0xFE00) { this.write(addr - 0x2000, v); return; }
    if (addr < 0xFEA0) { this.oam[addr - 0xFE00] = v; return; }
    if (addr < 0xFF00) return;
    if (addr < 0xFF80) { this.writeIO(addr & 0x7F, v); return; }
    if (addr < 0xFFFF) { this.hram[addr & 0x7F] = v; return; }
    this.ie = v;
  };

  GBC.prototype.readIO = function (r) {
    switch (r) {
      case 0x00: {
        var v = 0xCF | this.joySel;
        if (!(this.joySel & 0x10)) v &= ~((this.buttons >> 4) & 0x0F);
        if (!(this.joySel & 0x20)) v &= ~(this.buttons & 0x0F);
        return v & 0xFF;
      }
      case 0x04: return this.div;
      case 0x0F: return this.io[0x0F] | 0xE0;
      case 0x40: return this.lcdc;
      case 0x41: return 0x80 | (this.stat & 0x78) | this.mode() | (this.ly === this.io[0x45] ? 4 : 0);
      case 0x42: return this.scy;
      case 0x43: return this.scx;
      case 0x44: return this.ly;
      case 0x4A: return this.wy;
      case 0x4B: return this.wx;
      case 0x4D: return (this.doubleSpeed ? 0x80 : 0) | (this.key1 & 1) | 0x7E;
      case 0x4F: return this.vbk | 0xFE;
      case 0x68: return this.bgpi;
      case 0x69: return this.bgpal[this.bgpi & 0x3F];
      case 0x70: return this.svbk | 0xF8;
      default: return this.io[r];
    }
  };

  GBC.prototype.writeIO = function (r, v) {
    switch (r) {
      case 0x00: this.joySel = v & 0x30; return;
      case 0x04: this.div = 0; this.divCounter = 0; return;
      case 0x0F: this.io[0x0F] = v & 0x1F; return;
      case 0x16: this.nr21 = v; return;
      case 0x17: this.nr22 = v; return;
      case 0x18: this.nr23 = v; return;
      case 0x19:
        this.nr24 = v;
        if ((v & 0x80) && this.onBlip) {
          var x = this.nr23 | ((v & 7) << 8);
          this.onBlip(131072 / (2048 - x), this.nr22 >> 4, this.nr22 & 7);
        }
        return;
      case 0x40:
        if ((this.lcdc & 0x80) && !(v & 0x80)) { this.ly = 0; this.dot = 0; }
        this.lcdc = v; return;
      case 0x41: this.stat = v; return;
      case 0x42: this.scy = v; return;
      case 0x43: this.scx = v; return;
      case 0x4A: this.wy = v; return;
      case 0x4B: this.wx = v; return;
      case 0x4D: this.key1 = v & 1; return;
      case 0x4F: this.vbk = v & 1; return;
      case 0x68: this.bgpi = v & 0xBF; return;
      case 0x69:
        this.bgpal[this.bgpi & 0x3F] = v;
        if (this.bgpi & 0x80) this.bgpi = 0x80 | ((this.bgpi + 1) & 0x3F);
        return;
      case 0x6A: this.obpi = v & 0xBF; return;
      case 0x6B:
        this.obpal[this.obpi & 0x3F] = v;
        if (this.obpi & 0x80) this.obpi = 0x80 | ((this.obpi + 1) & 0x3F);
        return;
      case 0x70: this.svbk = (v & 7) || 1; return;
      default: this.io[r] = v;
    }
  };

  // ------------------------------------------------------------------ PPU
  GBC.prototype.mode = function () {
    if (!(this.lcdc & 0x80)) return 0;
    if (this.ly >= 144) return 1;
    if (this.dot < 80) return 2;
    if (this.dot < 252) return 3;
    return 0;
  };

  // advance the PPU by n dots
  GBC.prototype.ppu = function (n) {
    if (!(this.lcdc & 0x80)) {
      this.dot += n;
      if (this.dot >= 70224) { this.dot -= 70224; this.frameDone = true; this.frames++; }
      return;
    }
    this.dot += n;
    while (this.dot >= 456) {
      this.dot -= 456;
      if (this.ly < 144) this.renderLine(this.ly);
      this.ly++;
      if (this.ly === 144) {
        this.io[0x0F] |= 1;           // VBlank interrupt
        this.frameDone = true;
        this.frames++;
      } else if (this.ly === 154) {
        this.ly = 0;
        this.winLine = 0;
      }
    }
  };

  GBC.prototype.color = function (pal, idx) {
    var lo = this.bgpal[pal * 8 + idx * 2], hi = this.bgpal[pal * 8 + idx * 2 + 1];
    var c = lo | (hi << 8);
    var r = c & 31, g = (c >> 5) & 31, b = (c >> 10) & 31;
    r = (r << 3) | (r >> 2); g = (g << 3) | (g >> 2); b = (b << 3) | (b >> 2);
    return 0xFF000000 | (b << 16) | (g << 8) | r;
  };

  GBC.prototype.renderLine = function (y) {
    var out = this.frame, base = y * 160;
    var lcdc = this.lcdc;
    var unsignedTiles = lcdc & 0x10;
    var winOn = (lcdc & 0x20) && y >= this.wy && this.wx <= 166;
    var winX = this.wx - 7;
    var bgMap = (lcdc & 0x08) ? 0x1C00 : 0x1800;
    var winMap = (lcdc & 0x40) ? 0x1C00 : 0x1800;
    for (var x = 0; x < 160; x++) {
      var map, tx, ty;
      if (winOn && x >= winX) {
        map = winMap; tx = x - winX; ty = this.winLine;
      } else {
        map = bgMap; tx = (x + this.scx) & 255; ty = (y + this.scy) & 255;
      }
      var mapAddr = map + ((ty >> 3) << 5) + (tx >> 3);
      var tile = this.vram[mapAddr];
      var attr = this.vram[0x2000 + mapAddr];
      var row = ty & 7, col = tx & 7;
      if (attr & 0x40) row = 7 - row;
      if (attr & 0x20) col = 7 - col;
      var tileAddr = unsignedTiles ? tile * 16 : 0x1000 + ((tile << 24) >> 24) * 16;
      tileAddr += ((attr & 0x08) << 10) + row * 2;
      var lo = this.vram[tileAddr], hi = this.vram[tileAddr + 1];
      var bit = 7 - col;
      var idx = ((lo >> bit) & 1) | (((hi >> bit) & 1) << 1);
      out[base + x] = this.color(attr & 7, idx);
    }
    if (winOn) this.winLine++;
  };

  // ------------------------------------------------------------------ CPU helpers
  GBC.prototype.r8 = function () { var v = this.read(this.pc); this.pc = (this.pc + 1) & 0xFFFF; return v; };
  GBC.prototype.r16 = function () { var lo = this.r8(); return lo | (this.r8() << 8); };
  GBC.prototype.push = function (v) {
    this.sp = (this.sp - 1) & 0xFFFF; this.write(this.sp, v >> 8);
    this.sp = (this.sp - 1) & 0xFFFF; this.write(this.sp, v & 0xFF);
  };
  GBC.prototype.pop = function () {
    var lo = this.read(this.sp); this.sp = (this.sp + 1) & 0xFFFF;
    var hi = this.read(this.sp); this.sp = (this.sp + 1) & 0xFFFF;
    return lo | (hi << 8);
  };
  GBC.prototype.getR = function (i) {
    switch (i) {
      case 0: return this.b; case 1: return this.c; case 2: return this.d; case 3: return this.e;
      case 4: return this.h; case 5: return this.l; case 6: return this.read((this.h << 8) | this.l);
      default: return this.a;
    }
  };
  GBC.prototype.setR = function (i, v) {
    switch (i) {
      case 0: this.b = v; break; case 1: this.c = v; break; case 2: this.d = v; break; case 3: this.e = v; break;
      case 4: this.h = v; break; case 5: this.l = v; break; case 6: this.write((this.h << 8) | this.l, v); break;
      default: this.a = v;
    }
  };

  GBC.prototype.alu = function (op, v) {
    var a = this.a, r, cy = (this.f >> 4) & 1;
    switch (op) {
      case 0: r = a + v; this.f = ((r & 0xFF) ? 0 : 0x80) | (((a & 15) + (v & 15)) > 15 ? 0x20 : 0) | (r > 255 ? 0x10 : 0); this.a = r & 0xFF; break;
      case 1: r = a + v + cy; this.f = ((r & 0xFF) ? 0 : 0x80) | (((a & 15) + (v & 15) + cy) > 15 ? 0x20 : 0) | (r > 255 ? 0x10 : 0); this.a = r & 0xFF; break;
      case 2: r = a - v; this.f = 0x40 | ((r & 0xFF) ? 0 : 0x80) | (((a & 15) - (v & 15)) < 0 ? 0x20 : 0) | (r < 0 ? 0x10 : 0); this.a = r & 0xFF; break;
      case 3: r = a - v - cy; this.f = 0x40 | ((r & 0xFF) ? 0 : 0x80) | (((a & 15) - (v & 15) - cy) < 0 ? 0x20 : 0) | (r < 0 ? 0x10 : 0); this.a = r & 0xFF; break;
      case 4: this.a = a & v; this.f = (this.a ? 0 : 0x80) | 0x20; break;
      case 5: this.a = a ^ v; this.f = this.a ? 0 : 0x80; break;
      case 6: this.a = a | v; this.f = this.a ? 0 : 0x80; break;
      case 7: r = a - v; this.f = 0x40 | ((r & 0xFF) ? 0 : 0x80) | (((a & 15) - (v & 15)) < 0 ? 0x20 : 0) | (r < 0 ? 0x10 : 0); break;
    }
  };

  GBC.prototype.inc8 = function (v) {
    var r = (v + 1) & 0xFF;
    this.f = (this.f & 0x10) | (r ? 0 : 0x80) | ((v & 15) === 15 ? 0x20 : 0);
    return r;
  };
  GBC.prototype.dec8 = function (v) {
    var r = (v - 1) & 0xFF;
    this.f = (this.f & 0x10) | 0x40 | (r ? 0 : 0x80) | ((v & 15) === 0 ? 0x20 : 0);
    return r;
  };
  GBC.prototype.addHL = function (v) {
    var hl = (this.h << 8) | this.l, r = hl + v;
    this.f = (this.f & 0x80) | (((hl & 0xFFF) + (v & 0xFFF)) > 0xFFF ? 0x20 : 0) | (r > 0xFFFF ? 0x10 : 0);
    this.h = (r >> 8) & 0xFF; this.l = r & 0xFF;
  };
  GBC.prototype.cond = function (cc) {
    switch (cc) {
      case 0: return !(this.f & 0x80);
      case 1: return !!(this.f & 0x80);
      case 2: return !(this.f & 0x10);
      default: return !!(this.f & 0x10);
    }
  };
  GBC.prototype.getRR = function (i) {   // BC, DE, HL, SP
    switch (i) {
      case 0: return (this.b << 8) | this.c;
      case 1: return (this.d << 8) | this.e;
      case 2: return (this.h << 8) | this.l;
      default: return this.sp;
    }
  };
  GBC.prototype.setRR = function (i, v) {
    v &= 0xFFFF;
    switch (i) {
      case 0: this.b = v >> 8; this.c = v & 0xFF; break;
      case 1: this.d = v >> 8; this.e = v & 0xFF; break;
      case 2: this.h = v >> 8; this.l = v & 0xFF; break;
      default: this.sp = v;
    }
  };

  GBC.prototype.cb = function () {
    var op = this.r8(), reg = op & 7, x = op >> 6, y = (op >> 3) & 7;
    var v = this.getR(reg), r, cyc = reg === 6 ? 4 : 2;
    if (x === 0) {
      var c = (this.f >> 4) & 1, out;
      switch (y) {
        case 0: out = v >> 7; r = ((v << 1) | out) & 0xFF; break;            // RLC
        case 1: out = v & 1; r = (v >> 1) | (out << 7); break;               // RRC
        case 2: out = v >> 7; r = ((v << 1) | c) & 0xFF; break;              // RL
        case 3: out = v & 1; r = (v >> 1) | (c << 7); break;                 // RR
        case 4: out = v >> 7; r = (v << 1) & 0xFF; break;                    // SLA
        case 5: out = v & 1; r = (v >> 1) | (v & 0x80); break;               // SRA
        case 6: out = 0; r = ((v << 4) | (v >> 4)) & 0xFF; break;            // SWAP
        default: out = v & 1; r = v >> 1;                                    // SRL
      }
      this.f = (r ? 0 : 0x80) | (out ? 0x10 : 0);
      this.setR(reg, r);
    } else if (x === 1) {                                                    // BIT
      this.f = (this.f & 0x10) | 0x20 | ((v >> y) & 1 ? 0 : 0x80);
      if (reg === 6) cyc = 3;
    } else if (x === 2) {
      this.setR(reg, v & ~(1 << y));                                         // RES
    } else {
      this.setR(reg, v | (1 << y));                                          // SET
    }
    return cyc;
  };

  // execute one instruction; returns M-cycles
  GBC.prototype.step = function () {
    var pending = this.ie & this.io[0x0F] & 0x1F;
    if (this.halted) {
      if (!pending) return 1;
      this.halted = 0;
    }
    if (this.ime && pending) {
      var bit = 0;
      while (!((pending >> bit) & 1)) bit++;
      this.io[0x0F] &= ~(1 << bit);
      this.ime = 0;
      this.push(this.pc);
      this.pc = 0x40 + bit * 8;
      return 5;
    }
    if (this.eiDelay) { this.eiDelay = 0; this.ime = 1; }
    var op = this.r8(), t, v, cyc;
    if (op >= 0x40 && op < 0x80) {
      if (op === 0x76) { this.halted = 1; return 1; }
      var src = op & 7, dst = (op >> 3) & 7;
      this.setR(dst, this.getR(src));
      return (src === 6 || dst === 6) ? 2 : 1;
    }
    if (op >= 0x80 && op < 0xC0) {
      var s = op & 7;
      this.alu((op >> 3) & 7, this.getR(s));
      return s === 6 ? 2 : 1;
    }
    switch (op) {
      case 0x00: return 1;
      case 0x01: case 0x11: case 0x21: case 0x31: this.setRR(op >> 4, this.r16()); return 3;
      case 0x02: this.write((this.b << 8) | this.c, this.a); return 2;
      case 0x12: this.write((this.d << 8) | this.e, this.a); return 2;
      case 0x22: t = (this.h << 8) | this.l; this.write(t, this.a); this.setRR(2, t + 1); return 2;
      case 0x32: t = (this.h << 8) | this.l; this.write(t, this.a); this.setRR(2, t - 1); return 2;
      case 0x03: case 0x13: case 0x23: case 0x33: t = op >> 4; this.setRR(t, this.getRR(t) + 1); return 2;
      case 0x0B: case 0x1B: case 0x2B: case 0x3B: t = op >> 4; this.setRR(t, this.getRR(t) - 1); return 2;
      case 0x04: case 0x0C: case 0x14: case 0x1C: case 0x24: case 0x2C: case 0x3C:
        t = (op >> 3) & 7; this.setR(t, this.inc8(this.getR(t))); return 1;
      case 0x34: t = (this.h << 8) | this.l; this.write(t, this.inc8(this.read(t))); return 3;
      case 0x05: case 0x0D: case 0x15: case 0x1D: case 0x25: case 0x2D: case 0x3D:
        t = (op >> 3) & 7; this.setR(t, this.dec8(this.getR(t))); return 1;
      case 0x35: t = (this.h << 8) | this.l; this.write(t, this.dec8(this.read(t))); return 3;
      case 0x06: case 0x0E: case 0x16: case 0x1E: case 0x26: case 0x2E: case 0x3E:
        this.setR((op >> 3) & 7, this.r8()); return 2;
      case 0x36: v = this.r8(); this.write((this.h << 8) | this.l, v); return 3;
      case 0x07: t = this.a >> 7; this.a = ((this.a << 1) | t) & 0xFF; this.f = t ? 0x10 : 0; return 1;
      case 0x0F: t = this.a & 1; this.a = (this.a >> 1) | (t << 7); this.f = t ? 0x10 : 0; return 1;
      case 0x17: t = this.a >> 7; this.a = ((this.a << 1) | ((this.f >> 4) & 1)) & 0xFF; this.f = t ? 0x10 : 0; return 1;
      case 0x1F: t = this.a & 1; this.a = (this.a >> 1) | (((this.f >> 4) & 1) << 7); this.f = t ? 0x10 : 0; return 1;
      case 0x08: t = this.r16(); this.write(t, this.sp & 0xFF); this.write((t + 1) & 0xFFFF, this.sp >> 8); return 5;
      case 0x09: case 0x19: case 0x29: case 0x39: this.addHL(this.getRR(op >> 4)); return 2;
      case 0x0A: this.a = this.read((this.b << 8) | this.c); return 2;
      case 0x1A: this.a = this.read((this.d << 8) | this.e); return 2;
      case 0x2A: t = (this.h << 8) | this.l; this.a = this.read(t); this.setRR(2, t + 1); return 2;
      case 0x3A: t = (this.h << 8) | this.l; this.a = this.read(t); this.setRR(2, t - 1); return 2;
      case 0x10:
        this.r8();
        if (this.key1 & 1) { this.doubleSpeed ^= 1; this.key1 = 0; }
        return 1;
      case 0x18: v = this.r8(); this.pc = (this.pc + ((v << 24) >> 24)) & 0xFFFF; return 3;
      case 0x20: case 0x28: case 0x30: case 0x38:
        v = this.r8();
        if (this.cond((op >> 3) & 3)) { this.pc = (this.pc + ((v << 24) >> 24)) & 0xFFFF; return 3; }
        return 2;
      case 0x27: {
        var a = this.a, n = this.f & 0x40, hf = this.f & 0x20, cf = this.f & 0x10, adj = 0;
        if (!n) {
          if (cf || a > 0x99) { adj |= 0x60; cf = 0x10; }
          if (hf || (a & 15) > 9) adj |= 0x06;
          a = (a + adj) & 0xFF;
        } else {
          if (cf) adj |= 0x60;
          if (hf) adj |= 0x06;
          a = (a - adj) & 0xFF;
        }
        this.a = a; this.f = (a ? 0 : 0x80) | n | cf; return 1;
      }
      case 0x2F: this.a ^= 0xFF; this.f |= 0x60; return 1;
      case 0x37: this.f = (this.f & 0x80) | 0x10; return 1;
      case 0x3F: this.f = (this.f & 0x80) | ((this.f & 0x10) ^ 0x10); return 1;
      case 0xC0: case 0xC8: case 0xD0: case 0xD8:
        if (this.cond((op >> 3) & 3)) { this.pc = this.pop(); return 5; }
        return 2;
      case 0xC1: case 0xD1: case 0xE1: this.setRR((op >> 4) & 3, this.pop()); return 3;
      case 0xF1: t = this.pop(); this.a = t >> 8; this.f = t & 0xF0; return 3;
      case 0xC2: case 0xCA: case 0xD2: case 0xDA:
        t = this.r16(); if (this.cond((op >> 3) & 3)) { this.pc = t; return 4; } return 3;
      case 0xC3: this.pc = this.r16(); return 4;
      case 0xC4: case 0xCC: case 0xD4: case 0xDC:
        t = this.r16(); if (this.cond((op >> 3) & 3)) { this.push(this.pc); this.pc = t; return 6; } return 3;
      case 0xC5: case 0xD5: case 0xE5: this.push(this.getRR((op >> 4) & 3)); return 4;
      case 0xF5: this.push((this.a << 8) | (this.f & 0xF0)); return 4;
      case 0xC6: case 0xCE: case 0xD6: case 0xDE: case 0xE6: case 0xEE: case 0xF6: case 0xFE:
        this.alu((op >> 3) & 7, this.r8()); return 2;
      case 0xC7: case 0xCF: case 0xD7: case 0xDF: case 0xE7: case 0xEF: case 0xF7: case 0xFF:
        this.push(this.pc); this.pc = op & 0x38; return 4;
      case 0xC9: this.pc = this.pop(); return 4;
      case 0xD9: this.pc = this.pop(); this.ime = 1; return 4;
      case 0xCB: return this.cb();
      case 0xCD: t = this.r16(); this.push(this.pc); this.pc = t; return 6;
      case 0xE0: this.write(0xFF00 | this.r8(), this.a); return 3;
      case 0xF0: this.a = this.read(0xFF00 | this.r8()); return 3;
      case 0xE2: this.write(0xFF00 | this.c, this.a); return 2;
      case 0xF2: this.a = this.read(0xFF00 | this.c); return 2;
      case 0xE8: case 0xF8: {
        v = this.r8(); var sv = (v << 24) >> 24, sp = this.sp, r = (sp + sv) & 0xFFFF;
        this.f = (((sp & 15) + (v & 15)) > 15 ? 0x20 : 0) | (((sp & 255) + v) > 255 ? 0x10 : 0);
        if (op === 0xE8) { this.sp = r; return 4; }
        this.h = r >> 8; this.l = r & 0xFF; return 3;
      }
      case 0xE9: this.pc = (this.h << 8) | this.l; return 1;
      case 0xEA: this.write(this.r16(), this.a); return 4;
      case 0xFA: this.a = this.read(this.r16()); return 4;
      case 0xF3: this.ime = 0; this.eiDelay = 0; return 1;
      case 0xFB: this.eiDelay = 1; return 1;
      case 0xF9: this.sp = (this.h << 8) | this.l; return 2;
      default:
        throw new Error('illegal opcode ' + op.toString(16) + ' at ' + ((this.pc - 1) & 0xFFFF).toString(16));
    }
  };

  // run until the next frame is complete
  GBC.prototype.runFrame = function () {
    this.frameDone = false;
    var guard = 0;
    while (!this.frameDone) {
      var m = this.step();
      // DIV ticks every 64 M-cycles at either speed
      this.divCounter += m;
      while (this.divCounter >= 64) { this.divCounter -= 64; this.div = (this.div + 1) & 0xFF; }
      this.ppu(this.doubleSpeed ? m * 2 : m * 4);
      if (++guard > 2000000) break;
    }
  };

  root.GBC = GBC;
  if (typeof module !== 'undefined' && module.exports) module.exports = GBC;
})(typeof window !== 'undefined' ? window : globalThis);
