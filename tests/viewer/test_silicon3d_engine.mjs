import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import vm from 'node:vm';
import { webcrypto } from 'node:crypto';

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..', '..');

const Silicon3DEngine = require(path.join(ROOT, 'viewer', 'silicon3d_engine.js'));

const DIE_NAMES = [
  'logicnet_core',
  'ir_pulse_ai_core',
  'tt_um_silicon_ai',
  'gbdt_core',
];

const ALL_16_CELL_TYPES = [
  'INV_X1',
  'BUF_X1',
  'NAND2_X1',
  'NOR2_X1',
  'NAND3_X1',
  'NOR3_X1',
  'AOI21_X1',
  'OAI21_X1',
  'AOI22_X1',
  'OAI22_X1',
  'XOR2_X1',
  'MUX2_X1',
  'DFF_P',
  'TIEHI_X1',
  'TIELO_X1',
  'FILL_X1',
];

const latestM3Id = fs.readFileSync(path.join(ROOT, 'build', 'latest_m3.txt'), 'utf8').trim();
const m3Dir = path.join(ROOT, 'build', latestM3Id);

const diesById = {};
for (const name of DIE_NAMES) {
  const p = path.join(m3Dir, 'asic', 'dies', `${name}_view.json`);
  diesById[name] = JSON.parse(fs.readFileSync(p, 'utf8'));
}

function makePrng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s;
  };
}

function buildDeterministicVectors(gateDag, count, seed) {
  const rand = makePrng(seed);
  const inEntries = Object.entries(gateDag.input_buses || {});
  const hasDff = (gateDag.dff_cells || []).length > 0;
  const vectors = [];

  for (let v = 0; v < count; v++) {
    const stim = {};
    for (const [busName, bitNets] of inEntries) {
      const width = bitNets.length;
      if (v === 0) {
        stim[busName] = 0;
      } else if (v === 1) {
        stim[busName] = width === 1 ? 1 : ((1 << Math.min(20, width)) - 1);
      } else {
        const raw = rand();
        if (width === 1) {
          stim[busName] = raw & 1;
        } else if (width <= 8) {
          stim[busName] = raw & ((1 << width) - 1);
        } else {
          // Signed two's-complement span [-2^(w-1) .. 2^(w-1)-1]
          const span = 1 << width;
          const half = 1 << (width - 1);
          stim[busName] = (raw % span) - half;
        }
      }
    }
    const clockEdge = hasDff ? (v % 3 !== 1) : false;
    vectors.push({ stim, clockEdge });
  }
  return vectors;
}

function createRecordingCanvasMock(width = 840, height = 480, minimal = false) {
  const texts = [];
  let drawOps = 0;

  const baseCtx = {
    fillStyle: '#000',
    strokeStyle: '#000',
    lineWidth: 1,
    globalAlpha: 1,
    font: '10px monospace',
    textBaseline: 'alphabetic',
    setTransform() { drawOps++; },
    fillRect() { drawOps++; },
    strokeRect() { drawOps++; },
    clearRect() { drawOps++; },
    beginPath() { drawOps++; },
    moveTo() { drawOps++; },
    lineTo() { drawOps++; },
    stroke() { drawOps++; },
    fill() { drawOps++; },
    arc() { drawOps++; },
    save() { drawOps++; },
    restore() { drawOps++; },
    setLineDash() { drawOps++; },
    fillText(txt) {
      drawOps++;
      texts.push(String(txt));
    },
    measureText(t) {
      return { width: String(t).length * 6.2 };
    },
  };

  if (!minimal) {
    baseCtx.closePath = () => { drawOps++; };
    baseCtx.rect = () => { drawOps++; };
    baseCtx.clip = () => { drawOps++; };
  }

  return {
    width,
    height,
    texts,
    getDrawOps: () => drawOps,
    getBoundingClientRect: () => ({ left: 0, top: 0, width, height }),
    getContext: (kind) => (kind === '2d' ? baseCtx : null),
  };
}

test('Silicon3DEngine.evaluateGateDag matches Python asic.evaluate_gate_dag_python 100% bit-for-bit across 64 vectors x 4 dies', () => {
  const allVectors = {};
  for (let i = 0; i < DIE_NAMES.length; i++) {
    const name = DIE_NAMES[i];
    allVectors[name] = buildDeterministicVectors(diesById[name].gate_dag, 64, 0x20261226 + i * 977);
  }

  const pyOracleScript = `
import json, sys
from pathlib import Path
from asic.gate_dag import evaluate_gate_dag_python

payload = json.loads(sys.stdin.read())
m3_dir = Path(payload["m3_dir"])
results = {}
for die_name, vecs in payload["vectors"].items():
    view = json.loads((m3_dir / "asic" / "dies" / f"{die_name}_view.json").read_text(encoding="utf-8"))
    gd = view["gate_dag"]
    q = None
    die_out = []
    for item in vecs:
        ev = evaluate_gate_dag_python(gd, item["stim"], q, clock_edge=bool(item["clockEdge"]))
        q = ev["dff_q"]
        die_out.append({
            "outputs": ev["outputs"],
            "nets_str": "".join("1" if b else "0" for b in ev["nets"]),
            "dff_q": ev["dff_q"],
        })
    results[die_name] = die_out
sys.stdout.write(json.dumps(results))
`;

  const pyStdout = execFileSync('python3', ['-c', pyOracleScript], {
    cwd: ROOT,
    input: JSON.stringify({ m3_dir: m3Dir, vectors: allVectors }),
    encoding: 'utf8',
    maxBuffer: 64 * 1024 * 1024,
  });
  const pyResults = JSON.parse(pyStdout);

  for (const name of DIE_NAMES) {
    const gd = diesById[name].gate_dag;
    const vecs = allVectors[name];
    const expectedList = pyResults[name];
    assert.equal(expectedList.length, 64, `Expected 64 oracle results for ${name}`);

    let dffQ = null;
    let mismatches = 0;
    for (let v = 0; v < vecs.length; v++) {
      const jsRes = Silicon3DEngine.evaluateGateDag(gd, vecs[v].stim, dffQ, vecs[v].clockEdge);
      dffQ = jsRes.dffQ;
      assert.ok(jsRes.nets instanceof Uint8Array, 'nets must be Uint8Array');
      assert.equal(jsRes.nets.length, gd.max_net_id + 1);

      const exp = expectedList[v];
      assert.deepEqual(jsRes.outputs, exp.outputs, `${name} vector #${v} output bus mismatch`);
      assert.deepEqual(jsRes.dffQ, exp.dff_q, `${name} vector #${v} DFF state mismatch`);

      let jsNetStr = '';
      for (let n = 0; n < jsRes.nets.length; n++) {
        jsNetStr += jsRes.nets[n] ? '1' : '0';
      }
      if (jsNetStr !== exp.nets_str) {
        mismatches++;
      }
    }
    assert.equal(mismatches, 0, `Expected 0 internal net mismatches on ${name}, got ${mismatches}`);
  }
});

test('gbdt_core (2,520 gates / 14,740 MOSFETs) evaluates in < 5 ms per vector and computeWavefrontState tracks STA arrivals', () => {
  const gbdtDag = diesById.gbdt_core.gate_dag;
  assert.equal(gbdtDag.cells.length, 2520);

  const vecs = buildDeterministicVectors(gbdtDag, 64, 0x5150cafe);
  // Warm up JIT once
  Silicon3DEngine.evaluateGateDag(gbdtDag, vecs[0].stim, null, false);

  const t0 = performance.now();
  for (let i = 0; i < vecs.length; i++) {
    Silicon3DEngine.evaluateGateDag(gbdtDag, vecs[i].stim, null, false);
  }
  const elapsedMs = performance.now() - t0;
  const perVecMs = elapsedMs / vecs.length;
  assert.ok(
    perVecMs < 5.0,
    `Expected gbdt_core evaluation < 5.0 ms/vector, measured ${perVecMs.toFixed(3)} ms/vector`
  );

  // Verify computeWavefrontState monotonic settling from prevStim -> currStim
  const lnDag = diesById.logicnet_core.gate_dag;
  const prevStim = vecs[0].stim;
  const currStim = vecs[3].stim;
  const maxPs = Silicon3DEngine.getMaxCritPs(lnDag);
  assert.ok(maxPs > 1500 && maxPs < 3000, `Unexpected logicnet_core maxCritPs=${maxPs}`);

  const wStart = Silicon3DEngine.computeWavefrontState(lnDag, prevStim, currStim, null, 0);
  const wMid = Silicon3DEngine.computeWavefrontState(lnDag, prevStim, currStim, null, maxPs * 0.45);
  const wEnd = Silicon3DEngine.computeWavefrontState(lnDag, prevStim, currStim, null, maxPs + 5);

  assert.equal(wStart.latched, false);
  assert.equal(wEnd.latched, true);
  assert.deepEqual(wEnd.outputs, wEnd.currState.outputs);
  assert.deepEqual(Array.from(wEnd.netValue), Array.from(wEnd.currState.nets));
  assert.ok(wMid.togglingCellCount > 0, 'Expected real gate transitions between distinct RF stimuli');
  assert.ok(wMid.wavefrontCellCount > 0, 'Expected active wavefront gates at mid-propagation');
});

test('drawHelix3D, drawWafer3D (single + Dual-Die Race + Predict-First seal), and drawMosfetMicroscope3D across all 16 CMOS cell types', () => {
  // 1. Canvas A: drawHelix3D on both full and minimal 2D canvas mocks
  const iArr = [];
  const qArr = [];
  for (let n = 0; n < 240; n++) {
    iArr.push(Math.round(Math.cos(n * 0.21) * 380));
    qArr.push(Math.round(Math.sin(n * 0.21) * 380));
  }
  for (const minimal of [false, true]) {
    const cvHelix = createRecordingCanvasMock(1180, 300, minimal);
    const hRes = Silicon3DEngine.drawHelix3D(cvHelix, {
      iArr,
      qArr,
      adcWidth: 10,
      cycle: 120,
      zoomSpan: 96,
      cam: { yaw: -0.48, pitch: 0.40 },
    });
    assert.ok(hRes && Number.isFinite(hRes.mag));
    assert.ok(cvHelix.getDrawOps() > 40);
  }

  // 2. Canvas B: drawWafer3D single-die exploded across all 4 dies + Predict-First output sealing check
  for (const dieName of DIE_NAMES) {
    const die = diesById[dieName];
    const vecs = buildDeterministicVectors(die.gate_dag, 3, 0x9911);
    const cvWafer = createRecordingCanvasMock(840, 480, false);
    const resSealed = Silicon3DEngine.drawWafer3D(cvWafer, {
      raceMode: false,
      die,
      prevStim: vecs[0].stim,
      currStim: vecs[2].stim,
      tPs: Silicon3DEngine.getMaxCritPs(die.gate_dag) * 0.5,
      explode: 2.8,
      cam: { yaw: -0.58, pitch: 0.88, zoom: 1.08, panX: 0, panY: 0, isoMode: true },
      layers: { wells: true, poly: true, rails: true, routing: true, crit: true },
      activeCone: '__all__',
      sealOutputs: true,
    });
    assert.equal(resSealed.screenCellBoxes.length, die.instances.length);
    // Stratum labels must render when explode >= 1.6x
    assert.ok(cvWafer.texts.some((t) => t.includes('z5 MET3')), `Expected z5 MET3 stratum label on ${dieName}`);
    if (dieName === 'logicnet_core' || dieName === 'gbdt_core') {
      assert.ok(
        cvWafer.texts.some((t) => t.includes('Output: SEALED (predict in Sec 02)')),
        `RF die ${dieName} must seal output verdict when !revealed`
      );
      assert.ok(
        !cvWafer.texts.some((t) => t.includes('1.8V Out: mod=')),
        `RF die ${dieName} must not leak mod_vote when sealed`
      );
    }
  }

  // 3. Canvas B: Dual-Die Race Mode (logicnet_core vs gbdt_core @ t = 2,070.4 ps)
  const lnDie = diesById.logicnet_core;
  const gbDie = diesById.gbdt_core;
  const raceVecs = buildDeterministicVectors(lnDie.gate_dag, 3, 0x4242);
  const cvRace = createRecordingCanvasMock(840, 480, false);
  const raceRes = Silicon3DEngine.drawWafer3D(cvRace, {
    raceMode: true,
    leftDie: lnDie,
    rightDie: gbDie,
    prevStim: raceVecs[0].stim,
    currStim: raceVecs[2].stim,
    tPs: 2070.43,
    explode: 2.4,
    cam: { yaw: -0.58, pitch: 0.88, zoom: 1.08, panX: 0, panY: 0, isoMode: true },
    layers: { wells: true, poly: true, rails: true, routing: true, crit: true },
    sealOutputs: true,
  });
  assert.equal(
    raceRes.screenCellBoxes.length,
    lnDie.instances.length + gbDie.instances.length,
    'Dual-die race must register hit-test boxes for both wafers'
  );
  assert.ok(cvRace.texts.some((t) => t.includes('✓ SETTLED @ 2070.4 ps')));
  assert.ok(cvRace.texts.some((t) => t.includes('5.18× delay')));

  // 4. Canvas C: drawMosfetMicroscope3D across ALL 16 CMOS cell types (0 runtime exceptions)
  const syntheticMacros = diesById.tt_um_silicon_ai.cell_macros;
  for (const cellType of ALL_16_CELL_TYPES) {
    const spec = Silicon3DEngine.CELL_PIN_SPECS[cellType];
    assert.ok(spec, `Missing CELL_PIN_SPECS entry for ${cellType}`);

    const syntheticDie = {
      die_id: 'unit_cell_test',
      critical_path: { critical_cell_ids: [0] },
      cell_macros: syntheticMacros,
      instances: [{ id: 0, cell: cellType, x: 1000, y: 1000, group: 'test', cones: ['Y'] }],
      gate_dag: {
        max_net_id: 5,
        input_buses: { A: [0], B: [1], C: [2], S: [3] },
        output_buses: { Y: [4] },
        dff_cells: cellType === 'DFF_P' ? [0] : [],
        cells: [[spec.op, spec.output ? 4 : -1, 0, 1, 2, 3, 420, 55]],
        topo: [0],
        net_arrival_tenths_ps: [0, 0, 0, 0, 420, 0],
      },
    };
    const wave = Silicon3DEngine.computeWavefrontState(
      syntheticDie.gate_dag,
      { A: 0, B: 1, C: 0, S: 0 },
      { A: 1, B: 0, C: 1, S: 1 },
      cellType === 'DFF_P' ? [1] : null,
      42.0
    );

    // Test both live wafer extraction and manual pin override on every cell type
    const overrides = {};
    for (const pName of spec.inputs) {
      overrides[pName] = 1;
    }
    const cellStateLive = Silicon3DEngine.extractCellPinState(syntheticDie, 0, wave, null);
    const cellStateOver = Silicon3DEngine.extractCellPinState(syntheticDie, 0, wave, overrides, 1);

    for (const minimal of [false, true]) {
      const cvMosfet = createRecordingCanvasMock(540, 320, minimal);
      const r1 = Silicon3DEngine.drawMosfetMicroscope3D(cvMosfet, {
        cellState: cellStateLive,
        cam: { yaw: -0.48, pitch: 0.62 },
      });
      const r2 = Silicon3DEngine.drawMosfetMicroscope3D(cvMosfet, {
        cellState: cellStateOver,
        cam: { yaw: 0.35, pitch: 0.85 },
      });
      assert.ok(r1 && r2, `drawMosfetMicroscope3D failed on ${cellType}`);
    }
  }
});

test('Full app.js + silicon3d_engine.js integration boots M2+M3, seals Predict-First, and drives interactive 3D controls', async () => {
  const m2Id = fs.readFileSync(path.join(ROOT, 'build', 'latest_m2.txt'), 'utf8').trim();
  const m2Dir = path.join(ROOT, 'build', m2Id);
  const html = fs.readFileSync(path.join(ROOT, 'viewer', 'index.html'), 'utf8');
  const engineJs = fs.readFileSync(path.join(ROOT, 'viewer', 'silicon3d_engine.js'), 'utf8');
  const appJs = fs.readFileSync(path.join(ROOT, 'viewer', 'app.js'), 'utf8');

  class Elem {
    constructor(tag, id = '') {
      this.tagName = tag.toUpperCase();
      this.id = id;
      this.className = '';
      this.hidden = false;
      this.disabled = false;
      this.checked = false;
      this.value = '';
      this.style = {};
      this.dataset = {};
      this.attrs = {};
      this.children = [];
      this.listeners = {};
      this._text = '';
      this.width = 840;
      this.height = 480;
      this.selectedIndex = 0;
      this.options = this.children;
      const self = this;
      this.classList = {
        add(c) { const s = new Set(self.className.split(/\s+/).filter(Boolean)); s.add(c); self.className = [...s].join(' '); },
        remove(c) { const s = new Set(self.className.split(/\s+/).filter(Boolean)); s.delete(c); self.className = [...s].join(' '); },
        toggle(c, force) {
          const has = self.className.split(/\s+/).includes(c);
          const want = force === undefined ? !has : Boolean(force);
          if (want) this.add(c); else this.remove(c);
        },
        contains(c) { return self.className.split(/\s+/).includes(c); },
      };
      this._canvasMock = createRecordingCanvasMock(this.width, this.height, false);
    }
    get textContent() {
      if (this.children.length === 0) return this._text;
      return this._text + this.children.map((c) => (typeof c === 'string' ? c : c.textContent)).join('');
    }
    set textContent(v) {
      this._text = String(v ?? '');
      this.children.length = 0;
    }
    appendChild(child) { this.children.push(child); return child; }
    append(...items) { items.forEach((it) => this.children.push(it)); }
    setAttribute(k, v) {
      this.attrs[k] = String(v);
      if (k.startsWith('data-')) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        this.dataset[camel] = String(v);
      }
    }
    getAttribute(k) { return this.attrs[k] ?? null; }
    addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
    dispatch(evName, payload = {}) {
      (this.listeners[evName] || []).forEach((fn) => fn({ preventDefault() {}, target: this, ...payload }));
    }
    click() { this.dispatch('click'); }
    getBoundingClientRect() { return { left: 0, top: 0, width: this.width, height: this.height }; }
    setPointerCapture() {}
    getContext(kind) { return this._canvasMock.getContext(kind); }
    querySelector(sel) {
      if (sel === 'tbody') {
        if (!this._tbody) { this._tbody = new Elem('tbody'); this.children.push(this._tbody); }
        return this._tbody;
      }
      return null;
    }
    querySelectorAll() { return this.children; }
  }

  const byId = new Map();
  const allButtons = [];
  for (const m of html.matchAll(/<([a-z0-9]+)\b([^>]*)>/gi)) {
    const tag = m[1];
    const attrStr = m[2];
    const idMatch = attrStr.match(/\bid="([^"]+)"/);
    const el = new Elem(tag, idMatch ? idMatch[1] : '');
    if (/\bhidden\b/.test(attrStr)) el.hidden = true;
    if (/\bchecked\b/.test(attrStr)) el.checked = true;
    const clsM = attrStr.match(/\bclass="([^"]+)"/);
    if (clsM) el.className = clsM[1];
    const valM = attrStr.match(/\bvalue="([^"]+)"/);
    if (valM) el.value = valM[1];
    for (const dm of attrStr.matchAll(/\bdata-([a-z0-9-]+)="([^"]+)"/gi)) {
      el.setAttribute('data-' + dm[1], dm[2]);
    }
    if (el.id) byId.set(el.id, el);
    if (tag.toLowerCase() === 'button') allButtons.push(el);
  }

  const document = {
    getElementById(id) {
      if (!byId.has(id)) byId.set(id, new Elem('div', id));
      return byId.get(id);
    },
    createElement(tag) { return new Elem(tag); },
    createElementNS(_ns, tag) { return new Elem(tag); },
    createTextNode(txt) { return String(txt); },
    addEventListener() {},
    querySelectorAll(sel) {
      if (sel === '#predictChoices .choice-btn') return allButtons.filter((b) => b.dataset.choice);
      if (sel === '.zoom-group .seg-btn') return allButtons.filter((b) => b.dataset.zoom !== undefined);
      if (sel === '#logicArchTabs .seg-btn') return allButtons.filter((b) => b.dataset.arch);
      if (sel === '#svModuleTabs .seg-btn') return allButtons.filter((b) => b.dataset.sv);
      if (sel === '#waterfallWidthTabs .seg-btn') return allButtons.filter((b) => b.dataset.w);
      if (sel === '#paretoTargetTabs .seg-btn') return allButtons.filter((b) => b.dataset.target);
      if (sel === '#dieSelectorTabs .seg-btn') return byId.get('dieSelectorTabs').children || [];
      return [];
    },
  };

  async function localFetch(url) {
    const clean = String(url).split('?')[0];
    let filePath = null;
    if (clean.startsWith('/data_m2/')) {
      filePath = path.join(m2Dir, clean.slice('/data_m2/'.length));
    } else if (clean.startsWith('/data_m3/')) {
      filePath = path.join(m3Dir, clean.slice('/data_m3/'.length));
    }
    if (filePath && fs.existsSync(filePath)) {
      const buf = fs.readFileSync(filePath);
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      return {
        ok: true,
        status: 200,
        arrayBuffer: async () => ab,
        text: async () => buf.toString('utf8'),
        json: async () => JSON.parse(buf.toString('utf8')),
      };
    }
    return { ok: false, status: 404, json: async () => ({ error: 'not found' }) };
  }

  const win = { crypto: webcrypto, devicePixelRatio: 2, addEventListener() {} };
  const sandbox = {
    window: win,
    crypto: webcrypto,
    document,
    navigator: {},
    fetch: localFetch,
    TextDecoder,
    Uint8Array,
    Int32Array,
    Float32Array,
    ArrayBuffer,
    DataView,
    Blob,
    WeakMap,
    Set,
    Map,
    URLSearchParams,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
    setTimeout,
    clearTimeout,
    setInterval: () => 1,
    clearInterval() {},
    console,
  };
  sandbox.window.window = win;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(engineJs, sandbox);
  vm.runInContext(appJs + '\n;globalThis.__S = S; globalThis.__M3 = M3;', sandbox);

  await new Promise((r) => setTimeout(r, 180));

  const S = sandbox.__S;
  const M3 = sandbox.__M3;
  assert.equal(S.revealed, false);
  assert.equal(document.getElementById('revealZone').hidden, true);
  assert.equal(M3.explode, 2.4);
  assert.ok(M3.mosfetCellId !== null, 'Auto-selected critical-path MOSFET cell must be populated on boot');
  assert.ok(document.getElementById('mosfetPinButtons').children.length >= 2, 'MOSFET pin toggle buttons must render');

  // Verify RF die is sealed before prediction in Section 02
  const siliconTextsPre = document.getElementById('cvSilicon3D')._canvasMock.texts;
  assert.ok(siliconTextsPre.some((t) => t.includes('Output: SEALED (predict in Sec 02)')));

  // Toggle manual 130 nm polysilicon gate finger button and then sync back to wafer
  const firstPinBtn = document.getElementById('mosfetPinButtons').children[0];
  const beforePinLabel = firstPinBtn.textContent;
  firstPinBtn.click();
  assert.notEqual(firstPinBtn.textContent, beforePinLabel, 'Clicking pin button must flip 0V <-> 1.8V');
  assert.ok(firstPinBtn.textContent.includes('*'));
  const syncBtn = document.getElementById('mosfetPinButtons').children.at(-1);
  syncBtn.click();
  assert.equal(firstPinBtn.textContent, beforePinLabel, 'Sync to Wafer must clear manual pin override');

  // Toggle Dual-Die Race Mode and scrub picosecond slider
  document.getElementById('btnDieRaceMode').click();
  await new Promise((r) => setTimeout(r, 80));
  assert.equal(M3.raceMode, true);
  assert.ok(M3.maxPs > 10000);
  assert.equal(document.getElementById('dieScoreTitle').textContent, 'Modeled comparison');
  assert.equal(document.getElementById('dieConeStrip').hidden, true);
  assert.ok(document.getElementById('dieMetricsBody').children.length >= 7);

  const psSlider = document.getElementById('diePsSlider');
  psSlider.value = '1450';
  psSlider.dispatch('input');
  assert.equal(M3.tPs, 1450);
});

test('Wide >32-bit input buses and wavefront cache keys match Python bit-for-bit without 32-bit truncation', () => {
  const cells = [];
  const inNets = [];
  const outNets = [];
  const topo = [];
  for (let b = 0; b < 36; b++) {
    inNets.push(b);
    outNets.push(36 + b);
    cells.push([2, 36 + b, b, -1, -1, -1, 120, 45]);
    topo.push(b);
  }
  const dag36 = {
    max_net_id: 71,
    input_buses: { x: inNets },
    output_buses: { y: outNets },
    dff_cells: [],
    cells,
    topo,
    net_arrival_tenths_ps: new Array(72).fill(120),
  };
  const val36 = 0x500000002; // 21474836482 (> 2^34)
  const res = Silicon3DEngine.evaluateGateDag(dag36, { x: val36 });
  assert.equal(res.outputs.y, val36);

  const wf = Silicon3DEngine.computeWavefrontState(dag36, { x: 0 }, { x: 0x100000000 }, null, 20);
  assert.equal(wf.togglingCellCount, 1);

  // 64-bit BigInt bus (> Number.MAX_SAFE_INTEGER = 9007199254740991n) preserves bit 0 without float64 rounding
  const b64 = [...Array(64).keys()];
  const x64 = 9007199254740993n;
  const dag64 = {
    max_net_id: 127,
    input_buses: { x: b64 },
    output_buses: { y: b64.map((i) => i + 64) },
    dff_cells: [],
    cells: b64.map((i) => [2, i + 64, i, -1, -1, -1, 120, 45]),
    topo: b64,
    net_arrival_tenths_ps: new Array(128).fill(120),
  };
  const r64 = Silicon3DEngine.evaluateGateDag(dag64, { x: x64 });
  assert.equal(r64.outputs.y, 9007199254740993n);
  const wf64 = Silicon3DEngine.computeWavefrontState(dag64, { x: 0n }, { x: x64 }, null, 25);
  assert.equal(wf64.outputs.y, 9007199254740993n);

  // Exact tenths-of-picosecond critical-path boundary (14226 tenths = 1422.6 ps, where 14226 * 0.1 === 1422.6000000000001)
  const irDag49 = diesById.ir_pulse_ai_core.gate_dag;
  const irCritPs = Silicon3DEngine.getMaxCritPs(irDag49);
  const wfIrBoundary = Silicon3DEngine.computeWavefrontState(
    irDag49,
    {},
    { f7_norm_pw_margin: 3, locked_proto: 3 },
    null,
    irCritPs
  );
  assert.equal(irCritPs, 1422.6);
  const before = Silicon3DEngine.computeWavefrontState(
    irDag49, {}, { f7_norm_pw_margin: 3, locked_proto: 3 }, null, irCritPs - 0.04
  );
  assert.equal(before.latched, false);
  assert.equal(before.outputs.bit_vote, 0);
  assert.equal(wfIrBoundary.outputs.bit_vote, 1);
  assert.equal(wfIrBoundary.latched, true);
  assert.deepEqual(wfIrBoundary.outputs, wfIrBoundary.currState.outputs);
});

test('Phone layouts fit the rotated stack and keep both race lanes selectable at the exact finish', () => {
  const leftDie = diesById.logicnet_core;
  const rightDie = diesById.gbdt_core;
  const v = buildDeterministicVectors(leftDie.gate_dag, 2, 42);
  const args = {
    phone: true, sealOutputs: true, tPs: 2070.4,
    prevStim: v[0].stim, currStim: v[1].stim,
  };
  for (const [width, height] of [[302, 224], [364, 316], [585, 234]]) {
    for (const [pitch, yaw, explode] of [[0.88, -0.58, 2.4], [1.38, 2.1, 7], [0.22, -2.5, 1]]) {
      const canvas = createRecordingCanvasMock(width, height);
      const cam = { pitch, yaw, zoom: 1.08 };
      const result = Silicon3DEngine.drawWafer3D(canvas, { ...args, die: leftDie, cam, explode });
      assert.equal(result.screenCellBoxes.length, leftDie.instances.length);
      assert.ok(result.screenCellBoxes.every(b => b.minX > 0 && b.minY > 0 && b.maxX < width && b.maxY < height));
      assert.deepEqual(canvas.texts, [], 'Compact readouts belong outside the die');
    }
  }
  const width = 302, height = 303, raceLabelWidth = 108;
  const race = { ...args, raceMode: true, leftDie, rightDie, raceLabelWidth };
  const canvas = createRecordingCanvasMock(width, height);
  for (const zoom of [1.08, 3]) {
    const result = Silicon3DEngine.drawWafer3D(canvas, { ...race, cam: { zoom } });
    assert.equal(result.leftWave.latched, true);
    assert.equal(result.rightWave.latched, false);
    for (const [chip, top] of [[leftDie, 0], [rightDie, height / 2]]) {
      const boxes = result.screenCellBoxes.filter(b => b.dieId === chip.die_id);
      if (zoom === 1.08) assert.equal(boxes.length, chip.instances.length);
      assert.ok(boxes.length > 0);
      assert.ok(boxes.every(b => b.minX >= 0 && b.maxX <= width - raceLabelWidth &&
        b.minY >= top && b.maxY <= top + height / 2));
    }
  }
  const wide = Silicon3DEngine.drawWafer3D(createRecordingCanvasMock(460, 228),
    { ...race, raceLabelHeight: 60 });
  assert.equal(wide.screenCellBoxes.length, leftDie.instances.length + rightDie.instances.length);
  for (const box of wide.screenCellBoxes) {
    assert.ok(box.maxY <= 168);
    assert.ok(box.dieId === leftDie.die_id ? box.maxX <= 230 : box.minX >= 230);
  }
  assert.ok(Silicon3DEngine.formatDieLiveOutputBadge(leftDie.die_id, { outputs: {} }, true).includes('SEALED'));
});
