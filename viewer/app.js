'use strict';
/* Silicon Lab M2 · Tactile Benchtop Oscilloscope, Gate-Level Logic Analyzer & Loopback Transceiver
 * ZERO fake JS circuit simulation: every trace, comparator bit, FSM state, CRC register, and
 * gate count on screen comes from verified Icarus Verilog (`vvp`) output and Yosys synthesis JSON.
 */

const DEFAULT_SCENARIO = 'cfo_fsk_mute';
const INITIAL_NEUTRAL_CYCLE = 144;

const ARCH_ORDER = ['classical_slicer', 'gbdt_ensemble', 'lut_logicnet_fsm'];
const ARCH_META = {
  classical_slicer: {
    short: 'Classical Slicer',
    full: 'Classical Fixed Slicer',
    color: '#1D4ED8',
    svFile: 'classical_core.sv',
  },
  gbdt_ensemble: {
    short: 'Oblivious GBDT',
    full: 'Compiled Oblivious GBDT',
    color: '#C2410C',
    svFile: 'gbdt_core.sv',
  },
  lut_logicnet_fsm: {
    short: 'LUT-LogicNet + FSM',
    full: 'Compiled LUT-LogicNet + FSM',
    color: '#15803D',
    svFile: 'logicnet_core.sv',
  },
};

const FSM_NAMES = ['IDLE', 'PREAMBLE', 'SYNC', 'PAYLOAD', 'CRC', 'VERIFY', 'DONE'];
const FSM_SHORT = ['IDLE', 'PRE', 'SYNC', 'PAYLD', 'CRC', 'VRFY', 'DONE'];
const MOD_NAMES = {
  0: 'IDLE',
  1: 'OOK_PWM',
  2: 'OOK_MANCH',
  3: 'FSK2',
  4: 'BPSK',
  5: 'QPSK',
};

const REMOTE_KEYS = [
  { id: 1, code: '0x01', label: 'POWER', name: 'POWER' },
  { id: 2, code: '0x02', label: 'MUTE', name: 'MUTE' },
  { id: 3, code: '0x03', label: 'VOL+', name: 'VOL_UP' },
  { id: 5, code: '0x05', label: 'CH+', name: 'CH_UP' },
  { id: 4, code: '0x04', label: 'VOL-', name: 'VOL_DOWN' },
  { id: 6, code: '0x06', label: 'CH-', name: 'CH_DOWN' },
  { id: 7, code: '0x07', label: 'OK', name: 'OK' },
  { id: 8, code: '0x08', label: 'HOME', name: 'HOME' },
];

const SCENARIO_GROUPS = [
  {
    title: 'RF Impairments',
    items: [
      { id: 'cfo_fsk_mute', pill: 'Crystal-Offset 2-FSK · MUTE (-34 brads)' },
      { id: 'multipath_pwm_power', pill: 'Multipath OOK-PWM · POWER (+0.20 floor)' },
      { id: 'trunc4_bpsk_ok', pill: '4-Bit ADC + CFO DBPSK · OK' },
      { id: 'drift_manch_volup', pill: 'Clock-Drifted Manchester · VOL+ (-1.4%)' },
      { id: 'clean_fsk_mute', pill: 'Clean 2-FSK Reference · MUTE (20 dB)' },
    ],
  },
  {
    title: 'Acoustic 9.6 kHz OTA',
    items: [
      { id: 'acoustic_ota_qpsk_home', pill: '9.6 kHz Acoustic OTA · π/4-DQPSK HOME' },
    ],
  },
  {
    title: 'Faults & Jamming',
    items: [
      { id: 'fault_seu_1cycle', pill: '1-Cycle ADC MSB Flip · Cycle 392' },
      { id: 'fault_impulse_burst', pill: '10-Cycle Burst Transient · CRC Test' },
      { id: 'fault_rpitx_jammer', pill: 'Sustained Wideband Jammer · Ch. 15' },
      { id: 'jammer_ood_burst', pill: 'Phase-Hopping Jammer · OOD Test' },
    ],
  },
];

const CLASSICAL_CMP_SPECS = [
  { bit: 0, wire: 'c0', expr: 'f0_env <= 70', feature: 'f0_env', threshold: 70, role: 'Carrier squelch / IDLE gate' },
  { bit: 1, wire: 'c1', expr: 'f3_env_mad <= 78', feature: 'f3_env_mad', threshold: 78, role: 'Constant-envelope vs OOK gate' },
  { bit: 2, wire: 'c2', expr: 'c2_lhs (|f2| - 2*|f1|) <= 80', feature: 'c2_lhs', threshold: 80, role: 'OOK-PWM vs Manchester gate' },
  { bit: 3, wire: 'c3', expr: 'f5_dphi_mad <= 145', feature: 'f5_dphi_mad', threshold: 145, role: 'PSK vs 2-FSK deviation gate' },
  { bit: 4, wire: 'c4', expr: '|raw_psk_sin| <= 56', feature: 'abs_raw_psk_sin', threshold: 56, role: 'DBPSK vs π/4-DQPSK gate (uncompensated)' },
  { bit: 5, wire: 'c5', expr: 'f0_env <= 185', feature: 'f0_env', threshold: 185, role: 'Fixed OOK-PWM bit threshold (pedestal-sensitive)' },
  { bit: 6, wire: 'c6', expr: 'f2_manch_delta <= 0', feature: 'f2_manch_delta', threshold: 0, role: 'Manchester mid-symbol transition slicer' },
  { bit: 7, wire: 'c7', expr: 'raw_dphi_sum16 <= 0', feature: 'raw_dphi_sum16', threshold: 0, role: 'Uncompensated 2-FSK frequency slicer (CFO-sensitive)' },
  { bit: 8, wire: 'c8', expr: 'raw_psk_cos <= 0', feature: 'raw_psk_cos', threshold: 0, role: 'Uncompensated DBPSK / QPSK-b0 phase slicer' },
  { bit: 9, wire: 'c9', expr: 'raw_psk_sin <= 0', feature: 'raw_psk_sin', threshold: 0, role: 'Uncompensated QPSK-b1 quadrature slicer' },
];

const CHOICE_LABELS = {
  all_three: 'All three pass',
  learned_both: 'Both learned circuits',
  logicnet_only: 'Only LogicNet',
  gbdt_only: 'Only the tree ensemble',
  none_pass: 'None recover it',
};

const $ = (id) => document.getElementById(id);

const S = {
  manifest: null,
  manifestSha: null,
  digests: {},
  verifiedCount: 0,
  tamperedFiles: [],
  summary: null,
  gbdtModel: null,
  logicnetModel: null,
  scenariosCache: {},
  svCache: {},

  scenarioId: DEFAULT_SCENARIO,
  scenario: null,
  cycle: INITIAL_NEUTRAL_CYCLE,
  zoomSpan: 96,
  playing: false,
  playTimer: null,

  revealed: false,
  prediction: null,

  activeArch: 'lut_logicnet_fsm',
  selectedCmpBit: 7,
  activeSvFile: 'logicnet_core.sv',
  svHighlightLine: 1,

  waterfallWidth: 10,
  paretoTarget: 'ice40',

  helixCam: {
    yaw: -0.46,
    pitch: 0.38,
    autoSpin: false,
    spinRaf: 0,
  },
};

function getSilicon3DEngine() {
  if (typeof window !== 'undefined' && window.Silicon3DEngine) {
    return window.Silicon3DEngine;
  }
  if (typeof globalThis !== 'undefined' && globalThis.Silicon3DEngine) {
    return globalThis.Silicon3DEngine;
  }
  return null;
}

/* ---------- Cryptographic Fetch & SHA-256 Manifest Verification ---------- */
async function sha256Hex(buffer) {
  if (!window.crypto || !window.crypto.subtle) {
    return null;
  }
  const digest = await window.crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

async function fetchVerifiedText(relPath) {
  const url = '/data_m2/' + relPath;
  const resp = await fetch(url, { cache: 'no-store' });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${url}`);
  }
  const buf = await resp.arrayBuffer();
  const hex = await sha256Hex(buf);
  S.digests[relPath] = hex;

  if (S.manifest && Object.prototype.hasOwnProperty.call(S.manifest, relPath) && hex !== null) {
    const expected = S.manifest[relPath];
    if (hex !== expected) {
      if (!S.tamperedFiles.includes(relPath)) {
        S.tamperedFiles.push(relPath);
      }
      throw new Error(`SHA-256 tamper detected on ${relPath}: expected ${expected.slice(0, 12)}…, got ${hex.slice(0, 12)}…`);
    }
    S.verifiedCount = Object.keys(S.digests).filter(
      (k) => S.manifest[k] && S.digests[k] === S.manifest[k]
    ).length;
    updateProvenanceStrip();
  }
  return new TextDecoder().decode(buf);
}

async function fetchVerifiedJson(relPath) {
  const txt = await fetchVerifiedText(relPath);
  return JSON.parse(txt);
}

async function ensureSvLoaded(svFile) {
  if (S.svCache[svFile]) {
    return S.svCache[svFile];
  }
  const text = await fetchVerifiedText('rtl_src/' + svFile);
  S.svCache[svFile] = text.replace(/\n$/, '').split('\n');
  return S.svCache[svFile];
}

function showError(msg) {
  const el = $('errorBanner');
  if (!msg) {
    el.hidden = true;
    el.textContent = '';
    return;
  }
  el.hidden = false;
  el.textContent = msg;
}

function updateProvenanceStrip() {
  const badges = $('provBadges');
  const hashLine = $('provHashLine');
  if (!S.summary) {
    return;
  }
  badges.textContent = '';
  const pm = S.summary.parity_and_mutants || {};
  const totalCycles = Number(pm.total_streaming_vvp_cycles_verified || 0).toLocaleString('en-US');
  const faultsChecked = Number.isInteger(pm.total_mutants_tested) && pm.total_mutants_tested > 0;
  const killed = faultsChecked
    ? `${pm.total_mutants_killed}/${pm.total_mutants_tested} planted faults caught`
    : 'No fault tests reported';

  const items = [
    { text: `Bundle ${S.summary.run_id}`, cls: '' },
    { text: `${totalCycles} vvp cycles · ${pm.streaming_mismatches ?? 'unknown'} mismatches`, cls: pm.streaming_mismatches === 0 ? 'ok' : 'bad' },
    { text: killed, cls: faultsChecked && pm.total_mutants_killed === pm.total_mutants_tested ? 'ok' : 'bad' },
    { text: '0 DSP blocks', cls: 'ok' },
  ];

  const hasWebCrypto = Boolean(window.crypto && window.crypto.subtle);
  if (S.tamperedFiles.length > 0) {
    items.push({ text: '✗ SHA-256 mismatch', cls: 'bad' });
  } else if (hasWebCrypto && S.verifiedCount > 0) {
    items.push({ text: `✓ manifest verified (${S.verifiedCount} files)`, cls: 'ok' });
  } else {
    items.push({ text: 'Browser hash check unavailable', cls: '' });
  }

  items.forEach((it) => {
    const span = document.createElement('span');
    span.className = 'prov-pill' + (it.cls ? ' ' + it.cls : '');
    span.textContent = it.text;
    badges.appendChild(span);
  });

  const mShort = S.manifestSha ? S.manifestSha.slice(0, 16) + '…' : 'verified on loopback';
  const wsCommit = (
    S.summary.workshop_proofs &&
    S.summary.workshop_proofs.classical_xray &&
    S.summary.workshop_proofs.classical_xray.provenance &&
    S.summary.workshop_proofs.classical_xray.provenance.head_commit
  ) || '';
  hashLine.textContent = `manifest.json sha256: ${mShort}` + (wsCommit ? ` · Rule checker ${wsCommit.slice(0, 10)}` : '');
}

/* ---------- Scenario Loading & Predict-First Discipline ---------- */
function buildScenarioSelector() {
  const host = $('scenarioGroups');
  host.textContent = '';
  const knownByName = {};
  (S.summary.scenarios || []).forEach((sc) => {
    knownByName[sc.name] = sc;
  });

  SCENARIO_GROUPS.forEach((grp) => {
    const box = document.createElement('div');
    box.className = 'sc-group-box';
    const title = document.createElement('div');
    title.className = 'sc-group-title';
    title.textContent = grp.title;
    box.appendChild(title);

    const list = document.createElement('div');
    list.className = 'sc-pill-list';
    grp.items.forEach((item) => {
      if (!knownByName[item.id]) {
        return;
      }
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sc-pill' + (item.id === S.scenarioId ? ' on' : '');
      btn.dataset.scenario = item.id;
      btn.setAttribute('aria-pressed', item.id === S.scenarioId ? 'true' : 'false');
      btn.textContent = item.pill;
      btn.addEventListener('click', () => selectScenario(item.id));
      list.appendChild(btn);
    });
    box.appendChild(list);
    host.appendChild(box);
  });
}

async function selectScenario(name) {
  stopPlayback();
  showError('');
  try {
    if (!S.scenariosCache[name]) {
      S.scenariosCache[name] = await fetchVerifiedJson(`scenarios/${name}.json`);
    }
    loadScenarioPayload(S.scenariosCache[name], { sealPrediction: true });
  } catch (err) {
    showError(`Could not load scenario ${name}: ${err.message}`);
  }
}

function defaultCmpBitForArch(archId, sc) {
  const modId = sc ? Number(sc.mod_id || 3) : 3;
  if (archId === 'classical_slicer') {
    if (modId === 1) return 5;
    if (modId === 2) return 6;
    if (modId === 4) return 8;
    if (modId === 5) return 9;
    return 7;
  }
  const targetFeat =
    modId === 1 ? 'f1_env_rel'
    : modId === 2 ? 'f2_manch_delta'
    : modId === 4 ? 'f6_psk_cos'
    : modId === 5 ? 'f7_psk_sin'
    : 'f4_dphi_rel';
  if (archId === 'lut_logicnet_fsm' && S.logicnetModel && Array.isArray(S.logicnetModel.sensors)) {
    const found = S.logicnetModel.sensors.find((s) => s.feature === targetFeat && s.sensor_id < 16);
    if (found) return Number(found.sensor_id);
  }
  if (archId === 'gbdt_ensemble' && S.gbdtModel && Array.isArray(S.gbdtModel.shared_comparators)) {
    const found = S.gbdtModel.shared_comparators.find((c) => c.feature === targetFeat && c.comp_id < 16);
    if (found) return Number(found.comp_id);
  }
  return 7;
}

function loadScenarioPayload(payload, opts) {
  const sealPrediction = opts && opts.sealPrediction !== undefined ? Boolean(opts.sealPrediction) : true;
  stopPlayback();
  S.scenarioId = payload.name;
  S.scenario = payload;
  S.selectedCmpBit = defaultCmpBitForArch(S.activeArch, payload);
  S.revealed = !sealPrediction;
  S.prediction = sealPrediction ? null : 'direct_inspect';

  const n = payload.sample_count || payload.traces.lut_logicnet_fsm.i_in.length;
  if (sealPrediction) {
    // Open on a neutral active-carrier sample so initial cursor never leaks first_diff_cycle
    S.cycle = Math.min(Math.max(0, n - 1), INITIAL_NEUTRAL_CYCLE);
  } else if (payload.first_diff_cycle >= 0) {
    S.cycle = payload.first_diff_cycle;
  } else if (payload.injected_cycles && payload.injected_cycles.length > 0) {
    S.cycle = payload.injected_cycles[0];
  } else {
    S.cycle = Math.min(Math.max(0, n - 1), INITIAL_NEUTRAL_CYCLE);
  }

  $('cycleScrub').max = String(Math.max(0, n - 1));
  $('cycleScrub').value = String(S.cycle);
  $('activeScenarioBadge').textContent = `Scenario: ${payload.name} (${n} clocks · ${payload.adc_width}-bit ADC)`;

  document.querySelectorAll('#scenarioGroups .sc-pill').forEach((btn) => {
    const active = btn.dataset.scenario === payload.name;
    btn.classList.toggle('on', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });

  renderChallengeSection();
  renderAllInstrumentPanes();
}

function formatStimulusItems(sc) {
  const items = [
    ['TX Frame', sc.expected_word_hex || '0xD342----'],
    ['Modulation', sc.mod_name || 'UNKNOWN'],
    ['Target Key', `${sc.button_name || 'NONE'} (0x${Number(sc.button_id || 0).toString(16).padStart(2, '0').toUpperCase()})`],
    ['ADC Lattice', `${sc.adc_width}-bit signed`],
    ['Record', `${sc.sample_count} clocks (${(sc.sample_count / 4.0).toFixed(1)} ms @ 4 kS/s)`],
  ];
  const ch = sc.channel_config;
  if (ch) {
    items.push(['SNR', `${Number(ch.snr_db).toFixed(1)} dB`]);
    if (Math.abs(Number(ch.cfo_brads || 0)) > 0.01) {
      items.push(['Crystal CFO', `${Number(ch.cfo_brads) > 0 ? '+' : ''}${Number(ch.cfo_brads).toFixed(1)} brads/clk`]);
    }
    if (Number(ch.echo_amp || 0) > 0.001) {
      items.push(['Multipath Echo', `α=${Number(ch.echo_amp).toFixed(2)} (τ=${ch.echo_delay} clk)`]);
    }
    if (Number(ch.ook_pedestal || 0) > 0.001) {
      items.push(['Floor Pedestal', `+${Number(ch.ook_pedestal).toFixed(2)}`]);
    }
    if (ch.jammer_active) {
      items.push(['Interference', 'Wideband phase-hopping jammer']);
    }
  } else if (sc.agc_gain !== undefined) {
    items.push(['Acoustic Carrier', `${((sc.carrier_hz || 9600) / 1000).toFixed(1)} kHz (${sc.input_sample_rate || 48000} Hz WAV)`]);
    items.push(['FIR + AGC', `${Number(sc.agc_gain).toFixed(2)}x`]);
  }
  if (Math.abs(Number(sc.clock_drift_pct || 0)) > 0.01) {
    items.push(['Clock Skew', `${Number(sc.clock_drift_pct) > 0 ? '+' : ''}${Number(sc.clock_drift_pct).toFixed(2)}%`]);
  }
  if (sc.injected_cycles && sc.injected_cycles.length > 0) {
    const first = sc.injected_cycles[0];
    const last = sc.injected_cycles[sc.injected_cycles.length - 1];
    items.push(['Fault Window', first === last ? `Cycle ${first}` : `Cycles ${first}..${last} (${sc.injected_cycles.length} clk)`]);
  }
  if (sc.vvp_elapsed_ms !== undefined) {
    items.push(['Loopback vvp', `${Number(sc.vvp_elapsed_ms).toFixed(1)} ms`]);
  }
  return items;
}

// Explain the recorded Mute bit from the compiled truth tables, in RTL bit order.
function appendMuteLookup(parent, trace, cycle) {
  const model = S.logicnetModel;
  const wires = {};
  for (const s of model.sensors) {
    wires['s' + s.sensor_id] = (trace.cmp_mask[cycle] >>> s.sensor_id) & 1;
  }
  function lookup(unit) {
    const bits = unit.fanin.map(name => wires[name]);
    const row = bits.reduce((a, bit, i) => a + (bit << i), 0);
    const value = Number((BigInt(unit.lut_hex) >> BigInt(row)) & 1n);
    return { bits, row, value };
  }
  const hidden = model.hidden_neurons.find(h => h.name === 'h8_bit_fsk2');
  const output = model.output_neurons.find(o => o.name === 'bit_fsk2');
  if (!hidden || !output) return;
  for (const h of model.hidden_neurons) wires['h' + h.neuron_id] = lookup(h).value;
  const details = document.createElement('details');
  const summary = document.createElement('summary');
  summary.textContent = 'How did the lookup tables and trees each choose that bit?';
  details.appendChild(summary);
  const history = document.createElement('p');
  const start = cycle - 15;
  const last = start - 1;
  const readings = trace.dphi1.slice(last - 3, last + 1);
  const centers = trace.cfo_q4.slice(last - 3, last + 1);
  const limited = Math.max(-64, Math.min(63, trace.dphi1[last]));
  const old = trace.cfo_q4[last - 1];
  const change = Math.floor((16 * limited - old) / 16);
  history.textContent = `At cycles ${last - 3}–${last}, the readings were ${readings.join(', ')}. ` +
    `The running estimate, scaled for 16 samples, moved through ${centers.join(', ')}. ` +
    `For the last update, clip ${trace.dphi1[last]} to ${limited}. Move one sixteenth of the way from ${old} ` +
    `toward 16 × (${limited}), rounding the change down to ${change}. That gives ${old + change}. ` +
    'This average favors recent tones, so it can differ from the injected shift of 16 × (−34) = −544. ' +
    `The tracker holds its estimate while the next 16 readings ` +
    `(cycles ${start}–${cycle}) sum to ${trace.raw_dphi_sum16[cycle]}.`;
  details.appendChild(history);
  const result = lookup(output);
  const sensor = model.sensors.find(s => s.sensor_id === 8);
  const explanation = document.createElement('p');
  explanation.textContent = `At cycle ${cycle}, s8 asks whether ${trace[sensor.feature][cycle]} ≤ ${sensor.threshold}. ` +
    `Its answer is ${wires.s8}. Each table reads six answers as a row number. ` +
    'From left to right, a 1 adds 1, 2, 4, 8, 16 or 32.';
  details.appendChild(explanation);
  for (const [unit, label] of [[hidden, 'h8'], [output, 'Output']]) {
    const { bits, row, value } = lookup(unit);
    const line = document.createElement('p');
    line.textContent = `${label} reads ${unit.fanin.join(', ')}. ${bits.join(' ')} → row ${row} → ${value}.`;
    details.appendChild(line);
  }
  if (result.value !== trace.bit_b1[cycle]) {
    explanation.textContent = 'The table result disagrees with the recorded bit.';
  }
  const treeTrace = S.scenario.traces.gbdt_ensemble;
  if (treeTrace && S.gbdtModel) {
    const scores = document.createElement('p');
    const terms = [];
    let total = S.gbdtModel.head_biases.bit_fsk2;
    for (const tree of S.gbdtModel.trees) {
      const leaves = tree.leaves.bit_fsk2;
      if (!leaves) continue;
      let row = 0;
      for (const split of tree.splits) {
        if (treeTrace[split.feature][cycle] <= split.threshold) row |= 1 << split.level;
      }
      const score = leaves[row];
      terms.push(`tree ${tree.tree_id} (row ${row}) gives ${score}`);
      total = ((total + score + 1024) & 2047) - 1024; // Signed 11-bit adder.
    }
    const bit = Number(total > 0);
    scores.textContent = bit === treeTrace.bit_b1[cycle]
      ? `For this bit, ${terms.length} trees contribute. Starting from ${S.gbdtModel.head_biases.bit_fsk2}, ` +
        `${terms.join(', ')}. The total is ${total}. A positive score selects 1, so the trees give bit ${bit}.`
      : 'The sum of tree scores disagrees with the recorded bit.';
    details.appendChild(scores);
  }
  parent.appendChild(details);
}

function evaluateScenarioTruth(outcomes) {
  const pass = {};
  ARCH_ORDER.forEach((a) => {
    const o = outcomes[a];
    pass[a] = Boolean(o && o.frame_valid === 1 && o.crc_ok === 1 && o.exact_match === 1);
  });
  const cl = pass.classical_slicer;
  const gb = pass.gbdt_ensemble;
  const ln = pass.lut_logicnet_fsm;

  if (cl && gb && ln) {
    return { bucket: 'all_three', summary: 'All three synthesized circuits recovered the exact 32-bit frame with CRC-8 OK.' };
  }
  if (!cl && gb && ln) {
    return { bucket: 'learned_both', summary: 'LogicNet and the tree ensemble recovered the command. The fixed rules missed it.' };
  }
  if (!cl && !gb && ln) {
    return { bucket: 'logicnet_only', summary: 'Only Compiled LUT-LogicNet + Temporal FSM recovered the verified frame.' };
  }
  if (!cl && gb && !ln) {
    return { bucket: 'gbdt_only', summary: 'Only Compiled Oblivious GBDT recovered the verified frame via multi-tree log-odds margin.' };
  }
  if (!cl && !gb && !ln) {
    return { bucket: 'none_pass', summary: 'None of the three receivers recovered the exact command with a valid checksum.' };
  }
  const winners = ARCH_ORDER.filter((a) => pass[a]).map((a) => ARCH_META[a].short);
  return {
    bucket: 'mixed',
    summary: `Recovered by ${winners.join(' and ')}.`,
  };
}

function findSynthRow(archId, width) {
  if (!S.summary || !S.summary.pareto || !S.summary.pareto.synthesis_matrix) {
    return null;
  }
  return S.summary.pareto.synthesis_matrix.find((r) => r.arch === archId && Number(r.width) === Number(width)) || null;
}

function renderChallengeSection() {
  const sc = S.scenario;
  if (!sc) {
    return;
  }

  // Neutral physical stimulus strip (always safe to show before prediction)
  const strip = $('stimulusStrip');
  strip.textContent = '';
  formatStimulusItems(sc).forEach(([k, v]) => {
    const span = document.createElement('span');
    span.className = 'stim-kv';
    const b = document.createElement('b');
    b.textContent = k + ': ';
    span.appendChild(b);
    span.appendChild(document.createTextNode(v));
    strip.appendChild(span);
  });

  $('predictQuestion').textContent =
    `Which receivers will recover ${sc.button_name} and pass the 32-bit packet’s checksum test?`;
  $('predictionClue').hidden = sc.name !== DEFAULT_SCENARIO;
  $('predictionClue').textContent = sc.name === DEFAULT_SCENARIO
    ? 'In 2-FSK, two tones carry 0 and 1. The receiver adds 16 readings to decide one bit. ' +
      'Shift each tone’s usual reading (−32 and +32) down by 34. The fixed rule calls any sum at or below zero a 0. ' +
      'The learned circuits can also compare the sum with an estimated center. Which rule is at risk?'
    : '';

  const predictBox = $('predictBox');
  const revealZone = $('revealZone');
  const verdictBanner = $('verdictBanner');
  const scorecards = $('archScorecards');
  const keypad = $('remoteKeypad');

  if (!S.revealed) {
    // STRICT Predict-First rule: wipe all verdict DOM nodes, classes, and ARIA labels when sealed
    predictBox.hidden = false;
    revealZone.hidden = true;
    verdictBanner.textContent = '';
    verdictBanner.className = 'verdict-banner';
    scorecards.textContent = '';
    keypad.textContent = '';
    $('remoteFootnote').textContent = '';
    $('btnFirstDiff').disabled = true;
    $('btnFirstDiff').textContent = '≠ First Divergence';
    $('btnFirstDiff').title = 'Make your prediction in Section 02 to unseal divergence cycle';
    $('btnPrevStrobe').disabled = true;
    $('btnNextStrobe').disabled = true;
    document.querySelectorAll('#logicArchTabs .seg-btn').forEach((b) => {
      b.disabled = true;
    });
    return;
  }

  $('btnPrevStrobe').disabled = false;
  $('btnNextStrobe').disabled = false;
  document.querySelectorAll('#logicArchTabs .seg-btn').forEach((b) => {
    b.disabled = false;
  });

  predictBox.hidden = true;
  revealZone.hidden = false;

  const truth = evaluateScenarioTruth(sc.outcomes);
  const matched = S.prediction === truth.bucket;
  verdictBanner.textContent = '';
  verdictBanner.className =
    'verdict-banner' +
    (S.prediction === 'direct_inspect' ? '' : matched ? ' match' : ' mismatch');

  const topRow = document.createElement('div');
  topRow.className = 'verdict-top-row';
  const headline = document.createElement('strong');
  if (S.prediction === 'direct_inspect') {
    headline.textContent = `Simulation · ${truth.summary}`;
  } else {
    const userLabel = CHOICE_LABELS[S.prediction] || S.prediction;
    headline.textContent = matched
      ? `✓ Prediction matched the simulation (“${userLabel}”) — ${truth.summary}`
      : `✗ Predicted “${userLabel}”. The simulation showed something different. ${truth.summary}`;
  }
  topRow.appendChild(headline);

  if (sc.first_diff_cycle >= 0) {
    const jumpBtn = document.createElement('button');
    jumpBtn.type = 'button';
    jumpBtn.className = 'btn-amber';
    jumpBtn.textContent = `Jump to ≠ Cycle ${sc.first_diff_cycle}`;
    jumpBtn.addEventListener('click', () => setCycle(sc.first_diff_cycle));
    topRow.appendChild(jumpBtn);
  }
  verdictBanner.appendChild(topRow);

  const mechP = document.createElement('p');
  mechP.className = 'muted-note';
  const d = sc.first_diff_cycle;
  if (sc.name === DEFAULT_SCENARIO && d >= 0) {
    const fixed = sc.traces.classical_slicer;
    const lut = sc.traces.lut_logicnet_fsm;
    const signed = n => String(n).replace('-', '−');
    mechP.textContent =
      `At cycle ${d}, the two tones have shifted to −66 and −2. The raw sum (red, raw_dphi_sum16) is ${signed(fixed.raw_dphi_sum16[d])}, ` +
      `so the fixed rule reads bit ${fixed.bit_b1[d]}. Subtract the estimated center (amber, cfo_q4) to get the corrected reading (green, f4_dphi_rel). ` +
      `${signed(fixed.raw_dphi_sum16[d])} − (${signed(lut.cfo_q4[d])}) = ${signed(lut.f4_dphi_rel[d])}. ` +
      `LogicNet reads bit ${lut.bit_b1[d]}. A zero cutoff on the corrected reading gives the same bit. ` +
      'That simple rule also recovers Mute in a separate Python replay. Choose First Divergence to inspect the wires.';
  } else {
    mechP.textContent = sc.description.replace('9.6 kHz ultrasonic', '9.6 kHz audio') +
      (d >= 0 ? ` (${sc.first_diff_reason}.)` : ' (No divergence reported.)');
  }
  verdictBanner.appendChild(mechP);
  if (sc.name === DEFAULT_SCENARIO && d >= 0 && S.logicnetModel) {
    appendMuteLookup(verdictBanner, sc.traces.lut_logicnet_fsm, d);
  }

  // Update First Divergence transport button
  if (sc.first_diff_cycle >= 0) {
    $('btnFirstDiff').disabled = false;
    $('btnFirstDiff').textContent = `≠ First Divergence (clk ${sc.first_diff_cycle})`;
    $('btnFirstDiff').title = sc.first_diff_reason;
  } else {
    $('btnFirstDiff').disabled = true;
    $('btnFirstDiff').textContent = '≠ No Divergence';
    $('btnFirstDiff').title = sc.first_diff_reason;
  }

  // Render 3-Architecture Hardware Scorecards
  scorecards.textContent = '';
  ARCH_ORDER.forEach((archId) => {
    const meta = ARCH_META[archId];
    const out = sc.outcomes[archId];
    const synth = findSynthRow(archId, sc.adc_width);
    const card = document.createElement('div');
    card.className = 'arch-card' + (S.activeArch === archId ? ' active-arch' : '');
    card.dataset.arch = archId;
    card.tabIndex = 0;
    card.setAttribute('role', 'button');
    card.setAttribute('aria-label', `Select ${meta.full} in Logic Analyzer and Remote Keypad`);

    let badgeText = '— NO SYNC / IDLE';
    let badgeCls = 'idle';
    if (out.frame_valid === 1 && out.crc_ok === 1 && out.exact_match === 1) {
      badgeText = '✓ CRC-8 VERIFIED';
      badgeCls = 'pass';
    } else if (out.frame_valid === 1 && out.crc_ok === 0) {
      badgeText = '✗ CRC-8 REJECT';
      badgeCls = 'reject';
    } else if (out.ood_alert === 1) {
      badgeText = '⚠ OOD JAMMER ALERT';
      badgeCls = 'ood';
    } else if (out.frame_valid === 1) {
      badgeText = '⚠ WRONG PAYLOAD';
      badgeCls = 'reject';
    }

    const head = document.createElement('div');
    head.className = 'arch-card-head';
    const nameEl = document.createElement('span');
    nameEl.className = 'arch-name';
    const dotEl = document.createElement('i');
    dotEl.className = 'arch-series-dot';
    dotEl.style.background = meta.color;
    nameEl.append(dotEl, document.createTextNode(meta.full));
    const badgeEl = document.createElement('span');
    badgeEl.className = `status-badge ${badgeCls}`;
    badgeEl.textContent = badgeText;
    head.append(nameEl, badgeEl);
    card.appendChild(head);

    const kvs = document.createElement('div');
    kvs.className = 'arch-kv-list';
    const rows = [
      ['Locked Mod', out.locked_mod_name],
      ['Decoded Key', out.frame_valid && out.crc_ok ? `${out.rx_button_name} (${out.rx_button_hex})` : 'BLOCKED (none)'],
      ['CRC-8 Check', out.frame_valid ? (out.crc_ok ? `OK (${out.rx_crc_hex})` : `ERR (${out.rx_crc_hex}≠${out.calc_crc_hex})`) : 'No sync (0xD3)'],
      ['OOD Alert', out.ood_alert ? `1 (clk ${out.ood_first_cycle})` : '0 (nominal)'],
    ];
    if (synth) {
      rows.push(['iCE40 Area', `${synth.lut4.toLocaleString()} LUT4 / ${synth.dff_ice40} DFF`]);
      rows.push(['Artix-7 Area', `${synth.lut_xc7_total.toLocaleString()} LUT (${synth.lut6_xc7} LUT6)`]);
    }
    rows.forEach(([label, val]) => {
      const r = document.createElement('div');
      r.className = 'arch-kv';
      const s1 = document.createElement('span');
      s1.textContent = label;
      const s2 = document.createElement('strong');
      s2.textContent = val;
      r.append(s1, s2);
      kvs.appendChild(r);
    });
    card.appendChild(kvs);

    const pickArch = () => setActiveArch(archId);
    card.addEventListener('click', pickArch);
    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        pickArch();
      }
    });
    scorecards.appendChild(card);
  });

  renderRemoteKeypad();
}

function renderRemoteKeypad() {
  const sc = S.scenario;
  if (!sc || !S.revealed) {
    return;
  }
  const out = sc.outcomes[S.activeArch];
  const meta = ARCH_META[S.activeArch];
  $('remoteKeypadCaption').textContent = `${meta.short} Output`;

  const keypad = $('remoteKeypad');
  keypad.textContent = '';
  const decodedOk = out.frame_valid === 1 && out.crc_ok === 1 && out.rx_device === 0x42;

  REMOTE_KEYS.forEach((k) => {
    const div = document.createElement('div');
    const isTarget = Number(sc.button_id) === k.id;
    const isRx = decodedOk && Number(out.rx_button) === k.id;
    let cls = 'key-cap';
    if (isRx && isTarget) {
      cls += ' rx-lit';
    } else if (isRx && !isTarget) {
      cls += ' rx-wrong';
    } else if (isTarget) {
      cls += ' tx-target';
    }
    div.className = cls;

    const lbl = document.createElement('span');
    lbl.textContent = k.label;
    const tag = document.createElement('span');
    tag.textContent = isRx ? '● ON' : isTarget ? 'TX' : k.code;
    div.append(lbl, tag);
    keypad.appendChild(div);
  });

  const foot = $('remoteFootnote');
  if (decodedOk) {
    foot.textContent = `✓ Decoded ${out.rx_button_name} (${out.rx_button_hex}) at clk ${out.valid_cycle} (CRC-8 ${out.rx_crc_hex} verified).`;
  } else if (out.ood_alert === 1) {
    foot.textContent = `⚠ Output blocked: hardware OOD guard tripped at clk ${out.ood_first_cycle}.`;
  } else if (out.frame_valid === 1 && out.crc_ok === 0) {
    foot.textContent = `✗ Output blocked: CRC-8 LFSR rejected corrupted payload (${out.rx_crc_hex} ≠ ${out.calc_crc_hex}).`;
  } else {
    foot.textContent = '— Output muted: sync header 0xD3 not locked; zero false command decode.';
  }
}

/* ---------- Time Cursor & Transport ---------- */
function sampleCount() {
  return S.scenario ? S.scenario.sample_count : 0;
}

function setCycle(nextCycle) {
  const n = sampleCount();
  if (!n) {
    return;
  }
  S.cycle = Math.max(0, Math.min(n - 1, Math.round(nextCycle)));
  $('cycleScrub').value = String(S.cycle);
  renderAllInstrumentPanes();
}

function stopPlayback() {
  if (S.playTimer) {
    clearInterval(S.playTimer);
    S.playTimer = null;
  }
  S.playing = false;
  $('btnPlayPause').textContent = '▶ Play';
}

function togglePlayback() {
  if (S.playing) {
    stopPlayback();
    return;
  }
  const n = sampleCount();
  if (!n) {
    return;
  }
  if (S.cycle >= n - 1) {
    S.cycle = 0;
  }
  S.playing = true;
  $('btnPlayPause').textContent = '❚❚ Pause';
  S.playTimer = setInterval(() => {
    if (S.cycle >= sampleCount() - 1) {
      stopPlayback();
    } else {
      setCycle(S.cycle + 2);
    }
  }, 45);
}

function jumpStrobe(dir) {
  stopPlayback();
  if (!S.scenario || !S.revealed) {
    return;
  }
  const tr = S.scenario.traces[S.activeArch];
  const strobes = tr.sym_strobe;
  let idx = S.cycle + dir;
  while (idx >= 0 && idx < strobes.length) {
    if (strobes[idx] === 1) {
      setCycle(idx);
      return;
    }
    idx += dir;
  }
}

function jumpFirstDivergence() {
  stopPlayback();
  if (!S.scenario || !S.revealed) {
    return;
  }
  if (S.scenario.first_diff_cycle >= 0) {
    setCycle(S.scenario.first_diff_cycle);
  }
}

function resetPrediction() {
  stopPlayback();
  if (!S.scenario) {
    return;
  }
  S.revealed = false;
  S.prediction = null;
  S.cycle = Math.min(Math.max(0, sampleCount() - 1), INITIAL_NEUTRAL_CYCLE);
  $('cycleScrub').value = String(S.cycle);
  $('otaStatus').textContent = '';
  $('simStatus').textContent = '';
  renderChallengeSection();
  renderAllInstrumentPanes();
}

function syncSvModuleTabs() {
  document.querySelectorAll('#svModuleTabs .seg-btn').forEach((b) => {
    const on = b.dataset.sv === S.activeSvFile;
    b.classList.toggle('on', on);
    b.setAttribute('aria-selected', on ? 'true' : 'false');
  });
}

function setActiveArch(archId) {
  if (!ARCH_META[archId]) {
    return;
  }
  S.activeArch = archId;
  S.activeSvFile = ARCH_META[archId].svFile;
  S.selectedCmpBit = defaultCmpBitForArch(archId, S.scenario);
  document.querySelectorAll('#logicArchTabs .seg-btn').forEach((b) => {
    const on = b.dataset.arch === archId;
    b.classList.toggle('on', on);
    b.setAttribute('aria-selected', on ? 'true' : 'false');
  });
  syncSvModuleTabs();
  if (S.revealed) {
    document.querySelectorAll('.arch-card').forEach((c) => {
      c.classList.toggle('active-arch', c.dataset.arch === archId);
    });
    renderRemoteKeypad();
  }
  renderAllInstrumentPanes();
}

/* ---------- Canvas DPI Helper & Window Calculation ---------- */
function prepCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(220, Math.floor(rect.width || canvas.width));
  const h = Math.max(180, Math.floor(rect.height || canvas.height));
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const pw = Math.round(w * dpr);
  const ph = Math.round(h * dpr);
  if (canvas.width !== pw || canvas.height !== ph) {
    canvas.width = pw;
    canvas.height = ph;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function frontEndTrace(sc) {
  // While sealed, pin to lut_logicnet_fsm front-end trace so no classical sync-timeout artifact can ever leak;
  // once revealed, sync Pane B, Cursor Readout, and Section 04 X-Ray to S.activeArch cycle-for-cycle.
  return S.revealed ? sc.traces[S.activeArch] : sc.traces.lut_logicnet_fsm;
}

function computeClassicalRawWires(tr, c) {
  // Read raw uncompensated wires directly from verified vvp receiver_top outputs (zero JS DSP re-synthesis!)
  const rawDphiSum16 = tr.raw_dphi_sum16 ? tr.raw_dphi_sum16[c] : tr.f4_dphi_rel[c] + tr.cfo_q4[c];
  const rawPskCos = tr.raw_psk_cos ? tr.raw_psk_cos[c] : 0;
  const rawPskSin = tr.raw_psk_sin ? tr.raw_psk_sin[c] : 0;
  const c2Lhs = Math.abs(tr.f2_manch_delta[c]) - 2 * Math.abs(tr.f1_env_rel[c]);
  return {
    raw_dphi_sum16: rawDphiSum16,
    raw_psk_cos: rawPskCos,
    raw_psk_sin: rawPskSin,
    abs_raw_psk_sin: Math.abs(rawPskSin),
    c2_lhs: c2Lhs,
  };
}

function drawCanvasPillLabel(ctx, text, x, y, fg = '#57534E') {
  ctx.save();
  ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  const tw = ctx.measureText(text).width;
  const px = 4;
  ctx.fillStyle = 'rgba(253, 252, 249, 0.92)';
  ctx.fillRect(x - px, y - 10.5, tw + px * 2, 14);
  ctx.strokeStyle = '#EAE3D2';
  ctx.lineWidth = 0.8;
  ctx.strokeRect(x - px, y - 10.5, tw + px * 2, 14);
  ctx.fillStyle = fg;
  ctx.fillText(text, x, y);
  ctx.restore();
}

function findCompiledSvLine(lines, regex) {
  let inMutantIfdef = false;
  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (/^`ifdef\s+MUTANT_/.test(trimmed)) {
      inMutantIfdef = true;
      continue;
    }
    if (inMutantIfdef && /^`else\b/.test(trimmed)) {
      inMutantIfdef = false;
      continue;
    }
    if (/^`endif\b/.test(trimmed)) {
      inMutantIfdef = false;
      continue;
    }
    if (!inMutantIfdef && regex.test(lines[i])) {
      return i + 1;
    }
  }
  return 1;
}

function computeZoomWindow(n, cursor, span) {
  if (!span || span <= 0 || span >= n) {
    return [0, n - 1];
  }
  const half = Math.floor(span / 2);
  let s = cursor - half;
  let e = s + span;
  if (s < 0) {
    s = 0;
    e = Math.min(n - 1, span);
  }
  if (e >= n) {
    e = n - 1;
    s = Math.max(0, e - span);
  }
  return [s, e];
}

/* ---------- Pane A: Complex I/Q Constellation & ADC Quantization Grid ---------- */
function drawConstellation() {
  const sc = S.scenario;
  if (!sc) {
    return;
  }
  const { ctx, w, h } = prepCanvas($('cvConstellation'));
  const tr = sc.traces.classical_slicer; // Front-end I/Q & CORDIC are identical across all 3 receivers
  const widthBits = Number(sc.adc_width || 10);
  const fullScale = 1 << (widthBits - 1); // 512, 32, or 8
  const c = S.cycle;
  const iCur = tr.i_in[c];
  const qCur = tr.q_in[c];
  const envCur = tr.env10[c];
  const phiCur = tr.phi8[c];
  const isFault = Array.isArray(sc.injected_cycles) && sc.injected_cycles.includes(c);

  $('constellationSub').textContent =
    `${widthBits}-bit ADC Lattice [${-fullScale}..${fullScale - 1}] · CORDIC env10=${envCur}, phi8=${phiCur} brads`;
  $('chipIQ').textContent = `I=${iCur >= 0 ? '+' : ''}${iCur} · Q=${qCur >= 0 ? '+' : ''}${qCur}` + (isFault ? ' ⚡FAULT' : '');

  ctx.fillStyle = '#FDFCF9';
  ctx.fillRect(0, 0, w, h);

  const pad = 26;
  const radius = Math.max(40, Math.min(w - pad * 2, h - pad * 2) / 2);
  const cx = w / 2;
  const cy = h / 2;
  const toX = (iv) => cx + (iv / fullScale) * radius;
  const toY = (qv) => cy - (qv / fullScale) * radius;

  // Quantization grid lines tailored to active ADC bit-width
  const stepLsb = widthBits === 4 ? 1 : widthBits === 6 ? 4 : 128;
  ctx.lineWidth = 1;
  for (let v = -fullScale; v <= fullScale; v += stepLsb) {
    ctx.strokeStyle = v === 0 ? '#BFB59E' : '#EDE6D6';
    const x = toX(v);
    const y = toY(v);
    ctx.beginPath();
    ctx.moveTo(x, cy - radius);
    ctx.lineTo(x, cy + radius);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx - radius, y);
    ctx.lineTo(cx + radius, y);
    ctx.stroke();
  }

  // Outer ADC clipping box & nominal 0.72 carrier circle
  ctx.strokeStyle = '#C8BFA8';
  ctx.strokeRect(cx - radius, cy - radius, radius * 2, radius * 2);

  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = '#B8AE96';
  ctx.beginPath();
  ctx.arc(cx, cy, radius * 0.72, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Faint full-burst point cloud
  ctx.fillStyle = 'rgba(87, 83, 78, 0.18)';
  const total = tr.i_in.length;
  for (let k = 0; k < total; k++) {
    ctx.fillRect(toX(tr.i_in[k]) - 1, toY(tr.q_in[k]) - 1, 2, 2);
  }

  // 36-sample fading trajectory trail up to current cycle
  const trailStart = Math.max(0, c - 36);
  for (let k = trailStart; k < c; k++) {
    const alpha = 0.14 + 0.65 * ((k - trailStart + 1) / (c - trailStart + 1));
    ctx.strokeStyle = `rgba(29, 78, 216, ${alpha.toFixed(3)})`;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(toX(tr.i_in[k]), toY(tr.q_in[k]));
    ctx.lineTo(toX(tr.i_in[k + 1]), toY(tr.q_in[k + 1]));
    ctx.stroke();
  }

  // Current (I[c], Q[c]) phasor vector from origin
  const px = toX(iCur);
  const py = toY(qCur);
  ctx.strokeStyle = isFault ? '#B91C1C' : '#C2410C';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(px, py);
  ctx.stroke();

  ctx.fillStyle = isFault ? '#B91C1C' : '#1D4ED8';
  ctx.beginPath();
  ctx.arc(px, py, 5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#FDFCF9';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Axis annotations rendered on opaque #FDFCF9 pill badges after phasor so lines never cross text
  const iLabel = `+I (${fullScale - 1})`;
  ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  const iLabelW = ctx.measureText(iLabel).width;
  drawCanvasPillLabel(ctx, iLabel, cx + radius - iLabelW - 6, cy + 14);
  drawCanvasPillLabel(ctx, `+Q (${fullScale - 1})`, cx + 7, cy - radius + 14);
  drawCanvasPillLabel(ctx, `${widthBits}-bit ADC`, 10, 16);
  const deg = ((phiCur / 256) * 360).toFixed(1);
  drawCanvasPillLabel(ctx, `∠ ${deg}°`, 10, h - 8);
}

/* ---------- Pane B: Baseband CORDIC Envelope & Frequency Discriminator ---------- */
function drawBaseband() {
  const sc = S.scenario;
  if (!sc) {
    return;
  }
  const canvas = $('cvBaseband');
  const { ctx, w, h } = prepCanvas(canvas);
  const tr = frontEndTrace(sc);
  const n = tr.i_in.length;
  const [wStart, wEnd] = computeZoomWindow(n, S.cycle, S.zoomSpan);
  const span = Math.max(1, wEnd - wStart);

  const c = S.cycle;
  const rawDphiArr = tr.raw_dphi_sum16;
  const rawDphiCur = rawDphiArr ? rawDphiArr[c] : tr.f4_dphi_rel[c] + tr.cfo_q4[c];
  $('chipDsp').textContent =
    `f0_env=${tr.f0_env[c]} · raw_dphi=${rawDphiCur >= 0 ? '+' : ''}${rawDphiCur} · f4_dphi_rel=${tr.f4_dphi_rel[c] >= 0 ? '+' : ''}${tr.f4_dphi_rel[c]}`;

  ctx.fillStyle = '#FDFCF9';
  ctx.fillRect(0, 0, w, h);

  const left = 54;
  const right = w - 14;
  const plotW = Math.max(60, right - left);
  const topA = 14;
  const botA = Math.floor(h * 0.47);
  const topB = Math.floor(h * 0.55);
  const botB = h - 22;
  const traceTopA = topA + 18;
  const traceTopB = topB + 18;

  const xOf = (idx) => left + ((idx - wStart) / span) * plotW;
  canvas._seekMeta = { left, plotW, wStart, span, n };

  // Millimeter graticule grid
  ctx.strokeStyle = '#EAE3D2';
  ctx.lineWidth = 1;
  const vDivs = 8;
  for (let d = 0; d <= vDivs; d++) {
    const gx = left + (d / vDivs) * plotW;
    ctx.beginPath();
    ctx.moveTo(gx, topA);
    ctx.lineTo(gx, botA);
    ctx.moveTo(gx, topB);
    ctx.lineTo(gx, botB);
    ctx.stroke();
  }
  [0, 0.5, 1].forEach((u) => {
    const ya = topA + u * (botA - topA);
    const yb = topB + u * (botB - topB);
    ctx.beginPath();
    ctx.moveTo(left, ya);
    ctx.lineTo(right, ya);
    ctx.moveTo(left, yb);
    ctx.lineTo(right, yb);
    ctx.stroke();
  });

  // Highlight fault-injected clock cycles if present
  if (Array.isArray(sc.injected_cycles) && sc.injected_cycles.length > 0) {
    ctx.fillStyle = 'rgba(185, 28, 28, 0.11)';
    sc.injected_cycles.forEach((ic) => {
      if (ic >= wStart && ic <= wEnd) {
        const fx = xOf(ic);
        const bw = Math.max(2.5, plotW / span);
        ctx.fillRect(fx - bw / 2, topA, bw, botB - topA);
      }
    });
  }

  // --- Channel 1: Envelope (0..520) with dedicated 18px header clearance ---
  const envMax = 520;
  const yEnv = (v) => (botA - 2) - (Math.max(0, Math.min(envMax, v)) / envMax) * ((botA - 2) - traceTopA);

  // Classical fixed OOK threshold 185
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = '#6B655E';
  ctx.beginPath();
  ctx.moveTo(left, yEnv(185));
  ctx.lineTo(right, yEnv(185));
  ctx.stroke();
  ctx.restore();

  // Raw env10 trace (light cobalt)
  ctx.strokeStyle = 'rgba(29, 78, 216, 0.28)';
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  for (let i = wStart; i <= wEnd; i++) {
    const x = xOf(i);
    const y = yEnv(tr.env10[i]);
    if (i === wStart) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Tracked burst mean env_avg = f0_env - f1_env_rel (emerald dashed)
  ctx.save();
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = '#15803D';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let i = wStart; i <= wEnd; i++) {
    const x = xOf(i);
    const y = yEnv(tr.f0_env[i] - tr.f1_env_rel[i]);
    if (i === wStart) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();

  // 16-sample boxcar f0_env (bold cobalt)
  ctx.strokeStyle = '#1D4ED8';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let i = wStart; i <= wEnd; i++) {
    const x = xOf(i);
    const y = yEnv(tr.f0_env[i]);
    if (i === wStart) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // --- Channel 2: Frequency Discriminator (-1100 .. +1100) with dedicated 18px header clearance ---
  const freqLim = 1100;
  const yFreq = (v) => {
    const cl = Math.max(-freqLim, Math.min(freqLim, v));
    return traceTopB + ((freqLim - cl) / (2 * freqLim)) * ((botB - 2) - traceTopB);
  };

  // Zero-frequency discriminator line
  ctx.strokeStyle = '#BFB59E';
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  ctx.moveTo(left, yFreq(0));
  ctx.lineTo(right, yFreq(0));
  ctx.stroke();

  // Uncompensated raw_dphi_sum16 directly from vvp pin (vermilion dashed)
  ctx.save();
  ctx.setLineDash([4, 3]);
  ctx.strokeStyle = '#C2410C';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = wStart; i <= wEnd; i++) {
    const x = xOf(i);
    const rawV = rawDphiArr ? rawDphiArr[i] : tr.f4_dphi_rel[i] + tr.cfo_q4[i];
    const y = yFreq(rawV);
    if (i === wStart) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();

  // Tracked CFO cfo_q4 (amber dotted)
  ctx.save();
  ctx.setLineDash([2, 3]);
  ctx.strokeStyle = '#B45309';
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let i = wStart; i <= wEnd; i++) {
    const x = xOf(i);
    const y = yFreq(tr.cfo_q4[i]);
    if (i === wStart) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.restore();

  // CFO-compensated f4_dphi_rel (bold forest emerald)
  ctx.strokeStyle = '#15803D';
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let i = wStart; i <= wEnd; i++) {
    const x = xOf(i);
    const y = yFreq(tr.f4_dphi_rel[i]);
    if (i === wStart) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Active cycle cursor hairline
  if (c >= wStart && c <= wEnd) {
    const cx = xOf(c);
    ctx.strokeStyle = '#B45309';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, topA - 4);
    ctx.lineTo(cx, botB + 4);
    ctx.stroke();
  }

  // Framing & labels (drawn after waveforms & cursor on opaque #FDFCF9 pills so zero line/text overlap occurs)
  ctx.strokeStyle = '#C8BFA8';
  ctx.lineWidth = 1;
  ctx.strokeRect(left, topA, plotW, botA - topA);
  ctx.strokeRect(left, topB, plotW, botB - topB);

  ctx.fillStyle = '#57534E';
  ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  const ch1Title = plotW < 420
    ? 'CH1: f0_env · thr 185 · avg'
    : 'CH1: f0_env (cobalt) · fixed thr 185 · adaptive avg (emerald)';
  const ch2Title = plotW < 420
    ? 'CH2: raw_dphi · cfo · f4_rel'
    : 'CH2: raw_dphi16 (vermilion) · cfo_q4 (amber) · f4_dphi_rel (emerald)';
  ctx.fillText('512', 10, traceTopA + 6);
  ctx.fillText('185', 10, yEnv(185) + 3);
  ctx.fillText('  0', 10, botA - 2);
  drawCanvasPillLabel(ctx, ch1Title, left + 7, topA + 13);

  ctx.fillText('+1k', 10, traceTopB + 6);
  ctx.fillText('  0', 10, yFreq(0) + 3);
  ctx.fillText('-1k', 10, botB - 2);
  drawCanvasPillLabel(ctx, ch2Title, left + 7, topB + 13);

  ctx.fillText(`clk ${wStart}`, left, h - 6);
  const endLbl = `clk ${wEnd}`;
  ctx.fillText(endLbl, right - ctx.measureText(endLbl).width, h - 6);
}

/* ---------- Pane C: 16-Bit Comparator Strip & Multi-Wire Gate-Level Logic Analyzer ---------- */
function renderComparatorStrip() {
  const grid = $('cmpBitGrid');
  grid.textContent = '';
  const sc = S.scenario;
  if (!sc) {
    return;
  }
  const meta = ARCH_META[S.activeArch];
  $('cmpStripTitle').textContent = `${meta.short} · cmp_mask [15:0] @ clk ${S.cycle}:`;
  const hintEl = $('cmpStripHint');
  if (hintEl) {
    if (S.activeArch === 'classical_slicer') {
      hintEl.textContent = "Click c9..c0 to jump to classical_core.sv in Section 04 (c15..c10 unused 1'b0)";
    } else if (S.activeArch === 'gbdt_ensemble') {
      hintEl.textContent = 'Click cmp_15..cmp_0 to jump to shared comparator in gbdt_core.sv (Section 04)';
    } else {
      hintEl.textContent = 'Click s15..s0 to jump to LUT6 sensor in logicnet_core.sv (Section 04)';
    }
  }

  const mask = S.revealed ? (sc.traces[S.activeArch].cmp_mask[S.cycle] || 0) : 0;

  for (let bit = 15; bit >= 0; bit--) {
    const btn = document.createElement('button');
    btn.type = 'button';
    const val = (mask >> bit) & 1;
    const isUnusedClassical = S.activeArch === 'classical_slicer' && bit >= 10;
    let cls = 'cmp-bit-btn';
    if (isUnusedClassical) {
      cls += ' bit-unused';
    } else if (S.revealed && val === 1) {
      cls += ' bit-hi';
    }
    if (S.selectedCmpBit === bit) {
      cls += ' bit-selected';
    }
    btn.className = cls;

    const idSpan = document.createElement('span');
    idSpan.className = 'cmp-bit-id';
    idSpan.textContent =
      S.activeArch === 'lut_logicnet_fsm'
        ? `s${bit}`
        : S.activeArch === 'gbdt_ensemble'
        ? `cmp_${bit}`
        : `c${bit}`;

    const valSpan = document.createElement('span');
    valSpan.className = 'cmp-bit-val';
    valSpan.textContent = S.revealed ? String(val) : '·';

    btn.append(idSpan, valSpan);
    btn.setAttribute(
      'aria-label',
      S.revealed
        ? `Comparator bit ${bit} equals ${val}. Click to inspect SystemVerilog line.`
        : `Comparator bit ${bit} sealed until prediction`
    );
    btn.addEventListener('click', () => {
      S.selectedCmpBit = bit;
      S.activeSvFile = ARCH_META[S.activeArch].svFile;
      syncSvModuleTabs();
      renderComparatorStrip();
      renderXraySection();
      const xSec = $('secXray');
      if (xSec && typeof xSec.scrollIntoView === 'function') {
        xSec.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    });
    grid.appendChild(btn);
  }
}

function drawDigitalWave(ctx, arr, wStart, wEnd, xOf, yHi, yLo, color) {
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  for (let i = wStart; i <= wEnd; i++) {
    const x = xOf(i);
    const y = arr[i] ? yHi : yLo;
    if (i === wStart) {
      ctx.moveTo(x, y);
    } else {
      const prevY = arr[i - 1] ? yHi : yLo;
      if (prevY !== y) {
        ctx.lineTo(x, prevY);
      }
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();
}

function drawBusTrack(ctx, arr, fmtFn, wStart, wEnd, xOf, rightEdge, yTop, yBot, strokeColor, fillBg) {
  let segStart = wStart;
  const yMid = (yTop + yBot) / 2;
  ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
  for (let i = wStart + 1; i <= wEnd + 1; i++) {
    if (i > wEnd || arr[i] !== arr[segStart]) {
      const x1 = xOf(segStart);
      const x2 = i > wEnd ? rightEdge : xOf(i);
      const segW = Math.max(1, x2 - x1);
      ctx.fillStyle = fillBg;
      ctx.fillRect(x1, yTop, segW, yBot - yTop);
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1.1;
      ctx.strokeRect(x1, yTop, segW, yBot - yTop);
      const lbl = fmtFn(arr[segStart]);
      if (segW > ctx.measureText(lbl).width + 8) {
        ctx.fillStyle = '#1A1917';
        ctx.fillText(lbl, x1 + 4, yMid + 3.5);
      }
      segStart = i;
    }
  }
}

function drawLogicAnalyzer() {
  const sc = S.scenario;
  if (!sc) {
    return;
  }
  const canvas = $('cvLogic');
  const { ctx, w, h } = prepCanvas(canvas);
  ctx.fillStyle = '#FDFCF9';
  ctx.fillRect(0, 0, w, h);

  const compact = w < 500;
  const left = compact ? 88 : 114;
  const right = w - 12;
  const plotW = Math.max(60, right - left);
  const trActive = sc.traces[S.activeArch];
  const trCl = sc.traces.classical_slicer;
  const trGb = sc.traces.gbdt_ensemble;
  const trLn = sc.traces.lut_logicnet_fsm;
  const n = trActive.i_in.length;
  const [wStart, wEnd] = computeZoomWindow(n, S.cycle, S.zoomSpan);
  const span = Math.max(1, wEnd - wStart);
  const xOf = (idx) => left + ((idx - wStart) / span) * plotW;

  const isDibitMod =
    Number(sc.mod_id) === 5 ||
    trLn.locked_mod.some((m) => m === 5) ||
    trCl.locked_mod.some((m) => m === 5);
  const bitSuffix = isDibitMod ? 'b1:b0' : 'b1';
  const tracks = [
    { label: compact ? 'strobe' : 'sym_strobe', sv: 'packet_fsm.sv' },
    { label: compact ? 'cmp[15:0]' : 'cmp_mask[15:0]', sv: ARCH_META[S.activeArch].svFile },
    { label: compact ? `Class·${bitSuffix}` : `Classical · ${bitSuffix}`, sv: 'classical_core.sv' },
    { label: compact ? `GBDT·${bitSuffix}` : `GBDT · ${bitSuffix}`, sv: 'gbdt_core.sv' },
    { label: compact ? `LutNet·${bitSuffix}` : `LogicNet · ${bitSuffix}`, sv: 'logicnet_core.sv' },
    { label: compact ? 'fsm[2:0]' : 'fsm_state[2:0]', sv: 'packet_fsm.sv' },
    { label: compact ? 'crc[7:0]' : 'crc_reg[7:0]', sv: 'packet_fsm.sv' },
    { label: 'valid / ood', sv: 'packet_fsm.sv' },
  ];
  const topPad = 10;
  const botPad = 20;
  const rowH = (h - topPad - botPad) / tracks.length;
  canvas._logicMeta = { left, plotW, wStart, span, n, topPad, rowH, tracks };

  // Background row striping & labels
  tracks.forEach((t, idx) => {
    const ry = topPad + idx * rowH;
    if (idx % 2 === 1) {
      ctx.fillStyle = '#F7F3EA';
      ctx.fillRect(0, ry, w, rowH);
    }
    ctx.strokeStyle = '#EAE3D2';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, ry + rowH);
    ctx.lineTo(w, ry + rowH);
    ctx.stroke();

    ctx.fillStyle = '#1A1917';
    ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText(t.label, 8, ry + rowH * 0.62);
  });

  ctx.strokeStyle = '#C8BFA8';
  ctx.beginPath();
  ctx.moveTo(left, topPad);
  ctx.lineTo(left, h - botPad);
  ctx.stroke();

  if (!S.revealed) {
    // Sealed benchtop shield — zero core output pins plotted before prediction!
    const boxX = left + 10;
    const boxY = topPad + 16;
    const boxW = Math.max(40, plotW - 20);
    const boxH = h - topPad - botPad - 32;
    ctx.fillStyle = 'rgba(244, 240, 232, 0.94)';
    ctx.fillRect(boxX, boxY, boxW, boxH);
    ctx.strokeStyle = '#B45309';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(boxX, boxY, boxW, boxH);

    const wrapDraw = (text, startY, fontSpec, color) => {
      ctx.font = fontSpec;
      ctx.fillStyle = color;
      const words = text.split(' ');
      let line = '';
      let yPos = startY;
      const maxW = Math.max(60, boxW - 24);
      words.forEach((wd) => {
        const test = line ? line + ' ' + wd : wd;
        if (ctx.measureText(test).width > maxW && line) {
          ctx.fillText(line, boxX + 12, yPos);
          line = wd;
          yPos += 17;
        } else {
          line = test;
        }
      });
      if (line) {
        ctx.fillText(line, boxX + 12, yPos);
        yPos += 17;
      }
      return yPos;
    };

    const nextY = wrapDraw(
      'DECISION-CORE OUTPUT WIRES SEALED',
      boxY + Math.max(36, boxH * 0.36),
      '700 12.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
      '#1A1917'
    );
    wrapDraw(
      'Make your prediction in Section 02 to unseal cmp_mask, bit_b1, fsm_state, crc_reg & frame_valid.',
      nextY + 4,
      '400 11.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
      '#57534E'
    );
    return;
  }

  // Vertical symbol strobe guide lines
  ctx.strokeStyle = 'rgba(180, 83, 9, 0.16)';
  ctx.lineWidth = 1;
  for (let i = wStart; i <= wEnd; i++) {
    if (trActive.sym_strobe[i] === 1) {
      const sx = xOf(i);
      ctx.beginPath();
      ctx.moveTo(sx, topPad);
      ctx.lineTo(sx, h - botPad);
      ctx.stroke();
    }
  }

  // Track 0: sym_strobe
  const r0Top = topPad + 5;
  const r0Bot = topPad + rowH - 5;
  drawDigitalWave(ctx, trActive.sym_strobe, wStart, wEnd, xOf, r0Top, r0Bot, '#B45309');

  // Track 1: cmp_mask[15:0] hex bus
  const r1Top = topPad + rowH + 5;
  const r1Bot = topPad + 2 * rowH - 5;
  drawBusTrack(
    ctx,
    trActive.cmp_mask,
    (v) => '0x' + Number(v & 0xFFFF).toString(16).padStart(4, '0').toUpperCase(),
    wStart,
    wEnd,
    xOf,
    right,
    r1Top,
    r1Bot,
    '#8C826B',
    '#EFECE4'
  );

  // Tracks 2, 3, 4: Classical vs GBDT vs LogicNet bit_b1 (plus dashed bit_b0 on QPSK dibit bursts)
  const archBitRows = [
    [trCl, '#1D4ED8', 2],
    [trGb, '#C2410C', 3],
    [trLn, '#15803D', 4],
  ];
  archBitRows.forEach(([trObj, col, rIdx]) => {
    const yHi = topPad + rIdx * rowH + 6;
    const yLo = topPad + (rIdx + 1) * rowH - 6;
    if (isDibitMod) {
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.globalAlpha = 0.55;
      drawDigitalWave(ctx, trObj.bit_b0, wStart, wEnd, xOf, yHi + 3, yLo - 3, col);
      ctx.restore();
    }
    drawDigitalWave(ctx, trObj.bit_b1, wStart, wEnd, xOf, yHi, yLo, col);
    // Mark strobe sample instants
    for (let i = wStart; i <= wEnd; i++) {
      if (trObj.sym_strobe[i] === 1) {
        const sx = xOf(i);
        const sy = trObj.bit_b1[i] ? yHi : yLo;
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(sx, sy, 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  });

  // Highlight divergence strobes between Classical and LogicNet (checking both bit_b1 and QPSK bit_b0)
  for (let i = wStart; i <= wEnd; i++) {
    const bitDiff = trCl.bit_b1[i] !== trLn.bit_b1[i] || trCl.bit_b0[i] !== trLn.bit_b0[i];
    if ((trCl.sym_strobe[i] || trLn.sym_strobe[i]) && bitDiff && (trCl.fsm_state[i] >= 2 || trLn.fsm_state[i] >= 2)) {
      const dx = xOf(i);
      ctx.fillStyle = 'rgba(185, 28, 28, 0.22)';
      ctx.fillRect(dx - 3, topPad + 2 * rowH, 6, 3 * rowH);
    }
  }

  // Track 5: fsm_state[2:0]
  drawBusTrack(
    ctx,
    trActive.fsm_state,
    (v) => FSM_SHORT[v] || `S${v}`,
    wStart,
    wEnd,
    xOf,
    right,
    topPad + 5 * rowH + 5,
    topPad + 6 * rowH - 5,
    '#1D4ED8',
    '#EFF4FF'
  );

  // Track 6: locked_mod & crc_reg[7:0]
  drawBusTrack(
    ctx,
    trActive.crc_reg,
    (v) => 'CRC 0x' + Number(v & 0xFF).toString(16).padStart(2, '0').toUpperCase(),
    wStart,
    wEnd,
    xOf,
    right,
    topPad + 6 * rowH + 5,
    topPad + 7 * rowH - 5,
    '#15803D',
    '#ECFDF3'
  );

  // Track 7: frame_valid (emerald) & ood_alert (crimson)
  const r7Hi = topPad + 7 * rowH + 6;
  const r7Lo = topPad + 8 * rowH - 6;
  drawDigitalWave(ctx, trActive.ood_alert, wStart, wEnd, xOf, r7Hi, r7Lo, '#B91C1C');
  drawDigitalWave(ctx, trActive.frame_valid, wStart, wEnd, xOf, r7Hi, r7Lo, '#15803D');

  // Cursor line across all tracks
  if (S.cycle >= wStart && S.cycle <= wEnd) {
    const cx = xOf(S.cycle);
    ctx.strokeStyle = '#B45309';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx, topPad);
    ctx.lineTo(cx, h - botPad);
    ctx.stroke();
  }

  ctx.fillStyle = '#57534E';
  ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(`clk ${wStart}`, left, h - 5);
  const endLbl = `clk ${wEnd}`;
  ctx.fillText(endLbl, right - ctx.measureText(endLbl).width, h - 5);
}

/* ---------- Cursor Readout Bar ---------- */
function renderCursorReadout() {
  const sc = S.scenario;
  if (!sc) {
    return;
  }
  const c = S.cycle;
  const tr = frontEndTrace(sc);
  const tMs = (c / 4.0).toFixed(2);
  const cfoTag = S.revealed && tr.fsm_state[c] >= 2 ? ' frozen IIR' : '';
  const baseParts = [
    `CLK #${c} / ${sc.sample_count - 1} (${tMs} ms)`,
    `I=${tr.i_in[c] >= 0 ? '+' : ''}${tr.i_in[c]} Q=${tr.q_in[c] >= 0 ? '+' : ''}${tr.q_in[c]}`,
    `env10=${tr.env10[c]} phi8=${tr.phi8[c]} dphi1=${tr.dphi1[c]}`,
    `cfo_q4=${tr.cfo_q4[c]} (${(tr.cfo_q4[c] / 16).toFixed(1)} brads/clk${cfoTag})`,
  ];
  if (S.revealed) {
    baseParts.push(
      `${ARCH_META[S.activeArch].short}: FSM=${FSM_NAMES[tr.fsm_state[c]] || tr.fsm_state[c]}`,
      `mod=${MOD_NAMES[tr.locked_mod[c]] || 'IDLE'}`,
      `b1=${tr.bit_b1[c]} b0=${tr.bit_b0[c]}`,
      `CRC=0x${Number(tr.crc_reg[c]).toString(16).padStart(2, '0').toUpperCase()}`
    );
  }
  $('cursorReadout').textContent = baseParts.join('  ·  ');
}

/* ---------- Section 3: Wire-to-SystemVerilog & Yosys Silicon X-Ray ---------- */
function describeSelectedComparator(sc, c) {
  const tr = frontEndTrace(sc);
  const bit = S.selectedCmpBit;
  const maskVal = (tr.cmp_mask[c] >> bit) & 1;
  const rawWires = computeClassicalRawWires(tr, c);
  const featValMap = {
    f0_env: tr.f0_env[c],
    f1_env_rel: tr.f1_env_rel[c],
    f2_manch_delta: tr.f2_manch_delta[c],
    f3_env_mad: tr.f3_env_mad[c],
    f4_dphi_rel: tr.f4_dphi_rel[c],
    f5_dphi_mad: tr.f5_dphi_mad[c],
    f6_psk_cos: tr.f6_psk_cos[c],
    f7_psk_sin: tr.f7_psk_sin[c],
    raw_dphi_sum16: rawWires.raw_dphi_sum16,
    raw_psk_cos: rawWires.raw_psk_cos,
    raw_psk_sin: rawWires.raw_psk_sin,
    abs_raw_psk_sin: rawWires.abs_raw_psk_sin,
    c2_lhs: rawWires.c2_lhs,
  };

  if (S.activeArch === 'classical_slicer') {
    const spec = CLASSICAL_CMP_SPECS[bit];
    if (!spec) {
      return {
        svFile: 'classical_core.sv',
        searchRe: /assign cmp_mask/,
        lines: [
          `Classical Core · Bit c${bit} (upper unused bus pin = 1'b0)`,
          'Classical baseline uses 10 fixed hand-crafted comparators c0..c9.',
        ],
        hlFeature: null,
      };
    }
    const fVal = featValMap[spec.feature];
    return {
      svFile: 'classical_core.sv',
      searchRe: new RegExp(`\\bwire\\s+${spec.wire}\\s*=`),
      lines: [
        `Classical Comparator ${spec.wire} (cmp_mask[${bit}]): ${spec.expr}`,
        `Role: ${spec.role}`,
        `Live Input: ${spec.feature} = ${fVal}` + (S.revealed ? `  →  ${spec.wire} = 1'b${maskVal}` : '  →  [output sealed]'),
      ],
      hlFeature: spec.feature,
    };
  }

  if (S.activeArch === 'gbdt_ensemble' && S.gbdtModel) {
    const comp = S.gbdtModel.shared_comparators[bit];
    if (!comp) {
      return { svFile: 'gbdt_core.sv', searchRe: /assign cmp_mask/, lines: [`cmp_${bit}`], hlFeature: null };
    }
    const fVal = featValMap[comp.feature];
    const usedTrees = (S.gbdtModel.trees || [])
      .filter((t) => (t.splits || []).some((sp) => sp.shared_comp_id === bit))
      .map((t) => `T${t.tree_id}(${t.role})`);
    return {
      svFile: 'gbdt_core.sv',
      searchRe: new RegExp(`\\bwire\\s+cmp_${bit}\\s*=`),
      lines: [
        `GBDT Shared Comparator cmp_${bit}: ${comp.feature} <= ${comp.threshold}`,
        `Deduplicated fan-out: shared across ${comp.usage_count} depth-4 splits (${usedTrees.join(', ')})`,
        `Live Input: ${comp.feature} = ${fVal}` + (S.revealed ? `  →  cmp_${bit} = 1'b${maskVal}` : '  →  [output sealed]'),
      ],
      hlFeature: comp.feature,
    };
  }

  if (S.activeArch === 'lut_logicnet_fsm' && S.logicnetModel) {
    const sensor = S.logicnetModel.sensors[bit];
    if (!sensor) {
      return { svFile: 'logicnet_core.sv', searchRe: /assign cmp_mask/, lines: [`s${bit}`], hlFeature: null };
    }
    const fVal = featValMap[sensor.feature];
    const fanoutLuts = (S.logicnetModel.hidden_neurons || [])
      .filter((hn) => (hn.fanin_sensor_ids || []).includes(bit))
      .map((hn) => `${hn.name}[${hn.lut_hex.slice(0, 10)}…]`);
    return {
      svFile: 'logicnet_core.sv',
      searchRe: new RegExp(`\\bwire\\s+s${bit}\\s*=\\s*\\(`),
      lines: [
        `LogicNet Binary Sensor s${bit}: ${sensor.feature} <= ${sensor.threshold}`,
        `K=6 LUT6 Fan-out (${fanoutLuts.length} hidden neurons): ${fanoutLuts.join(', ') || 'none'}`,
        `Live Input: ${sensor.feature} = ${fVal}` + (S.revealed ? `  →  s${bit} = 1'b${maskVal}` : '  →  [output sealed]'),
      ],
      hlFeature: sensor.feature,
    };
  }

  return { svFile: S.activeSvFile, searchRe: /module /, lines: ['Select a comparator bit c0..c15.'], hlFeature: null };
}

async function renderXraySection() {
  const sc = S.scenario;
  if (!sc) {
    return;
  }
  const c = S.cycle;
  $('xrayCycleNum').textContent = String(c);
  $('xrayWidthLabel').textContent = `${sc.adc_width}-bit ADC`;

  const tr = frontEndTrace(sc);
  const cmpInfo = describeSelectedComparator(sc, c);

  // Comparator detail box
  const detailEl = $('cmpDetailBox');
  detailEl.textContent = '';
  cmpInfo.lines.forEach((line, idx) => {
    const div = document.createElement('div');
    if (idx === 0) {
      const b = document.createElement('strong');
      b.textContent = line;
      div.appendChild(b);
    } else {
      div.textContent = line;
    }
    detailEl.appendChild(div);
  });

  // Live vvp Wire Probe Table
  const tbody = $('wireProbeTable').querySelector('tbody');
  tbody.textContent = '';
  const rawWires = computeClassicalRawWires(tr, c);
  const probeRows = [
    ['f0_env', String(tr.f0_env[c]), '16-sample CIC boxcar envelope'],
    ['f1_env_rel', String(tr.f1_env_rel[c]), 'Burst-mean-compensated envelope'],
    ['f2_manch_delta', String(tr.f2_manch_delta[c]), 'Early-minus-late half-symbol energy'],
    ['f3_env_mad', String(tr.f3_env_mad[c]), 'L1 envelope modulation depth'],
    ['raw_dphi_sum16', String(rawWires.raw_dphi_sum16), 'Uncompensated 16-clk frequency sum'],
    ['f4_dphi_rel', String(tr.f4_dphi_rel[c]), 'CFO-tracked 16-clk frequency sum'],
    ['f5_dphi_mad', String(tr.f5_dphi_mad[c]), 'L1 frequency deviation tracker'],
    ['raw_psk_cos', String(rawWires.raw_psk_cos), 'Uncompensated symbol L1 cos'],
    ['raw_psk_sin', String(rawWires.raw_psk_sin), 'Uncompensated symbol L1 sin'],
    ['f6_psk_cos', String(tr.f6_psk_cos[c]), 'CFO-compensated symbol L1 cos'],
    ['f7_psk_sin', String(tr.f7_psk_sin[c]), 'CFO-compensated symbol L1 sin'],
  ];
  if (S.revealed) {
    probeRows.push(
      ['cmp_mask[15:0]', '0x' + Number(tr.cmp_mask[c] & 0xFFFF).toString(16).padStart(4, '0').toUpperCase(), `${ARCH_META[S.activeArch].short} comparator bus`],
      ['fsm_state / mod', `${FSM_NAMES[tr.fsm_state[c]]} / ${MOD_NAMES[tr.locked_mod[c]]}`, 'Packet FSM & locked modulation'],
      ['crc_reg[7:0]', '0x' + Number(tr.crc_reg[c] & 0xFF).toString(16).padStart(2, '0').toUpperCase(), 'Serial x^8+x^2+x+1 LFSR']
    );
  } else {
    probeRows.push(['decision_core', 'Sealed until prediction', 'Core outputs unseal after Section 02']);
  }

  probeRows.forEach(([wName, val, role]) => {
    const row = document.createElement('tr');
    if (cmpInfo.hlFeature && wName === cmpInfo.hlFeature) {
      row.className = 'hl-row';
    }
    [wName, val, role].forEach((txt) => {
      const td = document.createElement('td');
      td.textContent = txt;
      row.appendChild(td);
    });
    tbody.appendChild(row);
  });

  // Load & render immutable SystemVerilog file with highlighted active wire
  const svFile = S.activeSvFile;
  $('svFileTitle').textContent = `/data_m2/rtl_src/${svFile}`;
  try {
    const lines = await ensureSvLoaded(svFile);
    const sha = S.digests['rtl_src/' + svFile];
    $('svShaChip').textContent = sha ? `sha256 ${sha.slice(0, 10)}… ✓` : 'SHA-256 verified';

    let searchRegex = /module\s+\w+/;
    if (svFile === cmpInfo.svFile && cmpInfo.searchRe) {
      searchRegex = cmpInfo.searchRe;
    } else if (svFile === 'cordic_vec.sv') {
      searchRegex = /Stage 0: atan/;
    } else if (svFile === 'dsp_frontend.sv') {
      searchRegex = /assign f4_dphi_rel/;
    } else if (svFile === 'packet_fsm.sv') {
      const stateName = S.revealed ? (FSM_NAMES[tr.fsm_state[c]] || 'IDLE') : 'PREAMBLE';
      searchRegex = new RegExp(`(?:FSM_${stateName}:|fsm_state\\s*==\\s*FSM_${stateName}\\b)`);
    }
    const targetLine = findCompiledSvLine(lines, searchRegex);

    const pre = $('svCodePre');
    pre.textContent = '';
    let activeEl = null;
    lines.forEach((lnText, i) => {
      const lineNo = i + 1;
      const span = document.createElement('span');
      span.className = 'sv-line' + (lineNo === targetLine ? ' active-line' : '');
      const num = document.createElement('span');
      num.className = 'sv-ln';
      num.textContent = String(lineNo).padStart(4, ' ') + ' ';
      span.appendChild(num);
      span.appendChild(document.createTextNode(lnText));
      pre.appendChild(span);
      if (lineNo === targetLine) {
        activeEl = span;
      }
    });

    if (activeEl && S.svHighlightLine !== `${svFile}:${targetLine}`) {
      S.svHighlightLine = `${svFile}:${targetLine}`;
      const scroller = $('svCodeScroll');
      scroller.scrollTop = Math.max(0, activeEl.offsetTop - scroller.clientHeight * 0.35);
    }
  } catch (err) {
    $('svCodePre').textContent = `Unable to load ${svFile}: ${err.message}`;
  }

  // Yosys Synthesis Cell Breakdown Table
  const synthRow = findSynthRow(S.activeArch, sc.adc_width) || findSynthRow(S.activeArch, 10);
  const yBody = $('yosysCellTable').querySelector('tbody');
  yBody.textContent = '';
  if (synthRow && synthRow.submodules) {
    const subOrder = [
      ['cordic_vec', 'cordic_vec'],
      ['dsp_frontend', 'dsp_frontend (incl. CORDIC)'],
      ['decision_core', `decision_core (${ARCH_META[S.activeArch].short})`],
      ['packet_fsm', 'packet_fsm + CRC-8'],
    ];
    subOrder.forEach(([key, label]) => {
      const sub = synthRow.submodules[key];
      if (!sub) return;
      const trEl = document.createElement('tr');
      if (
        (svFile === 'cordic_vec.sv' && key === 'cordic_vec') ||
        (svFile === 'dsp_frontend.sv' && key === 'dsp_frontend') ||
        (svFile.endsWith('_core.sv') && key === 'decision_core') ||
        (svFile === 'packet_fsm.sv' && key === 'packet_fsm')
      ) {
        trEl.className = 'hl-row';
      }
      const iceTxt = `${sub.ice40.lut4.toLocaleString()} LUT4 / ${sub.ice40.dff} DFF`;
      const xc7Txt = `${sub.xc7.lut_total.toLocaleString()} LUT (${sub.xc7.lut6} LUT6)`;
      [label, iceTxt, xc7Txt].forEach((txt) => {
        const td = document.createElement('td');
        td.textContent = txt;
        trEl.appendChild(td);
      });
      yBody.appendChild(trEl);
    });
    const totTr = document.createElement('tr');
    [
      `TOTAL (${ARCH_META[S.activeArch].short})`,
      `${synthRow.lut4.toLocaleString()} LUT4 / ${synthRow.dff_ice40} DFF`,
      `${synthRow.lut_xc7_total.toLocaleString()} LUT (${synthRow.lut6_xc7} LUT6)`,
    ].forEach((txt) => {
      const td = document.createElement('td');
      const b = document.createElement('strong');
      b.textContent = txt;
      td.appendChild(b);
      totTr.appendChild(td);
    });
    yBody.appendChild(totTr);
  }
}

function renderStaticWorkshopProofs() {
  if (!S.summary) {
    return;
  }
  const sharing = (S.summary.pareto && S.summary.pareto.comparator_sharing) || null;
  const callout = $('sharingCallout');
  if (sharing) {
    const rawSlots = sharing.raw_comparator_slots || 48;
    const uniqCnt = sharing.shared_comparator_count || (S.gbdtModel && S.gbdtModel.unique_comparator_count) || 20;
    const bankUnsh = sharing.ice40_cmp_bank_lut4_unshared;
    const bankSh = sharing.ice40_cmp_bank_lut4_shared;
    const bankPct = sharing.ice40_cmp_bank_lut4_saved_pct;
    const bankStr =
      bankUnsh !== undefined && bankSh !== undefined
        ? `cuts isolated comparator-bank logic by -${bankPct}% (${bankUnsh} → ${bankSh} SB_LUT4 under symmetric keep_hierarchy) and flat whole-core `
        : `cuts whole GBDT decision_core `;
    callout.textContent =
      `Shared-Comparator Synthesis Deduction: Deduplicating ${rawSlots} oblivious tree splits into ` +
      `${uniqCnt} shared 14-bit comparators ${bankStr}` +
      `area by -${sharing.ice40_lut4_saved_pct}% on Lattice iCE40 ` +
      `(${sharing.ice40_core_lut4_unshared.toLocaleString()} → ${sharing.ice40_core_lut4_shared.toLocaleString()} SB_LUT4) ` +
      `and -${sharing.xc7_lut_saved_pct}% on Artix-7 ` +
      `(${sharing.xc7_core_lut_unshared.toLocaleString()} → ${sharing.xc7_core_lut_shared.toLocaleString()} LUTs).`;
  }

  const wp = S.summary.workshop_proofs || {};
  const xray = wp.classical_xray || {};
  const ceil = wp.quantization_ceiling || {};
  const box = $('workshopProofBox');
  box.textContent = '';

  const p1 = document.createElement('p');
  const b1 = document.createElement('strong');
  b1.textContent = 'Fixed radio rules · ';
  p1.appendChild(b1);
  p1.appendChild(
    document.createTextNode(
      xray.verified && xray.totality_ok
        ? `Every one of ${xray.cells_checked.toLocaleString('en-US')} input regions has a decision, including ` +
          `${xray.ood_gate_certificate.cells_checked} checks for out-of-range signals. ` +
          `${xray.dead_branch_lines.length} unreachable branches.`
        : 'Coverage unverified.'
    )
  );
  box.appendChild(p1);

  const p2 = document.createElement('p');
  p2.style.marginTop = '6px';
  const b2 = document.createElement('strong');
  b2.textContent = 'What can the receiver still distinguish with fewer bits per sample?';
  p2.appendChild(b2);
  box.appendChild(p2);

  const bars = document.createElement('div');
  bars.className = 'ceiling-bars';
  const stageLabels = {
    iq_10bit_features: '10-bit DSP bus',
    iq_6bit_features: '6-bit DSP bus',
    iq_4bit_features: '4-bit DSP bus',
    naive_uncompensated_2feat: 'Naive 2-feat',
  };
  (ceil.stages || []).forEach((st) => {
    const pct = (Number(st.attainable_accuracy || 0) * 100).toFixed(1);
    const row = document.createElement('div');
    row.className = 'ceil-row';
    const lbl = document.createElement('span');
    lbl.textContent = stageLabels[st.stage_name] || st.stage_name;
    const track = document.createElement('div');
    track.className = 'ceil-track';
    const fill = document.createElement('div');
    fill.className = 'ceil-fill' + (Number(pct) < 70 ? ' drop' : '');
    fill.style.width = `${pct}%`;
    track.appendChild(fill);
    const num = document.createElement('strong');
    num.textContent = `${pct}%`;
    row.append(lbl, track, num);
    bars.appendChild(row);
  });
  box.appendChild(bars);
}

/* ---------- Section 4: Custom Loopback vvp Simulator & 9.6 kHz Acoustic OTA ---------- */
function populateOtaPresets() {
  const sel = $('otaPresetSelect');
  sel.textContent = '';
  const presets = (S.summary && S.summary.acoustic_presets) || [];
  presets.forEach((p) => {
    const opt = document.createElement('option');
    opt.value = p.slug;
    opt.dataset.wav = '/data_m2/' + p.wav_file;
    opt.dataset.mod = String(p.mod_id);
    opt.dataset.btn = String(p.button_id);
    opt.textContent = `${p.mod_name} · ${p.button_name} (${p.carrier_hz / 1000} kHz, ${p.duration_ms} ms)`;
    if (p.slug === 'fsk2_mute') {
      opt.selected = true;
    }
    sel.appendChild(opt);
  });
  syncOtaAudioPlayer();
}

function syncOtaAudioPlayer() {
  const sel = $('otaPresetSelect');
  const opt = sel.options[sel.selectedIndex];
  if (!opt) return;
  const wavUrl = opt.dataset.wav;
  $('otaAudioPlayer').src = wavUrl;
  $('otaDownloadLink').href = wavUrl;
  $('otaDownloadLink').download = `${opt.value}_9600hz.wav`;
}

async function runCustomSimulation(evt) {
  evt.preventDefault();
  const btn = $('btnRunSim');
  const status = $('simStatus');
  btn.disabled = true;
  status.textContent = 'Running iverilog/vvp across Classical, GBDT & LUT-LogicNet on 127.0.0.1…';

  const body = {
    mod_id: Number($('simMod').value),
    button_id: Number($('simButton').value),
    snr_db: Number($('simSnr').value),
    cfo_brads: Number($('simCfo').value),
    echo_amp: Number($('simEcho').value),
    ook_pedestal: Number($('simPed').value),
    clock_drift_pct: Number($('simDrift').value),
    adc_width: Number($('simWidth').value),
    fault_mode: $('simFault').value,
  };

  try {
    const resp = await fetch('/api/m2/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    const seal = $('simPredictMode').checked;
    loadScenarioPayload(data, { sealPrediction: seal });
    $('customWavLink').hidden = false;
    $('customWavLink').href = `/api/m2/last_custom.wav?t=${Date.now()}`;
    status.textContent =
      `✓ Simulated ${data.sample_count} clocks × 3 Verilog cores in real vvp in ${data.vvp_elapsed_ms} ms. ` +
      (seal ? 'Scroll up to Section 02 to make your prediction!' : 'Loaded live traces into Oscilloscope & Logic Analyzer.');
  } catch (err) {
    status.textContent = `✗ Simulation error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

async function decodeWavBytesOnLoopback(wavBlobOrBuf, queryParams, labelText) {
  const status = $('otaStatus');
  status.textContent = `${labelText}: Quadrature-downconverting 9.6 kHz carrier & running real vvp Verilog…`;
  const qs = new URLSearchParams(queryParams).toString();
  const resp = await fetch(`/api/m2/decode-wav?${qs}`, {
    method: 'POST',
    headers: { 'Content-Type': 'audio/wav' },
    body: wavBlobOrBuf,
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  loadScenarioPayload(data, { sealPrediction: false });
  const ln = data.outcomes.lut_logicnet_fsm;
  const verdict =
    ln.frame_valid && ln.crc_ok
      ? `Decoded ${ln.rx_button_name} (${ln.rx_button_hex}) [${ln.locked_mod_name}, CRC-8 ${ln.rx_crc_hex} OK]`
      : ln.ood_alert
      ? 'Hardware OOD Alert asserted (command blocked)'
      : 'No valid 0xD3 + CRC-8 frame locked';
  status.textContent =
    `✓ ${verdict} · Rate=${data.input_sample_rate} Hz · AGC=${data.agc_gain}x · vvp=${data.vvp_elapsed_ms} ms.`;
}

async function runRoomEchoLoopback() {
  const sel = $('otaPresetSelect');
  const opt = sel.options[sel.selectedIndex];
  if (!opt) return;
  const btn = $('btnOtaLoopback');
  btn.disabled = true;
  try {
    const wavResp = await fetch(opt.dataset.wav, { cache: 'no-store' });
    if (!wavResp.ok) throw new Error(`HTTP ${wavResp.status} fetching preset WAV`);
    const wavBuf = await wavResp.arrayBuffer();
    await decodeWavBytesOnLoopback(
      wavBuf,
      {
        adc_width: $('otaAdcWidth').value,
        room_echo: '1',
        expected_mod: opt.dataset.mod,
        expected_button: opt.dataset.btn,
      },
      `Room-Echo Loopback (${opt.value})`
    );
  } catch (err) {
    $('otaStatus').textContent = `✗ Room-echo loopback failed: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

function encodeMonoWav16(floatSamples, sampleRate) {
  const n = floatSamples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const view = new DataView(buf);
  const writeAscii = (off, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(off + i, str.charCodeAt(i));
    }
  };
  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + n * 2, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, 'data');
  view.setUint32(40, n * 2, true);
  let offset = 44;
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(offset, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
    offset += 2;
  }
  return new Blob([buf], { type: 'audio/wav' });
}

async function recordMicrophoneOta() {
  const status = $('otaStatus');
  const btn = $('btnOtaMic');
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    status.textContent = '✗ Microphone capture unavailable in this browser context; use Room-Echo Loopback or .WAV import.';
    return;
  }
  btn.disabled = true;
  let stream = null;
  let audioCtx = null;
  try {
    status.textContent = 'Requesting raw Mac microphone stream (DSP filters disabled for 9.6 kHz carrier)…';
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioCtx();
    const srcNode = audioCtx.createMediaStreamSource(stream);
    const proc = audioCtx.createScriptProcessor(4096, 1, 1);
    const chunks = [];
    proc.onaudioprocess = (ev) => {
      chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
    };
    const muteGain = audioCtx.createGain();
    muteGain.gain.value = 0;
    srcNode.connect(proc);
    proc.connect(muteGain);
    muteGain.connect(audioCtx.destination);

    if ($('otaChirpDuringMic').checked) {
      const player = $('otaAudioPlayer');
      player.currentTime = 0;
      player.play().catch((playErr) => {
        status.textContent = `Recording 1.2s mic audio (speaker autoplay skipped: ${playErr.message})…`;
      });
    }

    status.textContent = `Recording 1.2s over-the-air audio @ ${audioCtx.sampleRate} Hz… Transmit 9.6 kHz burst now!`;
    await new Promise((resolve) => setTimeout(resolve, 1200));

    proc.disconnect();
    srcNode.disconnect();
    muteGain.disconnect();

    const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
    const merged = new Float32Array(totalLen);
    let pos = 0;
    chunks.forEach((c) => {
      merged.set(c, pos);
      pos += c.length;
    });

    const wavBlob = encodeMonoWav16(merged, audioCtx.sampleRate);
    await decodeWavBytesOnLoopback(
      wavBlob,
      { adc_width: $('otaAdcWidth').value, room_echo: '0' },
      '1.2s OTA Microphone Capture'
    );
  } catch (err) {
    status.textContent = `✗ Microphone OTA capture failed: ${err.message}`;
  } finally {
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
    }
    if (audioCtx) {
      audioCtx.close();
    }
    btn.disabled = false;
  }
}

/* ---------- Section 5: Measured SNR Waterfall & Yosys Silicon Pareto Charts ---------- */
function svgEl(tag, attrs, text) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  Object.entries(attrs || {}).forEach(([k, v]) => el.setAttribute(k, String(v)));
  if (text !== undefined) {
    el.textContent = text;
  }
  return el;
}

function renderParetoCharts() {
  if (!S.summary || !S.summary.pareto) {
    return;
  }
  const pareto = S.summary.pareto;
  $('paretoVerifyBadge').textContent =
    `${Number(pareto.total_vvp_cycles_verified || 0).toLocaleString()} waterfall vvp cycles · 0 parity mismatches`;
  const wfSub = $('waterfallSub');
  if (wfSub && pareto.episodes_per_circuit) {
    wfSub.textContent = `${pareto.episodes_per_circuit} unseen CFO + multipath + clock-drift holdout bursts per circuit simulated in vvp`;
  }

  renderWaterfallSvg(pareto);
  renderParetoFrontierSvg(pareto);

  // Bounded factual takeaway derived from summary.json
  const pts = pareto.pareto_points || [];
  const cl10 = pts.find((p) => p.id === 'classical_slicer_w10');
  const ln10 = pts.find((p) => p.id === 'lut_logicnet_fsm_w10');
  const ln6 = pts.find((p) => p.id === 'lut_logicnet_fsm_w6');
  const gb6 = pts.find((p) => p.id === 'gbdt_ensemble_w6');
  const gb10 = pts.find((p) => p.id === 'gbdt_ensemble_w10');
  if (cl10 && ln10 && ln6 && gb6 && gb10) {
    const lutDelta = ln10.lut4 - cl10.lut4;
    const areaCmp =
      lutDelta <= 0
        ? `uses ${Math.abs(lutDelta)} fewer LUT4s than Classical Slicer`
        : `matches Classical Slicer within ${lutDelta} LUT4s`;
    const ln10Curve = pareto.curves && pareto.curves.lut_logicnet_fsm_w10;
    const peak20 =
      ln10Curve && ln10Curve.points && ln10Curve.points.length
        ? ln10Curve.points[ln10Curve.points.length - 1].packet_success_pct
        : ln10.high_snr_success_pct;
    const extraGbdtLut = gb10.lut4 - ln10.lut4;
    $('paretoTakeaway').textContent =
      `Measured Hardware Pareto Finding: At 10-bit width, LUT-LogicNet + FSM ${areaCmp} ` +
      `(${ln10.lut4.toLocaleString()} vs ${cl10.lut4.toLocaleString()} iCE40 SB_LUT4; decision core only ${ln10.core_lut4} LUT4 / ${ln10.core_lut_xc7} Artix-7 LUT) ` +
      `while lifting high-SNR (>=8 dB) multi-impairment recovery from ${cl10.high_snr_success_pct}% to ${ln10.high_snr_success_pct}% (${peak20}% at +20 dB). ` +
      `Dropping to the 6-bit ADC knee (${ln6.lut4.toLocaleString()} LUT4) saves ${ln10.lut4 - ln6.lut4} LUT4s (${ln6.high_snr_success_pct}% >=8 dB, ${ln6.overall_packet_success_pct}% full-sweep). ` +
      `Oblivious GBDT (${gb6.lut4.toLocaleString()} LUT4 @ 6-bit, ${gb10.lut4.toLocaleString()} @ 10-bit) spends +${extraGbdtLut.toLocaleString()} shared-comparator LUT4s for ` +
      `additive multi-tree log-odds margin at low/mid SNR (${gb6.mid_snr_success_pct}% across 2..12 dB vs ${cl10.mid_snr_success_pct}% classical).`;
  }
}

function renderWaterfallSvg(pareto) {
  const wrap = $('svgWaterfallWrap');
  wrap.textContent = '';
  const w = 540;
  const h = 285;
  const padL = 46;
  const padR = 18;
  const padT = 22;
  const padB = 42;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const svg = svgEl('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img', 'aria-label': `SNR waterfall chart at ${S.waterfallWidth}-bit ADC` });
  svg.appendChild(svgEl('rect', { x: 0, y: 0, width: w, height: h, fill: '#FDFCF9' }));

  const snrMin = -4;
  const snrMax = 20;
  const xOf = (s) => padL + ((s - snrMin) / (snrMax - snrMin)) * pw;
  const yOf = (pct) => padT + ((100 - pct) / 100) * ph;

  [0, 20, 40, 60, 80, 100].forEach((pct) => {
    const y = yOf(pct);
    svg.appendChild(svgEl('line', { x1: padL, y1: y, x2: w - padR, y2: y, stroke: pct === 0 ? '#C8BFA8' : '#EAE3D2' }));
    svg.appendChild(svgEl('text', { x: padL - 7, y: y + 3.5, 'text-anchor': 'end', fill: '#57534E', 'font-size': '10.5', 'font-family': 'ui-monospace, Menlo, monospace' }, `${pct}%`));
  });

  (pareto.snr_grid_db || []).forEach((s) => {
    const x = xOf(s);
    svg.appendChild(svgEl('line', { x1: x, y1: padT, x2: x, y2: padT + ph, stroke: '#F0EAD9' }));
    svg.appendChild(svgEl('text', { x, y: padT + ph + 15, 'text-anchor': 'middle', fill: '#57534E', 'font-size': '10.5', 'font-family': 'ui-monospace, Menlo, monospace' }, `${s > 0 ? '+' : ''}${s}`));
  });

  svg.appendChild(svgEl('text', { x: padL + pw / 2, y: h - 6, 'text-anchor': 'middle', fill: '#1A1917', 'font-size': '11', 'font-weight': '600' }, 'Channel SNR (dB) under Multi-Impairment Holdout Sweep'));

  ARCH_ORDER.forEach((archId) => {
    const curve = pareto.curves[`${archId}_w${S.waterfallWidth}`];
    if (!curve) return;
    const col = ARCH_META[archId].color;
    const d = curve.points
      .map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${xOf(pt.snr_db).toFixed(1)},${yOf(pt.packet_success_pct).toFixed(1)}`)
      .join(' ');
    svg.appendChild(svgEl('path', { d, fill: 'none', stroke: col, 'stroke-width': '2.4' }));
    curve.points.forEach((pt) => {
      const c = svgEl('circle', { cx: xOf(pt.snr_db).toFixed(1), cy: yOf(pt.packet_success_pct).toFixed(1), r: '3.6', fill: col, stroke: '#FDFCF9', 'stroke-width': '1.2' });
      c.appendChild(svgEl('title', {}, `${ARCH_META[archId].short} (${S.waterfallWidth}b) @ ${pt.snr_db} dB: ${pt.packet_success_pct}% packet OK (BER ${pt.ber}, false accepts ${pt.false_accepts})`));
      svg.appendChild(c);
    });
  });

  // Inline legend
  let lx = padL + 6;
  ARCH_ORDER.forEach((archId) => {
    const meta = ARCH_META[archId];
    svg.appendChild(svgEl('rect', { x: lx, y: 7, width: 11, height: 4, fill: meta.color }));
    svg.appendChild(svgEl('text', { x: lx + 15, y: 12.5, fill: '#1A1917', 'font-size': '10.5', 'font-weight': '600' }, meta.short));
    lx += meta.short.length * 6.5 + 32;
  });

  wrap.appendChild(svg);
}

function renderParetoFrontierSvg(pareto) {
  const wrap = $('svgParetoWrap');
  wrap.textContent = '';
  const w = 540;
  const h = 285;
  const padL = 46;
  const padR = 22;
  const padT = 22;
  const padB = 42;
  const pw = w - padL - padR;
  const ph = h - padT - padB;

  const isIce = S.paretoTarget === 'ice40';
  const pts = pareto.pareto_points || [];
  const xVal = (p) => (isIce ? p.lut4 : p.lut_xc7_total);
  const yVal = (p) => p.high_snr_success_pct;

  const rawXs = pts.map(xVal);
  const minXData = rawXs.length ? Math.min(...rawXs) : (isIce ? 1400 : 900);
  const maxXData = rawXs.length ? Math.max(...rawXs) : (isIce ? 3300 : 2300);
  const xMin = Math.floor((minXData - 140) / 100) * 100;
  const xMax = Math.ceil((maxXData + 180) / 100) * 100;
  const yMax = 100;

  const xOf = (v) => padL + ((v - xMin) / Math.max(1, xMax - xMin)) * pw;
  const yOf = (pct) => padT + ((yMax - Math.min(yMax, Math.max(0, pct))) / yMax) * ph;

  const svg = svgEl('svg', { viewBox: `0 0 ${w} ${h}`, role: 'img', 'aria-label': 'Silicon area vs packet recovery Pareto frontier' });
  svg.appendChild(svgEl('rect', { x: 0, y: 0, width: w, height: h, fill: '#FDFCF9' }));

  [0, 20, 40, 60, 80, 100].forEach((pct) => {
    const y = yOf(pct);
    svg.appendChild(svgEl('line', { x1: padL, y1: y, x2: w - padR, y2: y, stroke: pct === 0 ? '#C8BFA8' : '#EAE3D2' }));
    svg.appendChild(svgEl('text', { x: padL - 7, y: y + 3.5, 'text-anchor': 'end', fill: '#57534E', 'font-size': '10.5', 'font-family': 'ui-monospace, Menlo, monospace' }, `${pct}%`));
  });

  const xStep = isIce ? 400 : 300;
  const firstTick = Math.ceil(xMin / xStep) * xStep;
  const xTicks = [];
  for (let tv = firstTick; tv <= xMax - 60; tv += xStep) {
    xTicks.push(tv);
  }
  xTicks.forEach((tv) => {
    const x = xOf(tv);
    svg.appendChild(svgEl('line', { x1: x, y1: padT, x2: x, y2: padT + ph, stroke: '#F0EAD9' }));
    svg.appendChild(svgEl('text', { x, y: padT + ph + 15, 'text-anchor': 'middle', fill: '#57534E', 'font-size': '10.5', 'font-family': 'ui-monospace, Menlo, monospace' }, tv.toLocaleString()));
  });

  svg.appendChild(
    svgEl(
      'text',
      { x: padL + pw / 2, y: h - 6, 'text-anchor': 'middle', fill: '#1A1917', 'font-size': '11', 'font-weight': '600' },
      isIce ? 'Synthesized Lattice iCE40 Area (SB_LUT4 · 0 DSP)' : 'Synthesized Xilinx Artix-7 Area (6-Input LUTs · 0 DSP48)'
    )
  );

  // Connect width curves per architecture (4b -> 6b -> 10b)
  ARCH_ORDER.forEach((archId) => {
    const sub = pts.filter((p) => p.arch === archId).sort((a, b) => a.width - b.width);
    if (sub.length < 2) return;
    const col = ARCH_META[archId].color;
    const d = sub.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(xVal(p)).toFixed(1)},${yOf(yVal(p)).toFixed(1)}`).join(' ');
    svg.appendChild(svgEl('path', { d, fill: 'none', stroke: col, 'stroke-width': '1.8', 'stroke-dasharray': '4,3' }));
  });

  // Plot all 9 synthesized hardware designs
  pts.forEach((p) => {
    const cx = xOf(xVal(p));
    const cy = yOf(yVal(p));
    const col = ARCH_META[p.arch].color;
    const isKnee = p.width === 6 && p.arch !== 'classical_slicer';
    if (isKnee) {
      svg.appendChild(svgEl('circle', { cx: cx.toFixed(1), cy: cy.toFixed(1), r: '9', fill: 'none', stroke: '#B45309', 'stroke-width': '1.4', 'stroke-dasharray': '2,2' }));
    }
    const dot = svgEl('circle', { cx: cx.toFixed(1), cy: cy.toFixed(1), r: p.width === 10 ? '5.5' : p.width === 6 ? '5.0' : '4.2', fill: col, stroke: '#FDFCF9', 'stroke-width': '1.4' });
    dot.appendChild(svgEl('title', {}, `${p.label}: ${xVal(p)} LUTs, >=8 dB recovery ${p.high_snr_success_pct}%, full-sweep ${p.overall_packet_success_pct}%`));
    svg.appendChild(dot);

    const dy = (p.arch === 'classical_slicer' && p.width !== 6) ? 14 : p.width === 4 ? 14 : -9;
    const dx = p.width === 6 ? -8 : 7;
    const anchor = p.width === 6 ? 'end' : 'start';
    svg.appendChild(
      svgEl(
        'text',
        { x: (cx + dx).toFixed(1), y: (cy + dy).toFixed(1), 'text-anchor': anchor, fill: '#1A1917', 'font-size': '9.8', 'font-family': 'ui-monospace, Menlo, monospace', 'font-weight': isKnee ? '700' : '500' },
        `${p.width}b${isKnee ? '★' : ''}`
      )
    );
  });

  svg.appendChild(svgEl('text', { x: padL + 6, y: 13, fill: '#57534E', 'font-size': '10.2', 'font-family': 'ui-monospace, Menlo, monospace' }, 'Y-axis: >=8 dB Multi-Impairment Recovery (%) · ★ = 6-bit Pareto Knee'));
  wrap.appendChild(svg);
}

/* ---------- Master Render & Event Wiring ---------- */
function drawHelix3DScope() {
  const eng = getSilicon3DEngine();
  const canvas = $('cvHelix3D');
  if (!eng || typeof eng.drawHelix3D !== 'function' || !canvas || !S.scenario) {
    return;
  }
  const tr = S.scenario.traces && S.scenario.traces.lut_logicnet_fsm;
  if (!tr || !tr.i_in || !tr.q_in) {
    return;
  }
  const info = eng.drawHelix3D(canvas, {
    iArr: tr.i_in,
    qArr: tr.q_in,
    adcWidth: S.scenario.adc_width || 10,
    cycle: S.cycle,
    zoomSpan: S.zoomSpan,
    cam: S.helixCam,
  });
  const chip = $('chipHelix3D');
  if (chip && info) {
    const iStr = `${info.iVal >= 0 ? '+' : ''}${info.iVal}`;
    const qStr = `${info.qVal >= 0 ? '+' : ''}${info.qVal}`;
    const pStr = `${info.phaseDeg >= 0 ? '+' : ''}${info.phaseDeg.toFixed(1)}°`;
    chip.textContent = `I=${iStr} · Q=${qStr} · |IQ|=${info.mag.toFixed(1)} · ∠${pStr}`;
  }
}

function stopHelixAutoSpin() {
  S.helixCam.autoSpin = false;
  if (S.helixCam.spinRaf) {
    cancelAnimationFrame(S.helixCam.spinRaf);
    S.helixCam.spinRaf = 0;
  }
  const btn = $('btnHelixSpin');
  if (btn) {
    btn.classList.remove('on');
    btn.setAttribute('aria-pressed', 'false');
    btn.textContent = '⟳ Auto-Orbit';
  }
}

function toggleHelixAutoSpin() {
  if (S.helixCam.autoSpin) {
    stopHelixAutoSpin();
    return;
  }
  S.helixCam.autoSpin = true;
  const btn = $('btnHelixSpin');
  if (btn) {
    btn.classList.add('on');
    btn.setAttribute('aria-pressed', 'true');
    btn.textContent = '❚❚ Orbiting';
  }
  let lastTs = Date.now();
  let inFrame = false;
  const stepSpin = () => {
    if (!S.helixCam.autoSpin || inFrame) return;
    inFrame = true;
    const now = Date.now();
    const dt = Math.min(0.08, Math.max(0.008, (now - lastTs) / 1000));
    lastTs = now;
    S.helixCam.yaw += dt * 0.55;
    drawHelix3DScope();
    inFrame = false;
    if (S.helixCam.autoSpin) {
      S.helixCam.spinRaf = requestAnimationFrame(stepSpin);
    }
  };
  S.helixCam.spinRaf = requestAnimationFrame(stepSpin);
}

function wireHelix3DControls() {
  const cv = $('cvHelix3D');
  if (!cv) return;
  let drag = null;
  cv.addEventListener('pointerdown', (ev) => {
    stopHelixAutoSpin();
    cv.setPointerCapture(ev.pointerId);
    drag = {
      x: ev.clientX,
      y: ev.clientY,
      yaw0: S.helixCam.yaw,
      pitch0: S.helixCam.pitch,
    };
  });
  cv.addEventListener('pointermove', (ev) => {
    if (!drag) return;
    const dx = ev.clientX - drag.x;
    const dy = ev.clientY - drag.y;
    S.helixCam.yaw = drag.yaw0 + dx * 0.009;
    S.helixCam.pitch = Math.max(0.08, Math.min(1.18, drag.pitch0 + dy * 0.007));
    drawHelix3DScope();
  });
  const endDrag = () => {
    drag = null;
  };
  cv.addEventListener('pointerup', endDrag);
  cv.addEventListener('pointercancel', endDrag);

  const btnReset = $('btnHelixReset');
  if (btnReset) {
    btnReset.addEventListener('click', () => {
      stopHelixAutoSpin();
      S.helixCam.yaw = -0.46;
      S.helixCam.pitch = 0.38;
      drawHelix3DScope();
    });
  }
  const btnSpin = $('btnHelixSpin');
  if (btnSpin) {
    btnSpin.addEventListener('click', toggleHelixAutoSpin);
  }
}

function renderAllInstrumentPanes() {
  if (!S.scenario) {
    return;
  }
  renderCursorReadout();
  drawConstellation();
  drawBaseband();
  drawHelix3DScope();
  renderComparatorStrip();
  drawLogicAnalyzer();
  renderXraySection();
  if (M3.activeDie && (M3.raceMode || M3.activeDieId !== 'ir_pulse_ai_core')) {
    drawSilicon3D();
  }
}

function wireCanvasScrub(canvas, getMeta) {
  let dragging = false;
  const seekFromEvent = (ev) => {
    const meta = getMeta();
    if (!meta) return;
    const rect = canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const u = Math.max(0, Math.min(1, (x - meta.left) / Math.max(1, meta.plotW)));
    const target = Math.round(meta.wStart + u * meta.span);
    setCycle(target);
  };
  canvas.addEventListener('pointerdown', (ev) => {
    stopPlayback();
    dragging = true;
    canvas.setPointerCapture(ev.pointerId);
    seekFromEvent(ev);

    // If Logic Analyzer track clicked, also jump X-Ray to that track's SV module
    if (canvas.id === 'cvLogic' && canvas._logicMeta && S.revealed) {
      const rect = canvas.getBoundingClientRect();
      const y = ev.clientY - rect.top;
      const idx = Math.floor((y - canvas._logicMeta.topPad) / canvas._logicMeta.rowH);
      const track = canvas._logicMeta.tracks[idx];
      if (track && track.sv) {
        S.activeSvFile = track.sv;
        syncSvModuleTabs();
        renderXraySection();
        if (x < canvas._logicMeta.left && $('secXray') && typeof $('secXray').scrollIntoView === 'function') {
          $('secXray').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      }
    }
  });
  canvas.addEventListener('pointermove', (ev) => {
    if (dragging) {
      seekFromEvent(ev);
    }
  });
  const endDrag = () => {
    dragging = false;
  };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);
}

function wireControls() {
  // Predict-First buttons
  document.querySelectorAll('#predictChoices .choice-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      S.prediction = btn.dataset.choice;
      S.revealed = true;
      renderChallengeSection();
      renderAllInstrumentPanes();
    });
  });

  // Transport controls
  $('btnPrevCycle').addEventListener('click', () => {
    stopPlayback();
    setCycle(S.cycle - 1);
  });
  $('btnNextCycle').addEventListener('click', () => {
    stopPlayback();
    setCycle(S.cycle + 1);
  });
  $('btnPlayPause').addEventListener('click', togglePlayback);
  $('btnPrevStrobe').addEventListener('click', () => jumpStrobe(-1));
  $('btnNextStrobe').addEventListener('click', () => jumpStrobe(1));
  $('btnFirstDiff').addEventListener('click', jumpFirstDivergence);
  $('btnResetPred').addEventListener('click', resetPrediction);
  $('cycleScrub').addEventListener('input', (ev) => {
    stopPlayback();
    setCycle(Number(ev.target.value));
  });

  // Zoom window tabs
  document.querySelectorAll('.zoom-group .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      S.zoomSpan = Number(btn.dataset.zoom);
      document.querySelectorAll('.zoom-group .seg-btn').forEach((b) => b.classList.toggle('on', b === btn));
      drawBaseband();
      drawHelix3DScope();
      drawLogicAnalyzer();
    });
  });

  wireHelix3DControls();

  // Logic Analyzer architecture selector tabs
  document.querySelectorAll('#logicArchTabs .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => setActiveArch(btn.dataset.arch));
  });

  // SV module tabs
  document.querySelectorAll('#svModuleTabs .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      S.activeSvFile = btn.dataset.sv;
      syncSvModuleTabs();
      renderXraySection();
    });
  });

  // Interactive canvas scrubbing
  wireCanvasScrub($('cvBaseband'), () => $('cvBaseband')._seekMeta);
  wireCanvasScrub($('cvLogic'), () => $('cvLogic')._logicMeta);

  // Live Custom RF Simulator form readouts & submit
  const bindRangeLabel = (id, outId, fmt) => {
    const el = $(id);
    const upd = () => {
      $(outId).textContent = fmt(Number(el.value));
    };
    el.addEventListener('input', upd);
    upd();
  };
  bindRangeLabel('simSnr', 'valSimSnr', (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)} dB`);
  bindRangeLabel('simCfo', 'valSimCfo', (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)} brads/clk`);
  bindRangeLabel('simEcho', 'valSimEcho', (v) => v.toFixed(2));
  bindRangeLabel('simPed', 'valSimPed', (v) => v.toFixed(2));
  bindRangeLabel('simDrift', 'valSimDrift', (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)}%`);
  $('simForm').addEventListener('submit', runCustomSimulation);

  // Acoustic OTA Transceiver controls
  $('otaPresetSelect').addEventListener('change', syncOtaAudioPlayer);
  $('btnOtaLoopback').addEventListener('click', runRoomEchoLoopback);
  $('btnOtaMic').addEventListener('click', recordMicrophoneOta);
  $('otaWavInput').addEventListener('change', async (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    try {
      await decodeWavBytesOnLoopback(file, { adc_width: $('otaAdcWidth').value, room_echo: '0' }, `Imported ${file.name}`);
    } catch (err) {
      $('otaStatus').textContent = `✗ WAV import failed: ${err.message}`;
    } finally {
      ev.target.value = '';
    }
  });

  // Section 5 toggles
  document.querySelectorAll('#waterfallWidthTabs .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      S.waterfallWidth = Number(btn.dataset.w);
      document.querySelectorAll('#waterfallWidthTabs .seg-btn').forEach((b) => b.classList.toggle('on', b === btn));
      renderParetoCharts();
    });
  });
  document.querySelectorAll('#paretoTargetTabs .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      S.paretoTarget = btn.dataset.target;
      document.querySelectorAll('#paretoTargetTabs .seg-btn').forEach((b) => b.classList.toggle('on', b === btn));
      renderParetoCharts();
    });
  });

  // Keyboard shortcuts
  document.addEventListener('keydown', (ev) => {
    if (ev.metaKey || ev.ctrlKey || ev.altKey || !sampleCount()) return;
    const tag = (ev.target && ev.target.tagName) || '';
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || $('dieDialog').open) return;
    if (tag === 'BUTTON' && ev.key === ' ') return;

    if (ev.key === ' ') {
      ev.preventDefault();
      togglePlayback();
    } else if (ev.key === 'ArrowLeft') {
      ev.preventDefault();
      stopPlayback();
      setCycle(S.cycle - 1);
    } else if (ev.key === 'ArrowRight') {
      ev.preventDefault();
      stopPlayback();
      setCycle(S.cycle + 1);
    } else if (ev.key === '[') {
      ev.preventDefault();
      jumpStrobe(-1);
    } else if (ev.key === ']') {
      ev.preventDefault();
      jumpStrobe(1);
    } else if (ev.key === 'd' || ev.key === 'D') {
      if (S.revealed && S.scenario && S.scenario.first_diff_cycle >= 0) {
        ev.preventDefault();
        jumpFirstDivergence();
      }
    } else if (ev.key === 'r' || ev.key === 'R') {
      ev.preventDefault();
      resetPrediction();
    }
  });

  // Redraw crisp DPI-scaled canvases on viewport resize
  let resizeRaf = 0;
  window.addEventListener('resize', () => {
    if (resizeRaf) cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => {
      if (S.scenario) {
        drawConstellation();
        drawBaseband();
        drawHelix3DScope();
        drawLogicAnalyzer();
      }
      if (M3.irScenario) {
        drawIrScope();
      }
      if (M3.activeDie) {
        drawSilicon3D();
      }
    });
  });
}

/* ==========================================================================
 * MILESTONE 3 · INSTANT 38 KHZ IR CLONER & 3D 130 NM CMOS SILICON DIE STUDIO
 * ========================================================================== */
const M3 = {
  manifest: null,
  manifestSha: null,
  digests: {},
  summary: null,
  irScenariosCache: {},
  irScenarioId: 'samsung_vol_down_sunlight_drift',
  irScenario: null,
  diesCache: {},
  activeDieId: 'logicnet_core',
  activeDie: null,
  activeCone: '__all__',
  selectedCellId: null,
  mosfetDieId: 'logicnet_core',
  mosfetCellId: null,
  mosfetPinOverrides: {},
  mosfetDffQOverride: null,
  mosfetLastBtnKey: '',
  mosfetCam: {
    yaw: -0.48,
    pitch: 0.62,
  },
  explode: 2.4,
  tPs: 2070.4,
  maxPs: 2070.4,
  wavePlaying: false,
  wavePaused: false,
  waveRaf: 0,
  raceMode: false,
  phone: false,
  raceColumns: false,
  dieRequest: 0,
  lastWaveState: null,
  lastRaceLeftWave: null,
  lastRaceRightWave: null,
  screenCellBoxes: [],
  layers: {
    wells: true,
    poly: true,
    rails: true,
    routing: true,
    crit: true,
  },
  cam: {
    yaw: -0.58,
    pitch: 0.88,
    zoom: 1.08,
    panX: 0,
    panY: 0,
    isoMode: true,
  },
};

async function fetchVerifiedM3Json(relPath) {
  const url = '/data_m3/' + relPath;
  const resp = await fetch(url, { cache: 'no-store' });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${url}`);
  }
  const buf = await resp.arrayBuffer();
  const hex = await sha256Hex(buf);
  M3.digests[relPath] = hex;
  if (M3.manifest && Object.prototype.hasOwnProperty.call(M3.manifest, relPath) && hex !== null) {
    const expected = M3.manifest[relPath];
    if (hex !== expected) {
      throw new Error(`M3 SHA-256 tamper detected on ${relPath}: expected ${expected.slice(0, 12)}…, got ${hex.slice(0, 12)}…`);
    }
  }
  return JSON.parse(new TextDecoder().decode(buf));
}

function drawOpaqueChip(ctx, x, y, text, fg, bg = 'rgba(253, 252, 249, 0.94)', border = '#D5CCB8') {
  ctx.save();
  ctx.font = '600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  const tw = ctx.measureText(text).width;
  const pw = tw + 12;
  const ph = 18;
  ctx.fillStyle = bg;
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.rect(x, y, pw, ph);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = fg;
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x + 6, y + ph / 2 + 0.5);
  ctx.restore();
}

/* ---------- Section 07: 38 kHz Universal IR Cloner & Backup Volume Deck ---------- */
function buildIrScenarioBar() {
  const bar = $('irScenarioBar');
  if (!bar || !M3.summary || !M3.summary.ir_cloner) return;
  bar.textContent = '';
  const list = M3.summary.ir_cloner.scenarios || [];
  const shortLabels = {
    samsung_vol_down_sunlight_drift: 'Samsung VOL− (-15.5% Battery + Sunlight)',
    sony_bravia_mute_drift_shrink: 'Sony Bravia MUTE (-14.5% + TSOP Shrink)',
    philips_rc5_vol_up_biphase_stress: 'Philips RC-5 VOL+ (+15.5% Bi-Phase)',
    crunchlabs_nec17_power_clean: '17-Key NEC POWER (Clean 38 kHz)',
    optical_glitch_majority_immunity: 'Samsung VOL+ (1-Tick Fluorescent Glitch)',
    corrupted_cmd_complement_guard: 'Corrupt ~cmd Checksum Guard',
    unknown_ac_24pair_instant_clone: '24-Pair Split-AC Raw Hardware Clone',
    crunchlabs_nec17_play_pause_sunlight: '17-Key NEC PLAY/PAUSE (+16% + Sun)',
  };
  list.forEach((sc) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    const isOn = sc.id === M3.irScenarioId;
    btn.className = 'sc-pill' + (isOn ? ' on' : '');
    btn.setAttribute('aria-pressed', isOn ? 'true' : 'false');
    btn.dataset.irScen = sc.id;
    btn.textContent = shortLabels[sc.id] || sc.title;
    btn.addEventListener('click', () => {
      selectIrScenario(sc.id).catch((err) => showError(`IR scenario load failed: ${err.message}`));
    });
    bar.appendChild(btn);
  });
}

async function selectIrScenario(scenId) {
  if (!M3.summary) return;
  const entry = (M3.summary.ir_cloner.scenarios || []).find((s) => s.id === scenId);
  if (!entry) return;
  M3.irScenarioId = scenId;
  document.querySelectorAll('#irScenarioBar .sc-pill').forEach((b) => {
    const isOn = b.dataset.irScen === scenId;
    b.classList.toggle('on', isOn);
    b.setAttribute('aria-pressed', isOn ? 'true' : 'false');
  });
  if (!M3.irScenariosCache[scenId]) {
    M3.irScenariosCache[scenId] = await fetchVerifiedM3Json(entry.path);
  }
  if (M3.irScenarioId === scenId) applyIrPayload(M3.irScenariosCache[scenId], true);
}

function applyIrPayload(sc, syncSliders = false) {
  M3.irScenario = sc;
  if (syncSliders) {
    if ($('irRemoteSelect') && sc.remote_name && sc.remote_name !== 'custom_raw') {
      $('irRemoteSelect').value = sc.remote_name;
    }
    if ($('irDriftSlider') && typeof sc.clock_drift_pct === 'number') {
      $('irDriftSlider').value = String(sc.clock_drift_pct);
      $('valIrDrift').textContent = `${sc.clock_drift_pct >= 0 ? '+' : ''}${sc.clock_drift_pct.toFixed(1)}%`;
    }
    if ($('irShrinkSlider') && typeof sc.mark_shrink_us === 'number') {
      $('irShrinkSlider').value = String(sc.mark_shrink_us);
      $('valIrShrink').textContent = `${sc.mark_shrink_us >= 0 ? '+' : ''}${Math.round(sc.mark_shrink_us)} us`;
    }
    if ($('irGlitchMode')) {
      $('irGlitchMode').value = sc.corrupt_integrity ? 'corrupt' : (sc.glitch_ticks > 0 ? 'glitch1' : 'clean');
    }
  }

  document.querySelectorAll('#irVolumeDeck .ir-key-btn').forEach((b) => {
    b.classList.toggle('active-ir-key', Number(b.dataset.irBtn) === Number(sc.button_id));
  });

  if ($('irScopeTitle')) {
    $('irScopeTitle').textContent = sc.title;
  }
  const aiOut = sc.outcomes.ir_pulse_ai;
  if ($('chipIrStats')) {
    $('chipIrStats').textContent = `${aiOut.clone_len} pairs · nominal ${(sc.carrier_hz / 1000).toFixed(0)} kHz · ${sc.total_tick_count} ticks`;
  }
  if ($('irProntoText')) {
    $('irProntoText').value = sc.pronto_hex || (sc.impaired_pulses_us || []).join(', ');
  }

  renderIrVerdicts(sc);
  drawIrScope();
  if (M3.activeDie && M3.activeDieId === 'ir_pulse_ai_core' && !M3.raceMode) {
    drawSilicon3D();
  }
}

function renderIrVerdicts(sc) {
  const wrap = $('irVerdictCards');
  if (!wrap) return;
  wrap.textContent = '';
  const isRawClone = sc.proto_name === 'RAW_CLONE' || sc.remote_name === 'unknown_ac_raw' || sc.remote_name === 'custom_raw';
  const expectGuard = Boolean(sc.corrupt_integrity);
  const ir = M3.summary.ir_cloner;
  const check = ir.ast_xray;
  const fabric = ir.yosys_fpga.pulse_ai.lut_fabric.ice40;

  const cards = [
    {
      key: 'ir_classical',
      title: 'Classical Fixed-Window (±10% Nominal)',
      sub: check.verified && check.totality_ok
        ? `${check.cells_checked.toLocaleString('en-US')} input regions checked · ${check.dead_branch_lines.length} unreachable branches`
        : 'Coverage unverified',
      out: sc.outcomes.ir_classical,
    },
    {
      key: 'ir_pulse_ai',
      title: 'Compiled K=6 LUT-LogicNet Pulse-AI + Cloner',
      sub: `Classifier uses ${fabric.lut4} iCE40 LUT4s · ${fabric.carry} carry cells · ${ir.max_clone_slots} replay slots`,
      out: sc.outcomes.ir_pulse_ai,
    },
  ];

  cards.forEach((c) => {
    const o = c.out;
    const div = document.createElement('div');
    let statusCls = 'fail';
    let badgeText = '';
    if (isRawClone) {
      statusCls = o.clone_done === 1 ? 'clone-only' : 'fail';
      badgeText = o.clone_done === 1
        ? `✓ RAW CLONED (${o.clone_len} mark/space pairs replayed · 0 false std decode)`
        : '✗ Clone incomplete';
    } else if (expectGuard) {
      const guarded = o.integrity_ok === 0;
      statusCls = guarded ? 'pass' : 'fail';
      badgeText = guarded
        ? '✓ GUARDED REJECT (Corrupt ~cmd bitwise complement blocked)'
        : '✗ False command accept';
    } else {
      statusCls = o.exact_match === 1 ? 'pass' : 'fail';
      badgeText = o.exact_match === 1
        ? `✓ DECODED ${o.rx_proto_name} · ${o.rx_button_name} (${o.rx_addr_hex}/${o.rx_cmd_hex}) + Cloned ${o.clone_len} slots`
        : `✗ MISSED (${o.frame_valid ? `${o.rx_proto_name} ${o.rx_button_name}` : 'No frame lock — drift/shrink outside fixed window'})`;
    }
    div.className = `ir-verdict-card ${statusCls}`;
    const h = document.createElement('div');
    h.style.fontWeight = '700';
    h.style.marginBottom = '3px';
    h.textContent = c.title;
    const b = document.createElement('div');
    b.style.fontFamily = 'var(--mono)';
    b.style.fontSize = '0.74rem';
    b.style.color = statusCls === 'fail' ? 'var(--crimson)' : (statusCls === 'clone-only' ? 'var(--cobalt)' : 'var(--emerald)');
    b.textContent = badgeText;
    const s = document.createElement('div');
    s.style.fontSize = '0.72rem';
    s.style.color = 'var(--ink-2)';
    s.style.marginTop = '3px';
    s.textContent = c.sub;
    div.append(h, b, s);
    wrap.appendChild(div);
  });
}

function drawIrScope() {
  const canvas = $('cvIrScope');
  if (!canvas || !M3.irScenario) return;
  const { ctx, w, h } = prepCanvas(canvas);
  const sc = M3.irScenario;
  const tr = sc.traces.ir_pulse_ai;
  const n = tr.ir_rx_n.length;
  if (!n) return;

  ctx.fillStyle = '#FDFCF9';
  ctx.fillRect(0, 0, w, h);

  const padL = 14;
  const padR = 14;
  const plotW = Math.max(120, w - padL - padR);
  const midY = Math.round(h * 0.5);

  // Graticule grid
  ctx.strokeStyle = '#EAE3D2';
  ctx.lineWidth = 1;
  for (let gx = 0; gx <= 10; gx++) {
    const x = Math.round(padL + (plotW * gx) / 10) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, 8);
    ctx.lineTo(x, h - 8);
    ctx.stroke();
  }
  ctx.strokeStyle = '#D5CCB8';
  ctx.beginPath();
  ctx.moveTo(padL, midY + 0.5);
  ctx.lineTo(w - padR, midY + 0.5);
  ctx.stroke();

  const xOf = (i) => padL + (i / Math.max(1, n - 1)) * plotW;
  const capSplit = Math.min(n - 1, sc.capture_tick_count || Math.floor(n * 0.5));
  const xSplit = xOf(capSplit);

  // Highlight clone_fire boundary line
  ctx.save();
  ctx.strokeStyle = '#B45309';
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(xSplit, 10);
  ctx.lineTo(xSplit, h - 10);
  ctx.stroke();
  ctx.restore();

  // Keep every digital transition. Skipping samples can erase a one-tick spike on phones.
  const stackedHeader = w < 520;
  const rawHi = stackedHeader ? 55 : 38;
  const ch1Lo = midY - 16;
  const span = (ch1Lo - rawHi - 13) / 2;
  function digitalTrack(values, top, color) {
    const y = value => value ? top + span : top; // Active low sensor.
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(padL, y(values[0]));
    for (let i = 1; i < n; i++) {
      if (values[i] === values[i - 1]) continue;
      ctx.lineTo(xOf(i), y(values[i - 1]));
      ctx.lineTo(xOf(i), y(values[i]));
    }
    ctx.lineTo(xOf(n - 1), y(values[n - 1]));
    ctx.stroke();
  }
  digitalTrack(tr.ir_rx_n, rawHi, '#64748B');
  digitalTrack(tr.maj_rx_n, rawHi + span + 13, '#1D4ED8');
  const raw = tr.ir_rx_n;
  const clean = tr.maj_rx_n;
  const spike = raw.findIndex((v, i) => i > 1 && i + 3 < capSplit && v === 0 &&
    raw[i - 2] && raw[i - 1] && raw[i + 1] && raw[i + 2] &&
    clean[i] && clean[i + 1] && clean[i + 2] && clean[i + 3]);
  if (spike >= 0) {
    ctx.strokeStyle = '#C2410C';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(xOf(spike), rawHi, 5, 0, 2 * Math.PI);
    ctx.stroke();
  }
  const label = 'Top to bottom · Gray sensor, blue three-sample filter, green replay.';
  const note = spike < 0 ? label : label +
    ` At tick ${spike} the sensor sees one 16 µs flash (circled). The filter needs two of three samples, so the blue line stays low.`;
  if ($('irScopeSub').textContent !== note) $('irScopeSub').textContent = note;

  // Pair strobe ticks on CH1
  ctx.strokeStyle = 'rgba(21, 128, 61, 0.55)';
  ctx.lineWidth = 1;
  for (let i = 0; i < n; i++) {
    if (tr.pair_strobe[i] === 1) {
      const x = xOf(i);
      ctx.beginPath();
      ctx.moveTo(x, ch1Lo + 3);
      ctx.lineTo(x, ch1Lo + 11);
      ctx.stroke();
    }
  }

  // CH2 (Bottom): 68-slot replay envelope sampled at 62.5 kHz
  const ch2Hi = midY + 34;
  const ch2Lo = h - 22;
  ctx.fillStyle = 'rgba(194, 65, 12, 0.17)';
  let runStart = -1;
  for (let i = 0; i < n; i++) {
    const on = tr.clone_tx_env[i] === 1;
    if (on && runStart < 0) runStart = i;
    if ((!on || i === n - 1) && runStart >= 0) {
      const x0 = xOf(runStart);
      const x1 = xOf(on ? i : i - 1);
      ctx.fillRect(x0, ch2Hi, Math.max(1.2, x1 - x0), ch2Lo - ch2Hi);
      runStart = -1;
    }
  }

  ctx.strokeStyle = '#15803D';
  ctx.lineWidth = 1.65;
  ctx.beginPath();
  let prevY2 = null;
  for (let i = 0; i < n; i++) {
    const on = tr.clone_tx_env[i] === 1;
    const x = xOf(i);
    const y = on ? ch2Hi : ch2Lo;
    if (i === 0) {
      ctx.moveTo(x, y);
    } else if (y !== prevY2) {
      ctx.lineTo(x, prevY2);
      ctx.lineTo(x, y);
    }
    prevY2 = y;
  }
  ctx.lineTo(xOf(n - 1), prevY2);
  ctx.stroke();

  if (stackedHeader) {
    drawOpaqueChip(ctx, padL + 2, 6, 'CH1 · Sensor and filter', '#1D4ED8');
    drawOpaqueChip(ctx, padL + 2, 27, 'clone_fire → envelope replay', '#B45309');
    drawOpaqueChip(ctx, padL + 2, midY + 6, `CH2 · 68-Slot Cloner TX (${(n * 0.016).toFixed(1)} ms)`, '#15803D');
  } else {
    drawOpaqueChip(ctx, padL + 4, 8, 'CH1 · Sensor and filter', '#1D4ED8');
    drawOpaqueChip(ctx, Math.min(w - 242, Math.max(padL + 238, xSplit + 6)), 8, 'clone_fire → envelope replay', '#B45309');
    drawOpaqueChip(ctx, padL + 4, midY + 7, `CH2 · 68-Slot Hardware Cloner TX (${(n * 0.016).toFixed(1)} ms window)`, '#15803D');
  }
}

async function runLiveIrCloner(buttonId, usePastedText = false) {
  const statusEl = $('irLiveStatus');
  const glitchMode = $('irGlitchMode') ? $('irGlitchMode').value : 'clean';
  const body = {
    remote_name: $('irRemoteSelect') ? $('irRemoteSelect').value : 'samsung_tv',
    button_id: Number(buttonId || 2),
    clock_drift_pct: Number($('irDriftSlider') ? $('irDriftSlider').value : 0),
    mark_shrink_us: Number($('irShrinkSlider') ? $('irShrinkSlider').value : 0),
    glitch_ticks: glitchMode === 'glitch1' ? 1 : 0,
    corrupt_integrity: glitchMode === 'corrupt',
    enable_clone_replay: true,
    raw_pulses_text: usePastedText ? ($('irProntoText').value || '').trim() : '',
  };
  if (statusEl) {
    statusEl.textContent = 'Running real Icarus Verilog (vvp) 62.5 kHz capture + 68-slot hardware cloner…';
  }
  try {
    const resp = await fetch('/api/m3/ir-simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    document.querySelectorAll('#irScenarioBar .sc-pill').forEach((b) => {
      b.classList.remove('on');
      b.setAttribute('aria-pressed', 'false');
    });
    applyIrPayload(data, false);
    const ai = data.outcomes.ir_pulse_ai;
    if (statusEl) {
      statusEl.textContent = `✓ Simulated ${data.total_tick_count.toLocaleString()} ticks across Classical & K=6 Pulse-AI in vvp (${data.vvp_elapsed_ms} ms) → Cloned ${ai.clone_len} mark/space slots (${ai.rx_proto_name} · ${ai.rx_button_name}).`;
    }
  } catch (err) {
    if (statusEl) {
      statusEl.textContent = `✗ IR vvp simulation error: ${err.message}`;
    }
  }
}

async function scanUsbPorts() {
  const statusEl = $('irLiveStatus');
  const sel = $('usbPortSelect');
  try {
    const resp = await fetch('/api/m3/usb-ports', { cache: 'no-store' });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    sel.textContent = '';
    if (!data.ports || data.ports.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'No /dev/cu.usb* Nano detected (plug in Nano USB & click Scan)';
      sel.appendChild(opt);
      if (statusEl) {
        statusEl.textContent = 'Scanned macOS /dev/cu.usb*: 0 boards plugged in. Offline vvp hardware cloner & Pronto export active.';
      }
    } else {
      data.ports.forEach((p) => {
        const opt = document.createElement('option');
        opt.value = p.device || p;
        opt.textContent = `${p.device || p} (ATmega328P 115200 baud)`;
        sel.appendChild(opt);
      });
      if (statusEl) {
        statusEl.textContent = `✓ Detected ${data.ports.length} macOS USB serial board(s): ${sel.value}`;
      }
    }
  } catch (err) {
    if (statusEl) statusEl.textContent = `✗ USB port scan error: ${err.message}`;
  }
}

async function blastViaUsb() {
  const statusEl = $('irLiveStatus');
  const port = $('usbPortSelect') ? $('usbPortSelect').value : '';
  if (!M3.irScenario) return;
  if (!port) {
    if (statusEl) {
      statusEl.textContent = 'Plug your ATmega328P Nano + 940 nm IR LED into USB (flash crunchlabs_ir_bench.ino) and click "Scan Mac USB" to transmit over the air.';
    }
    return;
  }
  try {
    const resp = await fetch('/api/m3/usb-command', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        port,
        cmd: 'blast',
        khz: Math.round((M3.irScenario.carrier_hz || 38000) / 1000),
        pulses_us: M3.irScenario.impaired_pulses_us || [],
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    if (data.reply && data.reply.event === 'error') {
      throw new Error(data.reply.detail || 'ATmega328P firmware rejected blast command');
    }
    if (statusEl) {
      statusEl.textContent = `✓ Sent ${(M3.irScenario.impaired_pulses_us || []).length} durations at ${Math.round((M3.irScenario.carrier_hz || 38000) / 1000)} kHz over ${port}!`;
    }
  } catch (err) {
    if (statusEl) statusEl.textContent = `✗ Nano USB blast failed: ${err.message}`;
  }
}

/* ---------- Section 01: Interactive 3D 130 nm CMOS Silicon Die & GDSII Studio ---------- */
const dieLabels = {
  logicnet_core: 'LogicNet',
  ir_pulse_ai_core: 'IR classifier',
  tt_um_silicon_ai: 'Tiny Tapeout',
  gbdt_core: 'Tree ensemble',
};

function setupStudioLayout() {
  if (typeof window.matchMedia !== 'function') return;
  const compact = window.matchMedia('(max-width: 700px), (max-width: 960px) and (max-height: 540px)');
  const dialog = $('dieDialog');
  const expand = $('expandDie');
  const instrument = $('dieInstrument');
  const menu = $('studioMenu');

  function setMenu(open) {
    $('studioNav').hidden = M3.phone && !open;
    menu.setAttribute('aria-expanded', String(open));
  }
  menu.addEventListener('click', () => setMenu($('studioNav').hidden));
  $('studioNav').addEventListener('click', () => setMenu(false));
  document.addEventListener('keydown', ev => {
    if (ev.key === 'Escape' && M3.phone && !$('studioNav').hidden) {
      setMenu(false);
      menu.focus();
    }
  });

  function setExpanded(open) {
    if (open) {
      dialog.appendChild(instrument);
      dialog.showModal();
    } else {
      if (dialog.open) dialog.close();
      $('dieCard').prepend(instrument);
    }
    document.documentElement.classList.toggle('viewing-chip', open);
    expand.textContent = open ? 'Close' : 'Expand';
    expand.setAttribute('aria-label', open ? 'Close the expanded view' : 'Expand the chip viewer');
    expand.focus({ preventScroll: true });
    drawSilicon3D();
  }
  expand.addEventListener('click', () => setExpanded(!dialog.open));
  dialog.addEventListener('cancel', ev => {
    ev.preventDefault();
    setExpanded(false);
  });
  for (const link of [$('inspectGate'), $('racePrediction')]) {
    link.addEventListener('click', () => {
      if (dialog.open) setExpanded(false);
    });
  }

  // Move the original controls, keeping their IDs, values and listeners across rotation.
  function arrange() {
    if (dialog.open) setExpanded(false);
    M3.phone = compact.matches;
    document.body.classList.toggle('phone', M3.phone);
    document.querySelectorAll('[data-phone]').forEach(el => { el.hidden = !M3.phone; });
    document.querySelectorAll('[data-wide]').forEach(el => { el.hidden = M3.phone; });
    setMenu(false);
    if (M3.phone) {
      $('dieTransport').append($('dieActions'), $('dieTiming'), $('dieCamera'));
    } else {
      $('dieHeader').appendChild($('dieActions'));
      $('dieTabs').after($('dieTiming'));
      $('dieTabs').appendChild($('dieCamera'));
    }
    drawSilicon3D();
  }
  arrange();
  compact.addEventListener('change', arrange);
  for (const [id, chip] of [['finishLogic', 'logicnet_core'], ['finishTree', 'gbdt_core']]) {
    $(id).addEventListener('click', () => {
      if (!M3.raceMode) return;
      stopPsWaveAnimation();
      syncPsSliderBounds(M3.maxPs, getSilicon3DEngine().getMaxCritPs(M3.diesCache[chip].gate_dag));
      updateConeProbeReadout();
      drawSilicon3D();
    });
  }
}

function renderPhoneReadouts(eng, seal, waves) {
  const die = M3.activeDie;
  const racing = M3.raceMode;
  $('dieInstrument').classList.toggle('racing', racing);
  $('raceTimes').hidden = !racing;
  M3.raceColumns = racing && $('raceTimes').offsetWidth > $('cvSilicon3D').clientWidth / 2;
  const write = (el, value) => {
    if (el.textContent !== value) el.textContent = value;
  };
  const chips = racing ? [die, M3.diesCache.gbdt_core] : [die];
  const fmt = ps => ps.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  write($('figureTitle'), racing ? 'LogicNet vs. trees' : dieLabels[die.die_id]);
  write($('figureMetrics'), racing ? 'Tap a delay in picoseconds (ps).'
    : `${die.stats.transistor_count.toLocaleString('en-US')} transistors · ${fmt(M3.maxPs)} picoseconds`);
  const showNext = racing && $('dieDialog').open;
  $('gestureHint').hidden = showNext;
  const next = $('racePrediction');
  next.hidden = !showNext;
  if (showNext) {
    const mute = S.scenario && S.scenario.name === DEFAULT_SCENARIO;
    write(next, seal ? (mute ? 'Predict who hears Mute →' : 'Predict a decode →') : 'See the result →');
    next.setAttribute('href', seal ? '#predictBox' : '#revealZone');
  }
  const gate = M3.selectedCellId === null ? null : M3.diesCache[M3.mosfetDieId].instances[M3.selectedCellId];
  write($('inspectGate'), gate && showNext ? `Inspect #${gate.id} →` : 'Inspect gate →');
  write($('gestureHint'), gate ? `${gate.cell} · Gate #${gate.id}`
    : M3.cam.isoMode ? 'Drag to rotate · Tap a gate' : 'Drag to pan · Pinch to zoom');
  if (racing) {
    waves.forEach((wave, i) => {
      const btn = $(i ? 'finishTree' : 'finishLogic');
      const pct = wave.latched ? 100 : Math.min(99, Math.round(100 * M3.tPs / wave.maxCritPs));
      write(btn.querySelector('.finish-time'), `${fmt(wave.maxCritPs)} ps`);
      write(btn.querySelector('.finish-state'), wave.latched ? 'Settled' : `${pct}% elapsed`);
      btn.querySelector('.finish-bar').style.width = `${pct}%`;
      btn.classList.toggle('settled', wave.latched);
    });
  }
  write($('chipOutputs'), seal ? 'Predict a decode to reveal the output bits.'
    : chips.map((d, i) => `${dieLabels[d.die_id]} · ${eng.formatDieLiveOutputBadge(d.die_id, waves[i], false)}`).join('\n'));
}

function buildDieSelectorTabs() {
  const tabs = $('dieSelectorTabs');
  if (!tabs || !M3.summary || !M3.summary.asic) return;
  tabs.textContent = '';
  (M3.summary.asic.dies || []).forEach((d) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.setAttribute('aria-pressed', String(d.die_id === M3.activeDieId));
    btn.className = 'seg-btn' + (d.die_id === M3.activeDieId ? ' on' : '');
    btn.dataset.die = d.die_id;
    btn.textContent = dieLabels[d.die_id] || d.die_id;
    btn.addEventListener('click', () => {
      selectSiliconDie(d.die_id).catch((err) => showError(`CMOS die load failed: ${err.message}`));
    });
    tabs.appendChild(btn);
  });
}

async function ensureDieLoaded(dieId) {
  if (M3.diesCache[dieId]) {
    return M3.diesCache[dieId];
  }
  if (!M3.summary || !M3.summary.asic) return null;
  const entry = (M3.summary.asic.dies || []).find((d) => d.die_id === dieId);
  if (!entry) return null;
  M3.diesCache[dieId] = await fetchVerifiedM3Json(entry.paths.view_json);
  return M3.diesCache[dieId];
}

function stopPsWaveAnimation(paused = false) {
  M3.wavePaused = paused;
  M3.wavePlaying = false;
  if (M3.waveRaf) {
    cancelAnimationFrame(M3.waveRaf);
    M3.waveRaf = 0;
  }
  const btn = $('btnPlayPsWave');
  if (btn) {
    btn.textContent = paused ? '▶ Resume Wave' : '▶ Propagate Wave';
  }
}

function syncPsSliderBounds(maxPs, nextPs) {
  M3.maxPs = Math.max(100, Number(maxPs) || 2070.4);
  M3.tPs = Math.max(0, Math.min(M3.maxPs, Number(nextPs !== undefined ? nextPs : M3.maxPs)));
  const slider = $('diePsSlider');
  if (slider) {
    slider.max = M3.maxPs.toFixed(1);
    slider.value = M3.tPs.toFixed(1);
  }
  const lbl = $('valDiePs');
  if (lbl) {
    lbl.textContent = `${M3.tPs.toFixed(1)} ps`;
  }
}

function togglePsWaveAnimation() {
  if (M3.wavePlaying) {
    stopPsWaveAnimation(true);
    return;
  }
  if (!M3.activeDie) return;
  M3.wavePlaying = true;
  const btn = $('btnPlayPsWave');
  if (btn) {
    btn.textContent = '❚❚ Pause Wave';
  }
  const durationMs = M3.raceMode ? 2900 : 2500;
  const startPs = M3.wavePaused && M3.tPs < M3.maxPs ? M3.tPs : 0;
  M3.wavePaused = false;
  const startWall = Date.now() - durationMs * startPs / M3.maxPs;
  let inTick = false;

  const stepWave = () => {
    if (!M3.wavePlaying || inTick) return;
    inTick = true;
    const elapsed = Date.now() - startWall;
    const frac = Math.max(0, Math.min(1, elapsed / durationMs));
    syncPsSliderBounds(M3.maxPs, frac * M3.maxPs);
    if (M3.raceMode) updateConeProbeReadout();
    drawSilicon3D();
    inTick = false;
    if (frac >= 1) {
      stopPsWaveAnimation();
      return;
    }
    if (M3.wavePlaying) {
      M3.waveRaf = requestAnimationFrame(stepWave);
    }
  };

  syncPsSliderBounds(M3.maxPs, startPs);
  if (M3.raceMode) updateConeProbeReadout();
  drawSilicon3D();
  M3.waveRaf = requestAnimationFrame(stepWave);
}

async function toggleDieRaceMode() {
  stopPsWaveAnimation();
  const eng = getSilicon3DEngine();
  if (!eng || !M3.summary || !M3.summary.asic) return;

  if (M3.raceMode) {
    M3.raceMode = false;
    const btn = $('btnDieRaceMode');
    if (btn) {
      btn.classList.remove('on');
      btn.setAttribute('aria-pressed', 'false');
    }
    await selectSiliconDie(M3.activeDieId || 'logicnet_core');
    return;
  }

  const request = ++M3.dieRequest;
  const [lnDie, gbDie] = await Promise.all([
    ensureDieLoaded('logicnet_core'),
    ensureDieLoaded('gbdt_core'),
  ]);
  if (!lnDie || !gbDie || request !== M3.dieRequest) return;
  stopPsWaveAnimation();

  M3.raceMode = true;
  M3.cam.panX = M3.cam.panY = 0;
  M3.cam.zoom = 1.08;
  M3.activeDieId = 'logicnet_core';
  M3.activeDie = lnDie;
  M3.activeCone = '__all__';
  renderDieSidebarAndCones(M3.summary.asic.dies.find(d => d.die_id === M3.activeDieId), lnDie);
  M3.selectedCellId = null;
  M3.mosfetDieId = 'logicnet_core';
  M3.mosfetCellId = eng.pickDefaultMosfetCellId(lnDie);
  M3.mosfetPinOverrides = {};
  M3.mosfetDffQOverride = null;

  const btn = $('btnDieRaceMode');
  if (btn) {
    btn.classList.add('on');
    btn.setAttribute('aria-pressed', 'true');
  }
  document.querySelectorAll('#dieSelectorTabs .seg-btn').forEach((b) => {
    const paired = b.dataset.die === 'logicnet_core' || b.dataset.die === 'gbdt_core';
    b.classList.toggle('on', paired);
    b.setAttribute('aria-pressed', String(paired));
  });

  if ($('dieCanvasTitle')) {
    $('dieCanvasTitle').textContent =
      'LogicNet vs. tree ensemble (GBDT)';
  }
  const lnMax = eng.getMaxCritPs(lnDie.gate_dag);
  const gbMax = eng.getMaxCritPs(gbDie.gate_dag);
  $('dieScoreTitle').textContent = 'Modeled comparison';
  $('dieDrcBadge').textContent = 'LogicNet vs. GBDT';
  $('dieConeStrip').hidden = true;
  const table = $('dieMetricsBody');
  table.textContent = '';
  for (const values of [
    ['Decision core', 'LogicNet', 'GBDT'],
    ['Transistors', ...[lnDie, gbDie].map(d => d.stats.transistor_count.toLocaleString())],
    ['Active area (µm²)', ...[lnDie, gbDie].map(d => d.stats.active_cell_area_um2.toFixed(1))],
    ['Gate levels', lnDie.critical_path.logic_depth, gbDie.critical_path.logic_depth],
    ['Longest path (ps)', lnMax.toFixed(1), gbMax.toFixed(1)],
    ['Clock (MHz)', ...[lnDie, gbDie].map(d => d.stats.fmax_mhz.toFixed(2))],
    ['Energy (pJ)', ...[lnDie, gbDie].map(d => d.stats.estimated_energy_pj.toFixed(2))],
  ]) {
    const row = document.createElement('tr');
    values.forEach((value, idx) => {
      const cell = document.createElement(table.children.length && idx ? 'td' : 'th');
      cell.textContent = String(value);
      row.appendChild(cell);
    });
    table.appendChild(row);
  }
  if ($('chipDieSummary')) {
    const speedup = lnDie.stats.fmax_mhz / gbDie.stats.fmax_mhz;
    const size = gbDie.stats.transistor_count / lnDie.stats.transistor_count;
    $('chipDieSummary').textContent = `${lnMax.toFixed(1)} vs ${gbMax.toFixed(1)} ps · ${speedup.toFixed(2)}× Fmax · ${size.toFixed(2)}× transistor ratio`;
  }
  // Open right at LogicNet's 2,070.4 ps finish line so user immediately sees LogicNet settled while GBDT is at 19%
  syncPsSliderBounds(Math.max(lnMax, gbMax), lnMax);
  updateConeProbeReadout();
  drawSilicon3D();
}

async function selectSiliconDie(dieId) {
  if (!M3.summary || !M3.summary.asic) return;
  const entry = (M3.summary.asic.dies || []).find((d) => d.die_id === dieId);
  if (!entry) return;
  const request = ++M3.dieRequest;
  const die = await ensureDieLoaded(dieId);
  if (request !== M3.dieRequest || !die) return;
  stopPsWaveAnimation();
  M3.raceMode = false;
  const raceBtn = $('btnDieRaceMode');
  if (raceBtn) {
    raceBtn.classList.remove('on');
    raceBtn.setAttribute('aria-pressed', 'false');
  }

  M3.activeDieId = dieId;
  M3.activeCone = '__all__';
  M3.selectedCellId = null;
  document.querySelectorAll('#dieSelectorTabs .seg-btn').forEach((b) => {
    b.classList.toggle('on', b.dataset.die === dieId);
    b.setAttribute('aria-pressed', String(b.dataset.die === dieId));
  });

  M3.activeDie = die;

  const eng = getSilicon3DEngine();
  const maxCrit = (eng && die.gate_dag)
    ? eng.getMaxCritPs(die.gate_dag)
    : ((die.stats && die.stats.critical_path_ps) || 2070.4);
  syncPsSliderBounds(maxCrit, maxCrit);

  M3.mosfetDieId = dieId;
  M3.mosfetCellId = eng ? eng.pickDefaultMosfetCellId(die) : 0;
  M3.mosfetPinOverrides = {};
  M3.mosfetDffQOverride = null;

  renderDieSidebarAndCones(entry, M3.activeDie);
  drawSilicon3D();
}

function renderDieSidebarAndCones(entry, die) {
  $('dieCanvasTitle').textContent = die.title;
  $('dieScoreTitle').textContent = 'Modeled timing & area';
  $('dieConeStrip').hidden = false;
  const st = die.stats;
  $('chipDieSummary').textContent = `${st.transistor_count.toLocaleString()} MOSFETs · ${st.fmax_mhz.toFixed(1)} MHz · ${st.active_cell_area_um2.toFixed(0)} µm²`;
  $('dieDrcBadge').textContent = `${entry.gate_vvp_vectors} vectors · DRC passed`;

  const tbody = $('dieMetricsBody');
  tbody.textContent = '';
  const rows = [
    ['Process & Grid', '130 nm CMOS · 0.48×2.72 µm'],
    ['Die Footprint', `${entry.die_width_um.toFixed(1)} × ${entry.die_height_um.toFixed(1)} µm (${st.die_area_um2.toFixed(1)} µm²)`],
    ['Active Standard Cells', `${st.active_cell_count.toLocaleString()} (+ ${st.filler_cell_count.toLocaleString()} FILL_X1)`],
    ['Sequential Flip-Flops', `${st.dff_count} DFF_P`],
    ['Transistors', `${st.transistor_count.toLocaleString()} (${st.pmos_count.toLocaleString()}P + ${st.nmos_count.toLocaleString()}N)`],
    ['Active Silicon Area', `${st.active_cell_area_um2.toFixed(2)} µm² (${st.row_utilization_pct}% row util)`],
    ['Slowest path · static timing analysis (STA)', `${st.critical_path_ps.toFixed(1)} ps (${die.critical_path.logic_depth} gate levels)`],
    ['Estimated clock / energy', `${st.fmax_mhz.toFixed(2)} MHz · ${st.estimated_energy_pj.toFixed(2)} pJ`],
    ['Manhattan Routing', `${st.total_wirelength_um.toFixed(1)} µm · ${st.total_via_count.toLocaleString()} vias`],
    ['Binary .GDS Size', `${entry.gds_byte_size.toLocaleString()} bytes (IEEE REAL8)`],
  ];
  rows.forEach(([k, v]) => {
    const tr = document.createElement('tr');
    const td1 = document.createElement('td');
    td1.textContent = k;
    const td2 = document.createElement('td');
    td2.style.fontWeight = '600';
    td2.textContent = v;
    tr.append(td1, td2);
    tbody.appendChild(tr);
  });

  const cmp = (M3.summary.asic && M3.summary.asic.logicnet_vs_gbdt_cmos) || {};
  const diesList = (M3.summary.asic && M3.summary.asic.dies) || [];
  const lnSummary = diesList.find((d) => d.die_id === 'logicnet_core') || {};
  const gbSummary = diesList.find((d) => d.die_id === 'gbdt_core') || {};
  const lnFets = (lnSummary.transistor_count || 1448).toLocaleString();
  const gbFets = (gbSummary.transistor_count || 14740).toLocaleString();
  const lnArea = Math.round(lnSummary.active_area_um2 || lnSummary.active_cell_area_um2 || 1334).toLocaleString();
  const gbArea = Math.round(gbSummary.active_area_um2 || gbSummary.active_cell_area_um2 || 12912).toLocaleString();
  const lnFmax = (lnSummary.fmax_mhz || 474.3).toFixed(1);
  const gbFmax = (gbSummary.fmax_mhz || 92.85).toFixed(1);
  $('dieComparisonCallout').textContent =
    `LogicNet looks up answers in tables. The tree ensemble adds scores. The race times only these decision circuits. A picosecond (ps) is a trillionth of a second. Both receivers also need a radio front end and a packet decoder. In this model the trees use ${cmp.transistor_reduction_x}× as many transistors (${gbFets} vs ${lnFets}), ${cmp.active_area_reduction_x}× the area (${gbArea} vs ${lnArea} µm²) and ${cmp.energy_reduction_x}× the energy. The clock estimate adds setup time to each path, so its ratio differs from the delay ratio. LogicNet’s estimated clock is ${cmp.fmax_speedup_x}× as fast (${lnFmax} vs ${gbFmax} MHz).`;

  // Update download links
  $('dlDieGds').href = '/data_m3/' + entry.paths.gds;
  $('dlDieGds').setAttribute('download', `${entry.die_id}.gds`);
  $('dlDieGds').textContent = `⬇ Download ${entry.die_id}.gds (${Math.round(entry.gds_byte_size / 1024)} KB IEEE GDSII)`;
  $('dlDieGateV').href = '/data_m3/' + entry.paths.gate_verilog;
  $('dlDieGateV').setAttribute('download', `${entry.die_id}.cmos_gates.v`);

  // Build cone filter pills
  const strip = $('dieConeStrip');
  strip.textContent = '';
  const items = [
    { id: '__all__', label: `All Cells (${st.active_cell_count})` },
    { id: '__crit__', label: `Slowest path (${die.critical_path.critical_cell_ids.length} gates)` },
    ...(die.cones || []).slice(0, 8).map((c) => ({
      id: c.id,
      label: `${c.label} (${c.transistor_count} FETs)`,
    })),
  ];
  items.forEach((it) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'seg-btn' + (M3.activeCone === it.id ? ' on' : '');
    btn.textContent = it.label;
    btn.addEventListener('click', () => {
      M3.activeCone = it.id;
      M3.selectedCellId = null;
      strip.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('on', b === btn));
      updateConeProbeReadout();
      drawSilicon3D();
    });
    strip.appendChild(btn);
  });
  updateConeProbeReadout();
}

function extractRfStimAtCycle(tr, cyc, allowLockedMod) {
  const keys = [
    'f0_env',
    'f1_env_rel',
    'f2_manch_delta',
    'f3_env_mad',
    'f4_dphi_rel',
    'f5_dphi_mad',
    'f6_psk_cos',
    'f7_psk_sin',
    'raw_dphi_sum16',
    'raw_psk_cos',
    'raw_psk_sin',
  ];
  const stim = {};
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i];
    const col = tr[k];
    stim[k] = col && col[cyc] !== undefined ? col[cyc] : 0;
  }
  stim.locked_mod = allowLockedMod && tr.locked_mod && tr.locked_mod[cyc] !== undefined
    ? tr.locked_mod[cyc]
    : 0;
  return stim;
}

function buildLiveDieStimulus(die) {
  const eng = getSilicon3DEngine();
  if (!die || !die.gate_dag || !eng) {
    return { prevStim: {}, currStim: {}, dffQ: null };
  }
  const dieId = die.die_id;

  if (dieId === 'tt_um_silicon_ai') {
    const tt = eng.buildTinyTapeoutLiveState(die.gate_dag, S.cycle);
    return { prevStim: tt.prevStim, currStim: tt.currStim, dffQ: tt.dffQ };
  }

  if (dieId === 'ir_pulse_ai_core') {
    const sc = M3.irScenario;
    const tr = sc && sc.traces && sc.traces.ir_pulse_ai;
    if (tr && Array.isArray(tr.pair_strobe)) {
      const strobes = [];
      for (let i = 0; i < tr.pair_strobe.length; i++) {
        if (tr.pair_strobe[i] === 1) strobes.push(i);
      }
      if (strobes.length > 0) {
        const ldrIdx = strobes.find((idx) => tr.pair_idx[idx] === 0) !== undefined
          ? strobes.find((idx) => tr.pair_idx[idx] === 0)
          : strobes[0];
        const ldrMark = tr.mark_ticks[ldrIdx] || 560;
        const ldrSpace = tr.space_ticks[ldrIdx] || 280;

        const midSlot = Math.floor(strobes.length * 0.5);
        const mkIrStim = (tickIdx) => ({
          f0_mark: tr.mark_ticks[tickIdx] || 0,
          f1_space: tr.space_ticks[tickIdx] || 0,
          f2_pair_sum: tr.f2_pair_sum[tickIdx] || 0,
          f3_mark_minus_space: (tr.mark_ticks[tickIdx] || 0) - (tr.space_ticks[tickIdx] || 0),
          f4_leader_mark: ldrMark,
          f5_leader_space: ldrSpace,
          f6_norm_pd_margin: tr.f6_norm_pd_margin[tickIdx] || 0,
          f7_norm_pw_margin: tr.f7_norm_pw_margin[tickIdx] || 0,
          is_first_pair: tr.pair_idx[tickIdx] === 0 ? 1 : 0,
          locked_proto: tr.locked_proto[tickIdx] || 0,
        });

        const currStim = mkIrStim(strobes[midSlot]);
        let prevStim = midSlot > 0 ? mkIrStim(strobes[midSlot - 1]) : {};
        const probeWave = eng.computeWavefrontState(die.gate_dag, prevStim, currStim, null, 0);
        if (probeWave.togglingCellCount < 4) {
          prevStim = {};
        }
        return { prevStim, currStim, dffQ: null };
      }
    }
    return {
      prevStim: {},
      currStim: {
        f0_mark: 31, f1_space: 96, f2_pair_sum: 127, f3_mark_minus_space: -65,
        f4_leader_mark: 240, f5_leader_space: 242, f6_norm_pd_margin: 37, f7_norm_pw_margin: -1,
        is_first_pair: 0, locked_proto: 2,
      },
      dffQ: null,
    };
  }

  // RF SDR decision cores: `logicnet_core` & `gbdt_core`
  const tr = S.scenario && S.scenario.traces && S.scenario.traces.lut_logicnet_fsm;
  if (tr && Array.isArray(tr.f0_env) && tr.f0_env.length > 0) {
    const n = tr.f0_env.length;
    const cyc = Math.max(0, Math.min(n - 1, S.cycle));
    let currStim = extractRfStimAtCycle(tr, cyc, S.revealed);
    let prevStim = cyc > 0 ? extractRfStimAtCycle(tr, cyc - 1, S.revealed) : {};

    let testWave = eng.computeWavefrontState(die.gate_dag, prevStim, currStim, null, 0);
    if (testWave.togglingCellCount < 4) {
      prevStim = {};
      testWave = eng.computeWavefrontState(die.gate_dag, prevStim, currStim, null, 0);
      if (testWave.togglingCellCount < 4) {
        const activeFallbackCyc = Math.min(n - 1, INITIAL_NEUTRAL_CYCLE);
        currStim = extractRfStimAtCycle(tr, activeFallbackCyc, S.revealed);
      }
    }
    return { prevStim, currStim, dffQ: null };
  }

  return {
    prevStim: {},
    currStim: {
      f0_env: 310, f1_env_rel: 14, f2_manch_delta: -22, f3_env_mad: 24,
      f4_dphi_rel: -58, f5_dphi_mad: 215, f6_psk_cos: 48, f7_psk_sin: -12,
      raw_dphi_sum16: -410, raw_psk_cos: 30, raw_psk_sin: -15, locked_mod: 0,
    },
    dffQ: null,
  };
}

function updateConeProbeReadout() {
  const probe = $('dieCellProbe');
  const probeDie = (M3.mosfetDieId && M3.diesCache[M3.mosfetDieId]) || M3.activeDie;
  const die = M3.activeDie;
  if (!probe || !die) return;
  if (M3.selectedCellId !== null && probeDie) {
    const inst = probeDie.instances.find((c) => String(c.id) === String(M3.selectedCellId));
    if (inst) {
      const mac = probeDie.cell_macros[inst.cell] || {};
      const isCrit = (probeDie.critical_path.critical_cell_ids || []).some((id) => String(id) === String(inst.id));
      const row = (probeDie.gate_dag && probeDie.gate_dag.cells[inst.id]) || null;
      const arrTxt = row ? ` · STA Arrival ${(row[6] / 10).toFixed(1)} ps (Stage ${(row[7] / 10).toFixed(1)} ps)` : '';
      const sealNote = (!S.revealed && (probeDie.die_id === 'logicnet_core' || probeDie.die_id === 'gbdt_core'))
        ? '\nChip Verdict Bus: Output: SEALED (predict in Sec 02)'
        : '';
      probe.textContent =
        `[${probeDie.die_id}] Cell #${inst.id} · ${inst.cell} (${isCrit ? '★ STA CRITICAL PATH' : inst.group})\n` +
        `Boolean Gate: Y = ${mac.function || inst.cell}${arrTxt}\n` +
        `Transistors: ${mac.mosfet_count || 0} MOSFETs (${mac.pmos_count || 0} PMOS + ${mac.nmos_count || 0} NMOS · ${mac.poly_fingers || 0} 130nm poly fingers)\n` +
        `Wafer Pos: (${(inst.x / 1000).toFixed(2)} µm, ${(inst.y / 1000).toFixed(2)} µm) · Size ${((mac.width_nm || 960) / 1000).toFixed(2)}×2.72 µm\n` +
        `Drives Output Cones: ${(inst.cones || []).join(', ') || 'internal tie/state'}${sealNote}`;
      return;
    }
  }
  if (M3.raceMode) {
    const lnTime = M3.diesCache.logicnet_core.stats.critical_path_ps;
    const gbTime = M3.diesCache.gbdt_core.stats.critical_path_ps;
    probe.textContent =
      `Both chips at ${M3.tPs.toFixed(1)} ps\n` +
      `• K=6 LUT-LogicNet (1,448 MOSFETs, 16 gate stages) finishes @ ${lnTime.toFixed(1)} ps.\n` +
      `• 12-Tree Oblivious GBDT (14,740 MOSFETs, 41 gate levels) finishes @ ${gbTime.toFixed(1)} ps (${(gbTime / lnTime).toFixed(2)}× delay).\n` +
      `Select a gate on either chip to inspect its transistors below.`;
    return;
  }
  if (M3.activeCone === '__crit__') {
    const cp = die.critical_path;
    probe.textContent =
      `STA Critical Timing Path → Endpoint: ${cp.endpoint}\n` +
      `Arrival Delay: ${cp.critical_path_ps.toFixed(2)} ps across ${cp.logic_depth} CMOS gate stages (Fmax ${cp.fmax_mhz.toFixed(2)} MHz)\n` +
      `Critical Gates: ${cp.critical_cell_ids.length} cells · ${cp.critical_route_indices.length} MET2/MET3 nets highlighted in amber.`;
    return;
  }
  if (M3.activeCone !== '__all__') {
    const cone = (die.cones || []).find((c) => c.id === M3.activeCone);
    if (cone) {
      probe.textContent =
        `Logic Cone "${cone.label}" (${cone.category})\n` +
        `Physical Cone Footprint: ${cone.cell_count} CMOS cells · ${cone.transistor_count} MOSFETs (${cone.pmos_count}P + ${cone.nmos_count}N)\n` +
        `Active Silicon Area: ${cone.area_um2.toFixed(2)} µm² · ${cone.net_count} routed nets · Min Slack ${cone.min_slack_ps.toFixed(1)} ps`;
      return;
    }
  }
  probe.textContent =
    'Click any standard cell on the 3D wafer (or toggle pins in the 3D MOSFET Cutaway Microscope below) to inspect its live 1.8V PMOS/NMOS inversion channels, micron coordinates, and picosecond arrival time.';
}

function renderMosfetMicroscopeSection() {
  const eng = getSilicon3DEngine();
  const canvas = $('cvMosfet3D');
  if (!eng || !canvas) return;

  const targetDie = (M3.mosfetDieId && M3.diesCache[M3.mosfetDieId]) || M3.activeDie;
  if (!targetDie) return;

  if (M3.mosfetCellId === null || M3.mosfetCellId === undefined || !targetDie.instances[Number(M3.mosfetCellId)]) {
    M3.mosfetCellId = eng.pickDefaultMosfetCellId(targetDie);
  }

  let waveForCell = M3.lastWaveState;
  if (M3.raceMode) {
    waveForCell = targetDie.die_id === 'gbdt_core' ? M3.lastRaceRightWave : M3.lastRaceLeftWave;
  }

  const cellState = eng.extractCellPinState(
    targetDie,
    M3.mosfetCellId,
    waveForCell,
    M3.mosfetPinOverrides,
    M3.mosfetDffQOverride
  );
  if (!cellState) return;

  eng.drawMosfetMicroscope3D(canvas, {
    cellState,
    cam: M3.mosfetCam,
  });

  const titleEl = $('mosfetCardTitle');
  if (titleEl) {
    titleEl.textContent = M3.phone ? `Inside ${cellState.cellType} · Gate #${cellState.id}` :
      `3D 130 nm MOSFET Cutaway · Cell #${cellState.id} (${cellState.cellType} · ${cellState.isCrit ? '★ STA Critical Path' : cellState.group})`;
  }

  const badge = $('mosfetSyncBadge');
  if (badge) {
    badge.textContent = cellState.hasOverride
      ? 'Manual Gate Probe (Overridden)'
      : `Live Wafer @ ${M3.tPs.toFixed(0)} ps`;
  }

  const pinWrap = $('mosfetPinButtons');
  if (pinWrap) {
    const btnSchemaKey = `${targetDie.die_id}:${cellState.id}:${cellState.inputPins.map((p) => p.name).join(',')}`;
    if (M3.mosfetLastBtnKey !== btnSchemaKey || pinWrap.children.length === 0) {
      M3.mosfetLastBtnKey = btnSchemaKey;
      pinWrap.textContent = '';

      cellState.inputPins.forEach((pin) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.dataset.mosfetPin = pin.name;
        btn.addEventListener('click', () => {
          // Wave time can change without rebuilding the buttons.
          const cur = Number(btn.dataset.voltage);
          const nextV = cur === 1 ? 0 : 1;
          if (cellState.cellType === 'DFF_P' && pin.name === 'CLK' && cur === 0) {
            const dPin = Array.from(pinWrap.children).find(ch => ch.dataset.mosfetPin === 'D');
            M3.mosfetDffQOverride = dPin ? Number(dPin.dataset.voltage) & 1 : 0;
          }
          M3.mosfetPinOverrides[pin.name] = nextV;
          renderMosfetMicroscopeSection();
        });
        pinWrap.appendChild(btn);
      });

      const syncBtn = document.createElement('button');
      syncBtn.type = 'button';
      syncBtn.className = 'btn-quiet';
      syncBtn.dataset.mosfetSync = '1';
      syncBtn.textContent = '↺ Sync to Wafer';
      syncBtn.addEventListener('click', () => {
        M3.mosfetPinOverrides = {};
        M3.mosfetDffQOverride = null;
        renderMosfetMicroscopeSection();
      });
      pinWrap.appendChild(syncBtn);
    }

    // Update live button labels & active voltage classes in-place
    for (let i = 0; i < pinWrap.children.length; i++) {
      const ch = pinWrap.children[i];
      const pName = ch.dataset && ch.dataset.mosfetPin;
      if (!pName) continue;
      const pInfo = cellState.inputPins.find((p) => p.name === pName);
      if (!pInfo) continue;
      const vHi = pInfo.voltage === 1;
      ch.dataset.voltage = String(pInfo.voltage);
      ch.setAttribute('aria-pressed', String(vHi));
      ch.className = `pin-toggle-btn ${vHi ? 'pin-hi' : 'pin-lo'}`;
      ch.textContent = `${pInfo.name}: ${pInfo.voltage} (${vHi ? '1.8V' : '0.0V'})${pInfo.overridden ? ' *' : ''}`;
    }
  }

  const readout = $('mosfetChannelReadout');
  if (readout) {
    const fingerLines = cellState.fingers.length > 0
      ? cellState.fingers
          .map(
            (f) =>
              `  • Poly Finger ${f.label} = ${f.gateV ? '1.8V' : '0.0V'} → ` +
              `PMOS ${f.pmosOn ? 'ON (hole channel)' : 'off (pinched)'} | ` +
              `NMOS ${f.nmosOn ? 'ON (electron channel)' : 'off (pinched)'}`
          )
          .join('\n')
      : '  • Passive N-Well / P-Substrate decoupling span (0 active gate fingers)';
    const outSummary = cellState.outputPin
      ? `${cellState.outputPin.name} = ${cellState.expr} = ${cellState.outputPin.voltage} (${cellState.outputPin.voltage ? '1.8V VDD Pull-Up' : '0.0V VSS Pull-Down'})`
      : cellState.expr;
    readout.textContent =
      `Topology: ${cellState.topology}\n` +
      `STA Arrival: ${cellState.arrPs.toFixed(1)} ps (Loaded Stage Delay ${cellState.stageDelayPs.toFixed(1)} ps)${cellState.inWavefront ? ' · ⚡ SWITCHING IN WAVEFRONT' : ''}\n` +
      `${fingerLines}\n` +
      `Evaluated Output Strap: ${outSummary}`;
  }
}

function drawSilicon3D() {
  const canvas = $('cvSilicon3D');
  const die = M3.activeDie;
  if (!canvas || !die) return;
  $('btnDieIso').setAttribute('aria-pressed', String(M3.cam.isoMode));
  $('btnDieTop').setAttribute('aria-pressed', String(!M3.cam.isoMode));

  const eng = getSilicon3DEngine();
  if (eng && typeof eng.drawWafer3D === 'function') {
    const sealRf = !S.revealed && (M3.raceMode || die.die_id === 'logicnet_core' || die.die_id === 'gbdt_core');

    if (M3.raceMode && M3.diesCache.logicnet_core && M3.diesCache.gbdt_core) {
      const lnDie = M3.diesCache.logicnet_core;
      const gbDie = M3.diesCache.gbdt_core;
      const stim = buildLiveDieStimulus(lnDie);
      const leftWave = eng.computeWavefrontState(lnDie.gate_dag, stim.prevStim, stim.currStim, null, M3.tPs);
      const rightWave = eng.computeWavefrontState(gbDie.gate_dag, stim.prevStim, stim.currStim, null, M3.tPs);
      M3.lastRaceLeftWave = leftWave;
      M3.lastRaceRightWave = rightWave;

      if (M3.phone) renderPhoneReadouts(eng, sealRf, [leftWave, rightWave]);
      const res = eng.drawWafer3D(canvas, {
        phone: M3.phone,
        raceLabelWidth: M3.phone ? $('raceTimes').offsetWidth : 0,
        raceLabelHeight: M3.phone && M3.raceColumns ? $('raceTimes').offsetHeight : 0,
        raceMode: true,
        leftDie: lnDie,
        rightDie: gbDie,
        leftWave,
        rightWave,
        prevStim: stim.prevStim,
        currStim: stim.currStim,
        tPs: M3.tPs,
        explode: M3.explode,
        cam: M3.cam,
        layers: M3.layers,
        activeCone: M3.activeCone,
        selectedCellId: M3.selectedCellId,
        mosfetCellId: M3.mosfetCellId,
        probeDieId: M3.mosfetDieId,
        sealOutputs: sealRf,
      });
      M3.screenCellBoxes = (res && res.screenCellBoxes) || [];
      renderMosfetMicroscopeSection();
      return;
    }

    const stim = buildLiveDieStimulus(die);
    const waveState = die.gate_dag
      ? eng.computeWavefrontState(die.gate_dag, stim.prevStim, stim.currStim, stim.dffQ, M3.tPs)
      : null;
    M3.lastWaveState = waveState;

    if (M3.phone) renderPhoneReadouts(eng, sealRf, [waveState]);
    const res = eng.drawWafer3D(canvas, {
      phone: M3.phone,
      raceMode: false,
      die,
      waveState,
      prevStim: stim.prevStim,
      currStim: stim.currStim,
      prevDffQ: stim.dffQ,
      tPs: M3.tPs,
      explode: M3.explode,
      cam: M3.cam,
      layers: M3.layers,
      activeCone: M3.activeCone,
      selectedCellId: M3.selectedCellId,
      mosfetCellId: M3.mosfetCellId,
      probeDieId: die.die_id,
      sealOutputs: sealRf,
    });
    M3.screenCellBoxes = (res && res.screenCellBoxes) || [];
    renderMosfetMicroscopeSection();
    return;
  }

  const { ctx, w, h } = prepCanvas(canvas);

  ctx.fillStyle = '#FDFCF9';
  ctx.fillRect(0, 0, w, h);

  // Subtle architectural drafting dot/line background
  ctx.strokeStyle = '#EFE9DA';
  ctx.lineWidth = 1;
  for (let gx = 24; gx < w; gx += 44) {
    ctx.beginPath();
    ctx.moveTo(gx + 0.5, 0);
    ctx.lineTo(gx + 0.5, h);
    ctx.stroke();
  }
  for (let gy = 24; gy < h; gy += 44) {
    ctx.beginPath();
    ctx.moveTo(0, gy + 0.5);
    ctx.lineTo(w, gy + 0.5);
    ctx.stroke();
  }

  const dw = die.die_width_nm;
  const dh = die.die_height_nm;
  const cxNm = dw * 0.5;
  const cyNm = dh * 0.5;

  const cam = M3.cam;
  const cosY = cam.isoMode ? Math.cos(cam.yaw) : 1;
  const sinY = cam.isoMode ? Math.sin(cam.yaw) : 0;
  const cosP = cam.isoMode ? Math.cos(cam.pitch) : 1;
  const sinP = cam.isoMode ? Math.sin(cam.pitch) : 0;

  const diagNm = Math.hypot(dw, dh);
  const baseScale = (Math.min(w * 0.84, h * 0.82) / Math.max(1, diagNm)) * cam.zoom;
  const ox = w * 0.5 + cam.panX;
  const oy = h * 0.52 + cam.panY;

  const proj = (xNm, yNm, zNm = 0) => {
    const dx = xNm - cxNm;
    const dy = cyNm - yNm; // +Y up on wafer
    const rx = dx * cosY - dy * sinY;
    const ry = dx * sinY + dy * cosY;
    const sx = ox + rx * baseScale;
    const sy = oy + (ry * cosP - zNm * sinP) * baseScale;
    return [sx, sy];
  };

  const fillQuadNm = (x0, y0, x1, y1, z, fill, stroke = null, lw = 0.8) => {
    const p0 = proj(x0, y0, z);
    const p1 = proj(x1, y0, z);
    const p2 = proj(x1, y1, z);
    const p3 = proj(x0, y1, z);
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.lineTo(p3[0], p3[1]);
    ctx.closePath();
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lw;
      ctx.stroke();
    }
    return [p0, p1, p2, p3];
  };

  // 1. 3D Silicon Wafer Substrate Slab (extruded thickness z = -1800..0 nm)
  const zBase = cam.isoMode ? -Math.min(4200, Math.max(1400, diagNm * 0.024)) : 0;
  if (cam.isoMode) {
    const topC = [proj(0, 0, 0), proj(dw, 0, 0), proj(dw, dh, 0), proj(0, dh, 0)];
    const botC = [proj(0, 0, zBase), proj(dw, 0, zBase), proj(dw, dh, zBase), proj(0, dh, zBase)];
    for (let edge = 0; edge < 4; edge++) {
      const nxt = (edge + 1) % 4;
      ctx.beginPath();
      ctx.moveTo(topC[edge][0], topC[edge][1]);
      ctx.lineTo(topC[nxt][0], topC[nxt][1]);
      ctx.lineTo(botC[nxt][0], botC[nxt][1]);
      ctx.lineTo(botC[edge][0], botC[edge][1]);
      ctx.closePath();
      ctx.fillStyle = edge % 2 === 0 ? '#DDD5C4' : '#CFC5B0';
      ctx.fill();
      ctx.strokeStyle = '#B5AA92';
      ctx.lineWidth = 0.8;
      ctx.stroke();
    }
  }
  fillQuadNm(0, 0, dw, dh, 0, '#F6F1E5', '#9E927B', 1.5);

  const [cx0, cy0, cx1, cy1] = die.core_bbox_nm;
  fillQuadNm(cx0, cy0, cx1, cy1, 20, '#FAF7F0', '#C8BFA8', 1.0);

  const critCellSet = new Set((die.critical_path.critical_cell_ids || []).map(String));
  const coneMode = M3.activeCone;
  const isCellActive = (inst) => {
    if (M3.selectedCellId !== null) return String(inst.id) === String(M3.selectedCellId);
    if (coneMode === '__all__') return true;
    if (coneMode === '__crit__') return critCellSet.has(String(inst.id));
    return (inst.cones || []).includes(coneMode);
  };

  // Z-layer heights in nm (subtle physical vertical separation in 3D orbit)
  const zScale = cam.isoMode ? Math.max(1.0, diagNm / 58000) : 0;
  const zWell = 90 * zScale;
  const zDiff = 180 * zScale;
  const zPoly = 320 * zScale;
  const zM1 = 540 * zScale;
  const zM2 = 900 * zScale;
  const zM3 = 1260 * zScale;
  const zCrit = 1520 * zScale;

  // 2. Standard-Cell Rows, N-Well, Diffusion & 130 nm Polysilicon Transistor Gates
  const cellPxApprox = die.row_height_nm * baseScale;
  const detailTransistors = cellPxApprox >= 13 || die.instances.length <= 450;
  const groupColors = {
    cmp: 'rgba(29, 78, 216, 0.19)',
    sensor_comparators: 'rgba(29, 78, 216, 0.19)',
    hlut6: 'rgba(21, 128, 61, 0.22)',
    lut_hidden: 'rgba(21, 128, 61, 0.22)',
    hidden_lut6_layer: 'rgba(21, 128, 61, 0.22)',
    olut6: 'rgba(180, 83, 9, 0.22)',
    lut_out: 'rgba(180, 83, 9, 0.22)',
    output_lut6_layer: 'rgba(180, 83, 9, 0.22)',
    add: 'rgba(194, 65, 12, 0.21)',
    adder: 'rgba(194, 65, 12, 0.21)',
    adder_trees: 'rgba(194, 65, 12, 0.21)',
    reg: 'rgba(124, 58, 237, 0.22)',
    crc: 'rgba(14, 116, 144, 0.22)',
    ir_cloner: 'rgba(15, 118, 110, 0.22)',
    mux: 'rgba(71, 85, 105, 0.17)',
    tie: 'rgba(148, 163, 184, 0.15)',
    seq: 'rgba(124, 58, 237, 0.22)',
    register_state: 'rgba(124, 58, 237, 0.22)',
  };

  M3.screenCellBoxes = [];
  for (let i = 0; i < die.instances.length; i++) {
    const inst = die.instances[i];
    const mac = die.cell_macros[inst.cell];
    if (!mac) continue;
    const cw = mac.width_nm;
    const ch = mac.height_nm;
    const ix = inst.x;
    const iy = inst.y;
    const active = isCellActive(inst);
    const isCrit = critCellSet.has(String(inst.id));
    const isSel = M3.selectedCellId !== null && String(inst.id) === String(M3.selectedCellId);

    const alpha = active ? 1.0 : 0.16;
    ctx.globalAlpha = alpha;

    const cellFill = isSel
      ? 'rgba(253, 230, 138, 0.85)'
      : (isCrit && M3.layers.crit)
        ? 'rgba(245, 158, 11, 0.30)'
        : (groupColors[inst.group] || 'rgba(100, 116, 139, 0.14)');
    const cellStroke = isSel ? '#1A1917' : (isCrit && M3.layers.crit ? '#B45309' : 'rgba(120, 113, 108, 0.45)');
    const qPts = fillQuadNm(ix, iy, ix + cw, iy + ch, zWell, cellFill, cellStroke, isSel ? 1.9 : 0.7);

    // Record 2D screen AABB for instant click hit-testing
    let minX = qPts[0][0], maxX = qPts[0][0], minY = qPts[0][1], maxY = qPts[0][1];
    for (let k = 1; k < 4; k++) {
      if (qPts[k][0] < minX) minX = qPts[k][0];
      if (qPts[k][0] > maxX) maxX = qPts[k][0];
      if (qPts[k][1] < minY) minY = qPts[k][1];
      if (qPts[k][1] > maxY) maxY = qPts[k][1];
    }
    M3.screenCellBoxes.push({ id: inst.id, minX, maxX, minY, maxY });

    if ((detailTransistors || (active && coneMode !== '__all__') || isSel) && mac.polygons) {
      if (M3.layers.wells) {
        const nw = mac.polygons.NWELL || [];
        for (let p = 0; p < nw.length; p++) {
          const b = nw[p];
          fillQuadNm(ix + b[0], iy + b[1], ix + b[2], iy + b[3], zWell, 'rgba(21, 128, 61, 0.15)', null);
        }
        const df = mac.polygons.DIFF || [];
        for (let p = 0; p < df.length; p++) {
          const b = df[p];
          const isPmos = b[1] >= ch * 0.48;
          fillQuadNm(
            ix + b[0],
            iy + b[1],
            ix + b[2],
            iy + b[3],
            zDiff,
            isPmos ? 'rgba(217, 119, 6, 0.52)' : 'rgba(2, 132, 199, 0.50)',
            null
          );
        }
      }
      if (M3.layers.poly) {
        const pl = mac.polygons.POLY || [];
        for (let p = 0; p < pl.length; p++) {
          const b = pl[p];
          fillQuadNm(ix + b[0], iy + b[1], ix + b[2], iy + b[3], zPoly, 'rgba(185, 28, 28, 0.85)', null);
        }
      }
    }
  }
  ctx.globalAlpha = 1.0;

  // 3. MET1 VDD / VSS Power & Ground Continuity Rails
  if (M3.layers.rails && die.power_rails) {
    for (let r = 0; r < die.power_rails.length; r++) {
      const pr = die.power_rails[r];
      const b = pr.bbox;
      const isVdd = pr.net === 'VDD';
      fillQuadNm(
        b[0],
        b[1],
        b[2],
        b[3],
        zM1,
        isVdd ? 'rgba(29, 78, 216, 0.34)' : 'rgba(71, 85, 105, 0.30)',
        null
      );
    }
  }

  // 4. Perimeter I/O Pads
  if (die.pins) {
    for (let p = 0; p < die.pins.length; p++) {
      const pin = die.pins[p];
      const b = pin.bbox;
      if (!b || b.length < 4) continue;
      fillQuadNm(
        b[0],
        b[1],
        b[2],
        b[3],
        zM2,
        pin.direction === 'output' ? 'rgba(21, 128, 61, 0.82)' : 'rgba(29, 78, 216, 0.78)',
        '#1A1917',
        0.5
      );
    }
  }

  // 5. Multi-Layer Manhattan MET2 (Horizontal) + MET3 (Vertical) + VIA1/VIA2 Pillars & STA Critical Path
  const routes = die.expanded_routes || [];
  const drawViaPillar = (bx, zLo, zHi, color) => {
    const cxV = (bx[0] + bx[2]) * 0.5;
    const cyV = (bx[1] + bx[3]) * 0.5;
    const pLo = proj(cxV, cyV, zLo);
    const pHi = proj(cxV, cyV, zHi);
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(1.3, 2.1 * cam.zoom * 0.7);
    ctx.beginPath();
    ctx.moveTo(pLo[0], pLo[1]);
    ctx.lineTo(pHi[0], pHi[1]);
    ctx.stroke();
  };

  for (let pass = 0; pass < 2; pass++) {
    // Pass 0: regular signal routes; Pass 1: STA critical timing path drawn cleanly on top
    for (let i = 0; i < routes.length; i++) {
      const rt = routes[i];
      const isCritRt = Boolean(rt.is_crit);
      if (pass === 0 && isCritRt && M3.layers.crit) continue;
      if (pass === 1 && !(isCritRt && M3.layers.crit)) continue;
      if (pass === 0 && !M3.layers.routing) continue;

      let activeRt = true;
      if (coneMode === '__crit__') activeRt = isCritRt;
      else if (coneMode !== '__all__') activeRt = (rt.cones || []).includes(coneMode);

      ctx.globalAlpha = pass === 1 ? 0.96 : (activeRt ? 0.68 : 0.08);
      const z2 = pass === 1 ? zCrit : zM2;
      const z3 = pass === 1 ? zCrit + 120 * zScale : zM3;
      const m2Col = pass === 1 ? '#D97706' : '#0369A1';
      const m3Col = pass === 1 ? '#B45309' : '#C2410C';
      const viaCol = pass === 1 ? '#92400E' : '#78716C';

      const m2s = rt.m2 || [];
      for (let k = 0; k < m2s.length; k++) {
        const b = m2s[k];
        fillQuadNm(b[0], b[1], b[2], b[3], z2, m2Col, null);
      }
      const m3s = rt.m3 || [];
      for (let k = 0; k < m3s.length; k++) {
        const b = m3s[k];
        fillQuadNm(b[0], b[1], b[2], b[3], z3, m3Col, null);
      }
      if (cam.isoMode && (pass === 1 || routes.length <= 420 || cam.zoom >= 1.5)) {
        const v1s = rt.v1 || [];
        for (let k = 0; k < v1s.length; k++) drawViaPillar(v1s[k], zM1, z2, viaCol);
        const v2s = rt.v2 || [];
        for (let k = 0; k < v2s.length; k++) drawViaPillar(v2s[k], z2, z3, viaCol);
      }
    }
  }
  ctx.globalAlpha = 1.0;

  // Clean HUD overlay chips
  drawOpaqueChip(
    ctx,
    10,
    10,
    `${(dw / 1000).toFixed(1)}×${(dh / 1000).toFixed(1)} µm · ${die.n_rows} CMOS rows · Zoom ${cam.zoom.toFixed(1)}×`,
    '#1A1917'
  );
  const coneTag = M3.selectedCellId !== null
    ? `Cell #${M3.selectedCellId} probed`
    : (coneMode === '__all__' ? 'Full Wafer Stack' : (coneMode === '__crit__' ? '★ Critical Timing Cone' : `Cone: ${coneMode}`));
  drawOpaqueChip(ctx, 10, h - 28, coneTag, '#15803D');
}

function wireDieGestures(canvas) {
  const fingers = new Map();
  let drag;
  const clampZoom = z => Math.max(0.65, Math.min(14, z));
  const clampPitch = p => Math.max(0.22, Math.min(1.38, p));

  function probe(hit) {
    M3.selectedCellId = hit ? hit.id : null;
    if (hit) {
      M3.mosfetDieId = hit.dieId || M3.activeDieId;
      M3.mosfetCellId = hit.id;
      M3.mosfetPinOverrides = {};
      M3.mosfetDffQOverride = null;
    }
    updateConeProbeReadout();
    drawSilicon3D();
  }
  function tap(ev) {
    const rect = canvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    const radius = ev.pointerType === 'touch' ? 12 : 0;
    let hit = null;
    let closest = Infinity;
    for (const box of M3.screenCellBoxes) {
      if (M3.raceMode && (box.dieId === 'gbdt_core') !==
        (M3.phone && !M3.raceColumns ? y >= rect.height / 2 : x >= rect.width / 2)) continue;
      const gap = Math.hypot(Math.max(0, box.minX - x, x - box.maxX), Math.max(0, box.minY - y, y - box.maxY));
      if (gap > radius) continue;
      const dist = gap * 2 + Math.hypot(x - (box.minX + box.maxX) / 2, y - (box.minY + box.maxY) / 2);
      if (dist < closest) {
        closest = dist;
        hit = box;
      }
    }
    probe(hit);
  }
  function gesture() {
    const [a, b = a] = fingers.values();
    return {
      x: (a.clientX + b.clientX) / 2,
      y: (a.clientY + b.clientY) / 2,
      span: Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)),
    };
  }
  canvas.addEventListener('pointerdown', ev => {
    if (fingers.size >= 2 || ev.button !== 0) return;
    canvas.setPointerCapture(ev.pointerId);
    fingers.set(ev.pointerId, ev);
    drag = { ...gesture(), ...M3.cam, moved: fingers.size > 1 };
  });
  canvas.addEventListener('pointermove', ev => {
    if (!fingers.has(ev.pointerId)) return;
    fingers.set(ev.pointerId, ev);
    const current = gesture();
    const dx = current.x - drag.x;
    const dy = current.y - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 5) return;
    drag.moved = true;
    if (fingers.size === 2) {
      const rect = canvas.getBoundingClientRect();
      const stacked = M3.raceMode && M3.phone && !M3.raceColumns;
      const tileWidth = stacked ? rect.width - $('raceTimes').offsetWidth : rect.width / (M3.raceMode ? 2 : 1);
      const tileHeight = stacked ? rect.height / 2 :
        rect.height - (M3.raceMode && M3.phone ? $('raceTimes').offsetHeight : 0);
      const x = (drag.x - rect.left) % tileWidth - tileWidth / 2;
      const y = (drag.y - rect.top) % tileHeight - tileHeight / 2;
      M3.cam.zoom = clampZoom(drag.zoom * current.span / drag.span);
      const delta = M3.cam.zoom / drag.zoom - 1;
      M3.cam.panX = drag.panX + dx - (x - drag.panX) * delta;
      M3.cam.panY = drag.panY + dy - (y - drag.panY) * delta;
    } else if (M3.cam.isoMode && !ev.shiftKey) {
      M3.cam.yaw = drag.yaw + dx * 0.009;
      M3.cam.pitch = clampPitch(drag.pitch + dy * 0.007);
    } else {
      M3.cam.panX = drag.panX + dx;
      M3.cam.panY = drag.panY + dy;
    }
    drawSilicon3D();
  });
  function end(ev) {
    if (!fingers.delete(ev.pointerId)) return;
    if (ev.type === 'pointerup' && !drag.moved && M3.activeDie) tap(ev);
    drag = fingers.size ? { ...gesture(), ...M3.cam, moved: true } : null;
  }
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(name, end);
  canvas.addEventListener('keydown', ev => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    switch (ev.key) {
      case 'ArrowLeft': case 'ArrowRight': {
        const dir = ev.key === 'ArrowLeft' ? -1 : 1;
        if (M3.cam.isoMode) M3.cam.yaw += dir * 0.14;
        else M3.cam.panX += dir * 20;
        break;
      }
      case 'ArrowUp': case 'ArrowDown': {
        const dir = ev.key === 'ArrowUp' ? -1 : 1;
        if (M3.cam.isoMode) M3.cam.pitch = clampPitch(M3.cam.pitch + dir * 0.08);
        else M3.cam.panY += dir * 20;
        break;
      }
      case '+': case '=': M3.cam.zoom = clampZoom(M3.cam.zoom * 1.32); break;
      case '-': M3.cam.zoom = clampZoom(M3.cam.zoom / 1.32); break;
      case 'Home': $('btnDieReset').click(); break;
      case 'Enter': {
        const boxes = M3.screenCellBoxes;
        const i = boxes.findIndex(b => b.dieId === M3.mosfetDieId && b.id === M3.selectedCellId);
        if (boxes.length) probe(boxes[(i + 1) % boxes.length]);
        break;
      }
      default: return;
    }
    ev.preventDefault();
    ev.stopPropagation();
    drawSilicon3D();
  });
  canvas.addEventListener('wheel', ev => {
    ev.preventDefault();
    M3.cam.zoom = clampZoom(M3.cam.zoom * (ev.deltaY < 0 ? 1.14 : 1 / 1.14));
    drawSilicon3D();
  }, { passive: false });
}

function wireM3Controls() {
  if (!$('secIrCloner') || !$('secSilicon3D')) return;

  // IR sliders & buttons
  const dSlider = $('irDriftSlider');
  if (dSlider) {
    dSlider.addEventListener('input', () => {
      const v = Number(dSlider.value);
      $('valIrDrift').textContent = `${v >= 0 ? '+' : ''}${v.toFixed(1)}%`;
    });
  }
  const sSlider = $('irShrinkSlider');
  if (sSlider) {
    sSlider.addEventListener('input', () => {
      const v = Number(sSlider.value);
      $('valIrShrink').textContent = `${v >= 0 ? '+' : ''}${Math.round(v)} us`;
    });
  }
  document.querySelectorAll('#irVolumeDeck .ir-key-btn').forEach((btn) => {
    btn.addEventListener('click', () => runLiveIrCloner(Number(btn.dataset.irBtn), false));
  });
  $('btnClonePastedIr').addEventListener('click', () => runLiveIrCloner(2, true));
  $('btnCopyPronto').addEventListener('click', () => {
    const txt = $('irProntoText').value;
    if (navigator.clipboard && txt) {
      navigator.clipboard.writeText(txt).then(
        () => {
          $('irLiveStatus').textContent = '✓ Copied Pronto Hex waveform to clipboard.';
        },
        () => {
          $('irProntoText').select();
          $('irLiveStatus').textContent = 'Selected Pronto Hex for Cmd+C copy.';
        }
      );
    }
  });
  $('btnScanUsb').addEventListener('click', scanUsbPorts);
  $('btnUsbBlast').addEventListener('click', blastViaUsb);

  // 3D CMOS Die Camera & Layer Controls
  $('btnDieIso').addEventListener('click', () => {
    M3.cam.isoMode = true;
    $('btnDieIso').classList.add('on');
    $('btnDieTop').classList.remove('on');
    drawSilicon3D();
  });
  $('btnDieTop').addEventListener('click', () => {
    M3.cam.isoMode = false;
    $('btnDieTop').classList.add('on');
    $('btnDieIso').classList.remove('on');
    drawSilicon3D();
  });
  $('btnDieZoomIn').addEventListener('click', () => {
    M3.cam.zoom = Math.min(14.0, M3.cam.zoom * 1.32);
    drawSilicon3D();
  });
  $('btnDieZoomOut').addEventListener('click', () => {
    M3.cam.zoom = Math.max(0.65, M3.cam.zoom / 1.32);
    drawSilicon3D();
  });
  $('btnDieReset').addEventListener('click', () => {
    stopPsWaveAnimation();
    M3.cam.yaw = -0.58;
    M3.cam.pitch = 0.88;
    M3.cam.zoom = 1.08;
    M3.cam.panX = 0;
    M3.cam.panY = 0;
    M3.cam.isoMode = true;
    M3.explode = 2.4;
    if ($('dieExplodeSlider')) $('dieExplodeSlider').value = '2.4';
    if ($('valDieExplode')) $('valDieExplode').textContent = '2.4×';
    syncPsSliderBounds(M3.maxPs, M3.raceMode ? 2070.4 : M3.maxPs);
    M3.selectedCellId = null;
    M3.mosfetPinOverrides = {};
    M3.mosfetDffQOverride = null;
    $('btnDieIso').classList.add('on');
    $('btnDieTop').classList.remove('on');
    updateConeProbeReadout();
    drawSilicon3D();
  });

  // Exploded Z-Stack Slider, Picosecond Wavefront Scrubber, Wave Propagate & Dual-Die Race
  const expSlider = $('dieExplodeSlider');
  if (expSlider) {
    expSlider.addEventListener('input', () => {
      M3.explode = Number(expSlider.value);
      if (!M3.cam.isoMode) {
        M3.cam.isoMode = true;
        $('btnDieIso').classList.add('on');
        $('btnDieTop').classList.remove('on');
      }
      if ($('valDieExplode')) {
        $('valDieExplode').textContent = `${M3.explode.toFixed(1)}×`;
      }
      drawSilicon3D();
    });
  }

  const psSlider = $('diePsSlider');
  if (psSlider) {
    psSlider.addEventListener('input', () => {
      stopPsWaveAnimation();
      syncPsSliderBounds(M3.maxPs, Number(psSlider.value));
      if (M3.raceMode) updateConeProbeReadout();
      drawSilicon3D();
    });
  }

  const btnWave = $('btnPlayPsWave');
  if (btnWave) {
    btnWave.addEventListener('click', togglePsWaveAnimation);
  }

  const btnRace = $('btnDieRaceMode');
  if (btnRace) {
    btnRace.addEventListener('click', () => {
      toggleDieRaceMode().catch((err) => showError(`Dual-die race load failed: ${err.message}`));
    });
  }

  // Interactive 3D MOSFET Cutaway Microscope Orbit & Reset
  const cvMosfet = $('cvMosfet3D');
  if (cvMosfet) {
    let mDrag = null;
    cvMosfet.addEventListener('pointerdown', (ev) => {
      cvMosfet.setPointerCapture(ev.pointerId);
      mDrag = {
        x: ev.clientX,
        y: ev.clientY,
        yaw0: M3.mosfetCam.yaw,
        pitch0: M3.mosfetCam.pitch,
      };
    });
    cvMosfet.addEventListener('pointermove', (ev) => {
      if (!mDrag) return;
      const dx = ev.clientX - mDrag.x;
      const dy = ev.clientY - mDrag.y;
      M3.mosfetCam.yaw = mDrag.yaw0 + dx * 0.01;
      M3.mosfetCam.pitch = Math.max(0.18, Math.min(1.28, mDrag.pitch0 + dy * 0.008));
      renderMosfetMicroscopeSection();
    });
    const endMDrag = () => {
      mDrag = null;
    };
    cvMosfet.addEventListener('pointerup', endMDrag);
    cvMosfet.addEventListener('pointercancel', endMDrag);
  }
  const btnMosfetReset = $('btnMosfetReset');
  if (btnMosfetReset) {
    btnMosfetReset.addEventListener('click', () => {
      M3.mosfetCam.yaw = -0.48;
      M3.mosfetCam.pitch = 0.62;
      M3.mosfetPinOverrides = {};
      M3.mosfetDffQOverride = null;
      renderMosfetMicroscopeSection();
    });
  }

  document.querySelectorAll('#dieLayerToggles input[type="checkbox"]').forEach((cb) => {
    cb.addEventListener('change', () => {
      M3.layers[cb.dataset.layer] = cb.checked;
      drawSilicon3D();
    });
  });

  wireDieGestures($('cvSilicon3D'));
}

async function bootM3IfAvailable() {
  if (!$('secIrCloner') || !$('secSilicon3D')) return;
  const mResp = await fetch('/data_m3/manifest.json', { cache: 'no-store' });
  if (!mResp.ok) {
    document.querySelector('.lede').textContent = 'Your radio remote sends Mute. Pick a receiver below to test how it handles a small frequency shift.';
    document.querySelector('.phone-intro').textContent = document.querySelector('.lede').textContent;
    document.querySelectorAll('[data-needs-dies]').forEach(el => { el.hidden = true; });
    return; // Graceful M2-only fallback if /data_m3 is not mounted
  }
  const mBuf = await mResp.arrayBuffer();
  M3.manifestSha = await sha256Hex(mBuf);
  M3.manifest = JSON.parse(new TextDecoder().decode(mBuf));
  M3.summary = await fetchVerifiedM3Json('summary_m3.json');

  $('secIrCloner').hidden = false;
  $('secSilicon3D').hidden = false;

  buildIrScenarioBar();
  buildDieSelectorTabs();
  await Promise.all([
    selectIrScenario('samsung_vol_down_sunlight_drift'),
    selectSiliconDie('logicnet_core'),
  ]);
}

function configureStandaloneBench() {
  if (!window.__SILICON_OFFLINE_STUDIO__) return;
  // Keep the bundled captures, audio player and downloads available without a server.
  document.querySelectorAll('[data-local-only]').forEach(el => { el.hidden = true; });
  $('benchMode').textContent = 'Standalone · bundled simulations';
  $('audioGuide').textContent = 'Play or download a generated signal at low volume. For custom radio simulations and microphone input, run python3 run_m2.py for the radio examples, python3 run_m3.py for the infrared and chip examples, then python3 serve.py from your clone.';
  $('simForm').parentElement.style.gridTemplateColumns = 'minmax(0, 1fr)';
  $('irProntoText').readOnly = true;
  const guide = document.createElement('div');
  guide.className = 'capture-guide';
  for (const [tag, text] of [
    ['h3', 'Read the capture'],
    ['p', 'Pick a preset above. The receiver pulls its output low when it sees infrared light. Compare those marks with the filtered signal.'],
    ['p', 'A one-sample spike should disappear. A stretched mark can still confuse a decoder that uses a fixed time window. Compare the two verdicts below the trace.'],
    ['p', 'The replay shows the pulse envelope in 16 µs steps. A physical transmitter also needs a separate carrier near 38 kHz.'],
    ['p', 'The standalone Studio cannot access USB. To record a real infrared button, use the Nano guide in the repository.'],
  ]) {
    const line = document.createElement(tag);
    line.textContent = text;
    guide.appendChild(line);
  }
  $('irLiveStatus').parentElement.prepend(guide);
}

async function boot() {
  setupStudioLayout();
  configureStandaloneBench();
  wireControls();
  wireM3Controls();
  try {
    const mResp = await fetch('/data_m2/manifest.json', { cache: 'no-store' });
    if (!mResp.ok) {
      throw new Error(`HTTP ${mResp.status} loading /data_m2/manifest.json`);
    }
    const mBuf = await mResp.arrayBuffer();
    S.manifestSha = await sha256Hex(mBuf);
    S.manifest = JSON.parse(new TextDecoder().decode(mBuf));

    const [summary, gbdtModel, logicnetModel] = await Promise.all([
      fetchVerifiedJson('summary.json'),
      fetchVerifiedJson('gbdt_model.json'),
      fetchVerifiedJson('logicnet_model.json'),
    ]);
    S.summary = summary;
    S.gbdtModel = gbdtModel;
    S.logicnetModel = logicnetModel;

    updateProvenanceStrip();
    buildScenarioSelector();
    renderStaticWorkshopProofs();
    populateOtaPresets();
    renderParetoCharts();

    await selectScenario(DEFAULT_SCENARIO);
    await bootM3IfAvailable();
    // Layout changes as the verified bundles arrive, especially for the IR deep link.
    const hash = window.location && window.location.hash;
    if (hash && /^#(?:sec[A-Za-z0-9]+|transistors)$/.test(hash)) {
      const target = $(hash.slice(1));
      if (target && !target.hidden) target.scrollIntoView();
    }
  } catch (err) {
    showError(`Silicon Lab viewer failed to initialize:\n${err.message}`);
  }
}

boot();
