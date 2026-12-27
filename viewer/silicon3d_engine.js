'use strict';
/* Silicon Lab M4 · Bit-Exact 130 nm CMOS Gate-DAG Evaluator, Picosecond STA Wavefront
 * Engine & Three-Canvas 60 fps Volumetric 3D Hardware Theatre (`viewer/silicon3d_engine.js`).
 *
 * Strict Warm Archival Light Theme (#FAF8F4 / #FDFCF9) · Zero External Dependencies ·
 * 100% Bit-Exact Parity with `asic/gate_dag.py` (`evaluate_gate_dag_python`) & `iverilog`/`vvp`.
 */

(function initSilicon3DEngine(rootGlobal) {
  const OP_NAMES = [
    'CONST0', // 0: TIELO_X1 / FILL_X1
    'CONST1', // 1: TIEHI_X1
    'BUF',    // 2: BUF_X1     Y = A
    'INV',    // 3: INV_X1     Y = ~A
    'NAND2',  // 4: NAND2_X1   Y = ~(A & B)
    'NOR2',   // 5: NOR2_X1    Y = ~(A | B)
    'NAND3',  // 6: NAND3_X1   Y = ~(A & B & C)
    'NOR3',   // 7: NOR3_X1    Y = ~(A | B | C)
    'AOI21',  // 8: AOI21_X1   Y = ~((A1 & A2) | B)
    'OAI21',  // 9: OAI21_X1   Y = ~((A1 | A2) & B)
    'AOI22',  // 10: AOI22_X1  Y = ~((A1 & A2) | (B1 & B2))
    'OAI22',  // 11: OAI22_X1  Y = ~((A1 | A2) & (B1 | B2))
    'XOR2',   // 12: XOR2_X1   Y = A ^ B
    'MUX2',   // 13: MUX2_X1   Y = S ? B : A
    'DFF',    // 14: DFF_P     Q = dff_state (D sampled on posedge CLK)
  ];

  const CELL_PIN_SPECS = {
    FILL_X1: {
      op: 0,
      inputs: [],
      output: null,
      expr: 'Decoupling Well Continuity Filler (0 active FETs)',
      topology: 'Continuous N-Well & P-Substrate decoupling span',
      evalFn: () => 0,
    },
    TIELO_X1: {
      op: 0,
      inputs: [],
      output: 'Y',
      expr: '0 (Clamped VSS 0.0V)',
      topology: 'PMOS gate clamp -> NMOS pull-down ON -> Y = 0.0V',
      evalFn: () => 0,
    },
    TIEHI_X1: {
      op: 1,
      inputs: [],
      output: 'Y',
      expr: '1 (Clamped VDD 1.8V)',
      topology: 'NMOS gate clamp -> PMOS pull-up ON -> Y = 1.8V',
      evalFn: () => 1,
    },
    BUF_X1: {
      op: 2,
      inputs: ['A'],
      output: 'Y',
      expr: 'A',
      topology: 'Cascaded dual CMOS inverter stage (INV(A) -> INV(!A))',
      evalFn: (p) => p.A & 1,
    },
    INV_X1: {
      op: 3,
      inputs: ['A'],
      output: 'Y',
      expr: '!A',
      topology: 'Complementary 1-PMOS pull-up + 1-NMOS pull-down inverter',
      evalFn: (p) => (1 ^ (p.A & 1)),
    },
    NAND2_X1: {
      op: 4,
      inputs: ['A', 'B'],
      output: 'Y',
      expr: '!(A & B)',
      topology: 'Parallel PMOS pull-up (A || B low) · Series NMOS stack (A && B high)',
      evalFn: (p) => (1 ^ ((p.A & 1) & (p.B & 1))),
    },
    NOR2_X1: {
      op: 5,
      inputs: ['A', 'B'],
      output: 'Y',
      expr: '!(A | B)',
      topology: 'Series PMOS stack (A && B low) · Parallel NMOS pull-down (A || B high)',
      evalFn: (p) => (1 ^ ((p.A & 1) | (p.B & 1))),
    },
    NAND3_X1: {
      op: 6,
      inputs: ['A', 'B', 'C'],
      output: 'Y',
      expr: '!(A & B & C)',
      topology: '3-Parallel PMOS pull-up · 3-Series NMOS pull-down stack',
      evalFn: (p) => (1 ^ ((p.A & 1) & (p.B & 1) & (p.C & 1))),
    },
    NOR3_X1: {
      op: 7,
      inputs: ['A', 'B', 'C'],
      output: 'Y',
      expr: '!(A | B | C)',
      topology: '3-Series PMOS pull-up stack · 3-Parallel NMOS pull-down',
      evalFn: (p) => (1 ^ ((p.A & 1) | (p.B & 1) | (p.C & 1))),
    },
    AOI21_X1: {
      op: 8,
      inputs: ['A1', 'A2', 'B'],
      output: 'Y',
      expr: '!((A1 & A2) | B)',
      topology: 'AND-OR-Invert: (A1 || A2) PMOS pair in series with B · (A1 && A2) NMOS in parallel with B',
      evalFn: (p) => (1 ^ (((p.A1 & 1) & (p.A2 & 1)) | (p.B & 1))),
    },
    OAI21_X1: {
      op: 9,
      inputs: ['A1', 'A2', 'B'],
      output: 'Y',
      expr: '!((A1 | A2) & B)',
      topology: 'OR-AND-Invert: (A1 && A2) PMOS stack in parallel with B · (A1 || A2) NMOS in series with B',
      evalFn: (p) => (1 ^ (((p.A1 & 1) | (p.A2 & 1)) & (p.B & 1))),
    },
    AOI22_X1: {
      op: 10,
      inputs: ['A1', 'A2', 'B1', 'B2'],
      output: 'Y',
      expr: '!((A1 & A2) | (B1 & B2))',
      topology: 'Compound 8-FET AND-OR-Invert: dual series NMOS legs || dual parallel PMOS legs',
      evalFn: (p) => (1 ^ (((p.A1 & 1) & (p.A2 & 1)) | ((p.B1 & 1) & (p.B2 & 1)))),
    },
    OAI22_X1: {
      op: 11,
      inputs: ['A1', 'A2', 'B1', 'B2'],
      output: 'Y',
      expr: '!((A1 | A2) & (B1 | B2))',
      topology: 'Compound 8-FET OR-AND-Invert: dual parallel NMOS legs && dual series PMOS legs',
      evalFn: (p) => (1 ^ (((p.A1 & 1) | (p.A2 & 1)) & ((p.B1 & 1) | (p.B2 & 1)))),
    },
    XOR2_X1: {
      op: 12,
      inputs: ['A', 'B'],
      output: 'Y',
      expr: 'A ^ B',
      topology: '10-FET Complementary CMOS XOR (internal inverters !A, !B + cross-coupled AOI bridge)',
      evalFn: (p) => ((p.A & 1) ^ (p.B & 1)),
    },
    MUX2_X1: {
      op: 13,
      inputs: ['A', 'B', 'S'],
      output: 'Y',
      expr: 'S ? B : A',
      topology: '8-FET Transmission/Tristate CMOS 2:1 Multiplexer (!S selects A, S selects B)',
      evalFn: (p) => ((p.S & 1) ? (p.B & 1) : (p.A & 1)),
    },
    DFF_P: {
      op: 14,
      inputs: ['D', 'CLK'],
      output: 'Q',
      expr: 'Q <= D @ posedge CLK',
      topology: '20-FET Master-Slave Positive-Edge CMOS D Flip-Flop (2 split 5-finger active islands)',
      evalFn: (_p, qVal) => (qVal & 1),
    },
  };

  /* ---------- Safe 2D Canvas Compatibility Wrappers ---------- */
  function closePathSafe(ctx, x0, y0) {
    if (typeof ctx.closePath === 'function') {
      ctx.closePath();
    } else if (x0 !== undefined && y0 !== undefined) {
      ctx.lineTo(x0, y0);
    }
  }

  function fillStrokePoly(ctx, pts, fillStyle, strokeStyle, lineWidth) {
    if (!pts || pts.length < 3) return;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i][0], pts[i][1]);
    }
    closePathSafe(ctx, pts[0][0], pts[0][1]);
    if (fillStyle) {
      ctx.fillStyle = fillStyle;
      ctx.fill();
    }
    if (strokeStyle) {
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineWidth || 1;
      ctx.stroke();
    }
  }

  function drawChip(ctx, x, y, text, fg, bg, border, fontPx, maxW) {
    let fpx = fontPx || 10.5;
    let displayStr = String(text ?? '');
    const capW = typeof maxW === 'number' && maxW > 32 ? Math.floor(maxW) : 0;
    ctx.save();
    ctx.font = `600 ${fpx}px ui-monospace, SFMono-Regular, Menlo, monospace`;
    let m = ctx.measureText(displayStr);
    let tw = m && typeof m.width === 'number' ? m.width : displayStr.length * 6.2;
    if (capW > 0 && tw + 13 > capW) {
      const scaledPx = Math.max(8.2, fpx * ((capW - 13) / Math.max(1, tw)));
      if (scaledPx < fpx) {
        fpx = Number(scaledPx.toFixed(2));
        ctx.font = `600 ${fpx}px ui-monospace, SFMono-Regular, Menlo, monospace`;
        m = ctx.measureText(displayStr);
        tw = m && typeof m.width === 'number' ? m.width : displayStr.length * (fpx * 0.59);
      }
      if (tw + 13 > capW && displayStr.length > 6) {
        const charW = Math.max(4.5, tw / displayStr.length);
        const keepChars = Math.max(5, Math.floor((capW - 18) / charW));
        displayStr = displayStr.slice(0, keepChars).trimEnd() + '…';
        m = ctx.measureText(displayStr);
        tw = m && typeof m.width === 'number' ? m.width : displayStr.length * charW;
      }
    }
    const pw = capW > 0 ? Math.min(capW, Math.ceil(tw + 13)) : Math.ceil(tw + 13);
    const ph = Math.ceil(fpx + 8);
    ctx.fillStyle = bg || 'rgba(253, 252, 249, 0.94)';
    ctx.fillRect(x, y, pw, ph);
    ctx.strokeStyle = border || '#C8BFA8';
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, pw - 1, ph - 1);
    ctx.fillStyle = fg || '#1A1917';
    ctx.textBaseline = 'middle';
    ctx.fillText(displayStr, x + 6.5, y + ph * 0.5 + 0.5);
    ctx.restore();
    return { width: pw, height: ph };
  }

  /* ---------- Fast Gate-DAG Metadata Cache ---------- */
  const dagMetaCache = new WeakMap();

  function getDagMeta(gateDag) {
    if (!gateDag || typeof gateDag !== 'object') {
      throw new Error('Invalid gateDag object');
    }
    let meta = dagMetaCache.get(gateDag);
    if (meta) return meta;

    const cells = gateDag.cells || [];
    const dffCells = gateDag.dff_cells || [];
    const dffIdxToSlot = new Int32Array(cells.length);
    dffIdxToSlot.fill(-1);
    for (let s = 0; s < dffCells.length; s++) {
      const cIdx = dffCells[s] | 0;
      if (cIdx >= 0 && cIdx < cells.length) {
        dffIdxToSlot[cIdx] = s;
      }
    }

    let maxTenths = 0;
    const netArrTenths = gateDag.net_arrival_tenths_ps || [];
    for (let i = 0; i < netArrTenths.length; i++) {
      if (netArrTenths[i] > maxTenths) maxTenths = netArrTenths[i];
    }
    for (let i = 0; i < cells.length; i++) {
      const cArr = cells[i][6] | 0;
      if (cArr > maxTenths) maxTenths = cArr;
    }

    meta = {
      dffIdxToSlot,
      maxCritTenths: maxTenths,
      maxCritPs: maxTenths / 10,
      inputBusEntries: Object.entries(gateDag.input_buses || {}),
      outputBusEntries: Object.entries(gateDag.output_buses || {}),
      lastWaveKey: '',
      lastPrevState: null,
      lastCurrState: null,
    };
    dagMetaCache.set(gateDag, meta);
    return meta;
  }

  function getMaxCritPs(gateDag) {
    if (!gateDag) return 0;
    return getDagMeta(gateDag).maxCritPs;
  }

  /* ---------- 1. Bit-Exact CMOS Gate-DAG Evaluator ---------- */
  function evaluateGateDag(gateDag, stimulus, dffQ = null, clockEdge = false) {
    const meta = getDagMeta(gateDag);
    const maxNid = gateDag.max_net_id | 0;
    const nets = new Uint8Array(maxNid + 1);
    const cells = gateDag.cells;
    const topo = gateDag.topo;
    const dffCells = gateDag.dff_cells || [];
    const dffIdxToSlot = meta.dffIdxToSlot;

    const qState = new Uint8Array(dffCells.length);
    if (dffQ && dffQ.length) {
      const lim = Math.min(dffQ.length, qState.length);
      for (let i = 0; i < lim; i++) {
        qState[i] = Number(dffQ[i]) & 1;
      }
    }

    const stim = stimulus || {};
    const inEntries = meta.inputBusEntries;
    for (let i = 0; i < inEntries.length; i++) {
      const busName = inEntries[i][0];
      const bitNets = inEntries[i][1];
      const raw = stim[busName];
      if (raw === undefined || raw === null) continue;
      if (typeof raw === 'bigint' || typeof raw === 'string' || bitNets.length > 31 || Math.abs(Number(raw)) > 0x7fffffff) {
        const bigVal = typeof raw === 'bigint' ? raw : (typeof raw === 'string' ? BigInt(raw.trim() || '0') : BigInt(Math.trunc(Number(raw))));
        for (let b = 0; b < bitNets.length; b++) {
          const nid = bitNets[b];
          if (nid >= 0) {
            nets[nid] = Number((bigVal >> BigInt(b)) & 1n);
          }
        }
      } else {
        const val = Number(raw) | 0;
        for (let b = 0; b < bitNets.length; b++) {
          const nid = bitNets[b];
          if (nid >= 0) {
            nets[nid] = (val >> b) & 1;
          }
        }
      }
    }

    const propagateOnce = () => {
      for (let t = 0; t < topo.length; t++) {
        const cIdx = topo[t];
        const row = cells[cIdx];
        const outNid = row[1];
        if (outNid < 0) continue;
        const op = row[0];
        let y = 0;
        if (op === 0) {
          y = 0;
        } else if (op === 1) {
          y = 1;
        } else if (op === 2) {
          y = row[2] >= 0 ? nets[row[2]] : 0;
        } else if (op === 3) {
          y = 1 - (row[2] >= 0 ? nets[row[2]] : 0);
        } else if (op === 4) {
          const a = row[2] >= 0 ? nets[row[2]] : 0;
          const b = row[3] >= 0 ? nets[row[3]] : 0;
          y = 1 - (a & b);
        } else if (op === 5) {
          const a = row[2] >= 0 ? nets[row[2]] : 0;
          const b = row[3] >= 0 ? nets[row[3]] : 0;
          y = 1 - (a | b);
        } else if (op === 6) {
          const a = row[2] >= 0 ? nets[row[2]] : 0;
          const b = row[3] >= 0 ? nets[row[3]] : 0;
          const c = row[4] >= 0 ? nets[row[4]] : 0;
          y = 1 - (a & b & c);
        } else if (op === 7) {
          const a = row[2] >= 0 ? nets[row[2]] : 0;
          const b = row[3] >= 0 ? nets[row[3]] : 0;
          const c = row[4] >= 0 ? nets[row[4]] : 0;
          y = 1 - (a | b | c);
        } else if (op === 8) {
          const a1 = row[2] >= 0 ? nets[row[2]] : 0;
          const a2 = row[3] >= 0 ? nets[row[3]] : 0;
          const b = row[4] >= 0 ? nets[row[4]] : 0;
          y = 1 - ((a1 & a2) | b);
        } else if (op === 9) {
          const a1 = row[2] >= 0 ? nets[row[2]] : 0;
          const a2 = row[3] >= 0 ? nets[row[3]] : 0;
          const b = row[4] >= 0 ? nets[row[4]] : 0;
          y = 1 - ((a1 | a2) & b);
        } else if (op === 10) {
          const a1 = row[2] >= 0 ? nets[row[2]] : 0;
          const a2 = row[3] >= 0 ? nets[row[3]] : 0;
          const b1 = row[4] >= 0 ? nets[row[4]] : 0;
          const b2 = row[5] >= 0 ? nets[row[5]] : 0;
          y = 1 - ((a1 & a2) | (b1 & b2));
        } else if (op === 11) {
          const a1 = row[2] >= 0 ? nets[row[2]] : 0;
          const a2 = row[3] >= 0 ? nets[row[3]] : 0;
          const b1 = row[4] >= 0 ? nets[row[4]] : 0;
          const b2 = row[5] >= 0 ? nets[row[5]] : 0;
          y = 1 - ((a1 | a2) & (b1 | b2));
        } else if (op === 12) {
          const a = row[2] >= 0 ? nets[row[2]] : 0;
          const b = row[3] >= 0 ? nets[row[3]] : 0;
          y = a ^ b;
        } else if (op === 13) {
          const a = row[2] >= 0 ? nets[row[2]] : 0;
          const b = row[3] >= 0 ? nets[row[3]] : 0;
          const s = row[4] >= 0 ? nets[row[4]] : 0;
          y = s ? b : a;
        } else if (op === 14) {
          const slot = dffIdxToSlot[cIdx];
          y = slot >= 0 ? qState[slot] : 0;
        }
        nets[outNid] = y & 1;
      }
    };

    propagateOnce();

    if (clockEdge && dffCells.length > 0) {
      const nextQ = new Uint8Array(dffCells.length);
      for (let slot = 0; slot < dffCells.length; slot++) {
        const cIdx = dffCells[slot];
        const dNid = cells[cIdx][2];
        nextQ[slot] = dNid >= 0 ? nets[dNid] : 0;
      }
      qState.set(nextQ);
      propagateOnce();
    }

    const outputs = {};
    const outEntries = meta.outputBusEntries;
    for (let i = 0; i < outEntries.length; i++) {
      const busName = outEntries[i][0];
      const bitNets = outEntries[i][1];
      let accBig = 0n;
      for (let b = 0; b < bitNets.length; b++) {
        const nid = bitNets[b];
        if (nid >= 0 && nets[nid]) {
          accBig |= (1n << BigInt(b));
        }
      }
      outputs[busName] = accBig > 9007199254740991n ? accBig : Number(accBig);
    }

    return {
      outputs,
      nets,
      dffQ: Array.from(qState),
    };
  }

  function serializeStimKey(meta, prevStim, currStim, prevDffQ) {
    const p = prevStim || {};
    const c = currStim || {};
    let s = '';
    const entries = meta.inputBusEntries;
    for (let i = 0; i < entries.length; i++) {
      const k = entries[i][0];
      const pv = p[k] !== undefined && p[k] !== null ? String(p[k]) : '0';
      const cv = c[k] !== undefined && c[k] !== null ? String(c[k]) : '0';
      s += pv + ':' + cv + ';';
    }
    if (prevDffQ && prevDffQ.length) {
      s += '|';
      for (let i = 0; i < prevDffQ.length; i++) {
        s += (prevDffQ[i] & 1);
      }
    }
    return s;
  }

  /* ---------- 2. Picosecond STA Wavefront State Engine ---------- */
  function computeWavefrontState(gateDag, prevStim, currStim, prevDffQ, tPs) {
    const meta = getDagMeta(gateDag);
    const waveKey = serializeStimKey(meta, prevStim, currStim, prevDffQ);
    let prevState = meta.lastPrevState;
    let currState = meta.lastCurrState;
    if (meta.lastWaveKey !== waveKey || !prevState || !currState) {
      prevState = evaluateGateDag(gateDag, prevStim, prevDffQ, false);
      currState = evaluateGateDag(gateDag, currStim, prevDffQ, false);
      meta.lastWaveKey = waveKey;
      meta.lastPrevState = prevState;
      meta.lastCurrState = currState;
    }

    const maxCritPs = meta.maxCritPs;
    const cursorPs = Math.max(0, Number.isFinite(tPs) ? Number(tPs) : maxCritPs);
    const isLatched = cursorPs >= maxCritPs;
    const waveWindowPs = Math.max(95, maxCritPs * 0.085);

    const maxNid = gateDag.max_net_id | 0;
    const netArr = gateDag.net_arrival_tenths_ps || [];
    const prevNets = prevState.nets;
    const currNets = currState.nets;

    const netValue = new Uint8Array(maxNid + 1);
    const netToggling = new Uint8Array(maxNid + 1);
    const netWavefront = new Uint8Array(maxNid + 1);
    const netWavePulse = new Float32Array(maxNid + 1);

    let togglingNetCount = 0;
    let wavefrontNetCount = 0;

    for (let nid = 0; nid <= maxNid; nid++) {
      const arrTenths = netArr[nid] || 0;
      const arrPs = arrTenths / 10;
      const pv = prevNets[nid];
      const cv = currNets[nid];
      const tog = pv !== cv;
      netValue[nid] = (isLatched || cursorPs >= arrPs) ? cv : pv;
      if (tog) {
        netToggling[nid] = 1;
        togglingNetCount++;
        const dist = Math.abs(cursorPs - arrPs);
        if (dist <= waveWindowPs) {
          netWavefront[nid] = 1;
          netWavePulse[nid] = 1.0 - dist / waveWindowPs;
          wavefrontNetCount++;
        }
      }
    }

    const cells = gateDag.cells || [];
    const nCells = cells.length;
    const cellValue = new Uint8Array(nCells);
    const cellToggling = new Uint8Array(nCells);
    const cellWavefront = new Uint8Array(nCells);
    const cellWavePulse = new Float32Array(nCells);

    let togglingCellCount = 0;
    let wavefrontCellCount = 0;

    for (let idx = 0; idx < nCells; idx++) {
      const row = cells[idx];
      const outNid = row[1];
      const arrTenths = row[6] || 0;
      const arrPs = arrTenths / 10;
      const pv = outNid >= 0 ? prevNets[outNid] : 0;
      const cv = outNid >= 0 ? currNets[outNid] : 0;
      const tog = pv !== cv;
      cellValue[idx] = (isLatched || cursorPs >= arrPs) ? cv : pv;
      if (tog) {
        cellToggling[idx] = 1;
        togglingCellCount++;
        const dist = Math.abs(cursorPs - arrPs);
        if (dist <= waveWindowPs) {
          cellWavefront[idx] = 1;
          cellWavePulse[idx] = 1.0 - dist / waveWindowPs;
          wavefrontCellCount++;
        }
      }
    }

    const outputs = {};
    const outEntries = meta.outputBusEntries;
    for (let i = 0; i < outEntries.length; i++) {
      const busName = outEntries[i][0];
      const bitNets = outEntries[i][1];
      let accBig = 0n;
      for (let b = 0; b < bitNets.length; b++) {
        const nid = bitNets[b];
        if (nid >= 0 && netValue[nid]) {
          accBig |= (1n << BigInt(b));
        }
      }
      outputs[busName] = accBig > 9007199254740991n ? accBig : Number(accBig);
    }

    return {
      tPs: cursorPs,
      maxCritPs,
      waveWindowPs,
      latched: isLatched,
      prevState,
      currState,
      netValue,
      netToggling,
      netWavefront,
      netWavePulse,
      cellValue,
      cellToggling,
      cellWavefront,
      cellWavePulse,
      outputs,
      togglingNetCount,
      wavefrontNetCount,
      togglingCellCount,
      wavefrontCellCount,
    };
  }

  /* ---------- Helpers for Tiny Tapeout CRC-8 & Cell Pin Extraction ---------- */
  function crc8_0x07(bytes) {
    let crc = 0;
    for (let i = 0; i < bytes.length; i++) {
      crc ^= (bytes[i] & 0xff);
      for (let b = 0; b < 8; b++) {
        if (crc & 0x80) {
          crc = ((crc << 1) ^ 0x07) & 0xff;
        } else {
          crc = (crc << 1) & 0xff;
        }
      }
    }
    return crc;
  }

  function buildTinyTapeoutLiveState(gateDag, cycleSeed) {
    const seed = Math.max(0, Number(cycleSeed) | 0);
    const b0 = 0x55 ^ ((seed * 13) & 0x7f);
    const payload = [
      0xd3,
      0x42,
      ((seed % 8) + 1) & 0xff,
    ];
    const goodCrc = crc8_0x07(payload);

    let q = null;
    // Step 1: clear CRC + shift first feature slice
    q = evaluateGateDag(gateDag, { ena: 1, rst_n: 1, ui_in: b0, uio_in: (1 << 4) | (1 << 3) }, q, true).dffQ;
    // Steps 2..4: shift 3 feature bytes & step CRC-8
    for (let k = 0; k < payload.length; k++) {
      const modBits = k === 2 ? 3 : 0;
      const st = {
        ena: 1,
        rst_n: 1,
        ui_in: payload[k] ^ ((k === 1 ? seed * 7 : 0) & 0x3f),
        uio_in: (1 << 5) | (1 << 3) | modBits,
      };
      // Keep exact CRC payload byte on ui_in when stepping CRC:
      st.ui_in = payload[k];
      q = evaluateGateDag(gateDag, st, q, true).dffQ;
    }
    // Step 5: latch valid CRC-8 packet into DFFs
    const latchStim = { ena: 1, rst_n: 1, ui_in: goodCrc, uio_in: (1 << 6) | (1 << 5) | 3 };
    const latchedQ = evaluateGateDag(gateDag, latchStim, q, true).dffQ;

    const prevStim = { ena: 1, rst_n: 1, ui_in: 0x00, uio_in: 1 };
    const currStim = { ena: 1, rst_n: 1, ui_in: payload[2] ^ 0xa5, uio_in: (1 << 5) | 3 };
    return {
      dffQ: latchedQ,
      prevStim,
      currStim,
    };
  }

  function pickDefaultMosfetCellId(die) {
    if (!die || !Array.isArray(die.instances) || die.instances.length === 0) {
      return null;
    }
    const tier1 = new Set([
      'AOI21_X1',
      'OAI21_X1',
      'AOI22_X1',
      'OAI22_X1',
      'MUX2_X1',
      'XOR2_X1',
      'NAND3_X1',
      'NOR3_X1',
    ]);
    const tier2 = new Set(['NAND2_X1', 'NOR2_X1']);
    const critIds = (die.critical_path && die.critical_path.critical_cell_ids) || [];
    for (let i = 0; i < critIds.length; i++) {
      const inst = die.instances[Number(critIds[i])];
      if (inst && tier1.has(inst.cell)) return inst.id;
    }
    for (let i = 0; i < critIds.length; i++) {
      const inst = die.instances[Number(critIds[i])];
      if (inst && tier2.has(inst.cell)) return inst.id;
    }
    if (critIds.length > 0 && die.instances[Number(critIds[0])]) {
      return die.instances[Number(critIds[0])].id;
    }
    const firstActive = die.instances.find((inst) => inst.cell !== 'FILL_X1');
    return firstActive ? firstActive.id : die.instances[0].id;
  }

  function buildTransistorFingers(cellType, pinMap, outVal) {
    const v = (k) => (pinMap[k] ? 1 : 0);
    if (cellType === 'FILL_X1') {
      return [];
    }
    if (cellType === 'TIEHI_X1') {
      return [{ label: 'CLAMP_LO', pinName: 'VSS_TIE', gateV: 0, pmosOn: true, nmosOn: false }];
    }
    if (cellType === 'TIELO_X1') {
      return [{ label: 'CLAMP_HI', pinName: 'VDD_TIE', gateV: 1, pmosOn: false, nmosOn: true }];
    }
    if (cellType === 'BUF_X1') {
      const a = v('A');
      const n1 = 1 ^ a;
      return [
        { label: 'A', pinName: 'A', gateV: a, pmosOn: a === 0, nmosOn: a === 1 },
        { label: '!A', pinName: 'int_n1', gateV: n1, pmosOn: n1 === 0, nmosOn: n1 === 1 },
      ];
    }
    if (cellType === 'XOR2_X1') {
      const a = v('A');
      const b = v('B');
      const na = 1 ^ a;
      const nb = 1 ^ b;
      return [
        { label: 'A', pinName: 'A', gateV: a, pmosOn: a === 0, nmosOn: a === 1 },
        { label: '!A', pinName: 'inv_A', gateV: na, pmosOn: na === 0, nmosOn: na === 1 },
        { label: 'B', pinName: 'B', gateV: b, pmosOn: b === 0, nmosOn: b === 1 },
        { label: '!B', pinName: 'inv_B', gateV: nb, pmosOn: nb === 0, nmosOn: nb === 1 },
        { label: 'XOR', pinName: 'aoi_out', gateV: 1 ^ outVal, pmosOn: outVal === 1, nmosOn: outVal === 0 },
      ];
    }
    if (cellType === 'MUX2_X1') {
      const a = v('A');
      const b = v('B');
      const s = v('S');
      const ns = 1 ^ s;
      return [
        { label: 'A', pinName: 'A', gateV: a, pmosOn: a === 0, nmosOn: a === 1 },
        { label: '!S', pinName: 'inv_S', gateV: ns, pmosOn: ns === 0, nmosOn: ns === 1 },
        { label: 'B', pinName: 'B', gateV: b, pmosOn: b === 0, nmosOn: b === 1 },
        { label: 'S', pinName: 'S', gateV: s, pmosOn: s === 0, nmosOn: s === 1 },
      ];
    }
    if (cellType === 'DFF_P') {
      const d = v('D');
      const clk = v('CLK');
      const nclk = 1 ^ clk;
      const nq = 1 ^ (outVal & 1);
      return [
        { label: 'D', pinName: 'D', gateV: d, pmosOn: d === 0, nmosOn: d === 1, island: 0 },
        { label: '!CLK', pinName: 'm_pass', gateV: nclk, pmosOn: nclk === 0, nmosOn: nclk === 1, island: 0 },
        { label: 'CLK', pinName: 's_pass', gateV: clk, pmosOn: clk === 0, nmosOn: clk === 1, island: 1 },
        { label: '!Q', pinName: 's_hold', gateV: nq, pmosOn: nq === 0, nmosOn: nq === 1, island: 1 },
      ];
    }

    const spec = CELL_PIN_SPECS[cellType] || CELL_PIN_SPECS.INV_X1;
    return spec.inputs.map((pname) => {
      const gv = v(pname);
      return {
        label: pname,
        pinName: pname,
        gateV: gv,
        pmosOn: gv === 0,
        nmosOn: gv === 1,
      };
    });
  }

  function extractCellPinState(die, cellIdx, waveState, pinOverrides = null, dffLatchOverride = null) {
    if (!die || !die.instances || !die.gate_dag) return null;
    const idx = Number(cellIdx);
    const inst = die.instances[idx];
    if (!inst) return null;
    const ctype = inst.cell;
    const spec = CELL_PIN_SPECS[ctype] || CELL_PIN_SPECS.INV_X1;
    const row = die.gate_dag.cells[idx] || [spec.op, -1, -1, -1, -1, -1, 0, 0];
    const mac = (die.cell_macros && die.cell_macros[ctype]) || {};

    const netVals = waveState && waveState.netValue ? waveState.netValue : null;
    const overrides = pinOverrides || {};
    const hasOverride = Object.keys(overrides).length > 0 || dffLatchOverride !== null;

    const pinMap = {};
    const inputPins = spec.inputs.map((pname, k) => {
      const nid = row[2 + k] !== undefined ? row[2 + k] : -1;
      const waferV = nid >= 0 && netVals ? (netVals[nid] & 1) : 0;
      const isOver = Object.prototype.hasOwnProperty.call(overrides, pname);
      const val = isOver ? (Number(overrides[pname]) & 1) : waferV;
      pinMap[pname] = val;
      return {
        name: pname,
        nid,
        waferV,
        voltage: val,
        overridden: isOver,
      };
    });

    const outNid = row[1];
    const waferOutV = outNid >= 0 && netVals ? (netVals[outNid] & 1) : 0;
    let qVal = waferOutV;
    if (ctype === 'DFF_P' && dffLatchOverride !== null && dffLatchOverride !== undefined) {
      qVal = Number(dffLatchOverride) & 1;
    }
    const outVoltage = spec.output
      ? (hasOverride ? spec.evalFn(pinMap, qVal) : waferOutV)
      : 0;

    const fingers = buildTransistorFingers(ctype, pinMap, outVoltage);
    const isCrit = Boolean(
      die.critical_path &&
      Array.isArray(die.critical_path.critical_cell_ids) &&
      die.critical_path.critical_cell_ids.some((id) => Number(id) === idx)
    );

    return {
      idx,
      id: inst.id,
      cellType: ctype,
      group: inst.group || 'comb',
      cones: inst.cones || [],
      xNm: inst.x,
      yNm: inst.y,
      widthNm: mac.width_nm || 1440,
      heightNm: mac.height_nm || 2720,
      pmosCount: mac.pmos_count !== undefined ? mac.pmos_count : fingers.length,
      nmosCount: mac.nmos_count !== undefined ? mac.nmos_count : fingers.length,
      mosfetCount: mac.mosfet_count !== undefined ? mac.mosfet_count : fingers.length * 2,
      expr: spec.expr,
      topology: spec.topology,
      inputPins,
      outputPin: spec.output
        ? { name: spec.output, nid: outNid, voltage: outVoltage, waferV: waferOutV }
        : null,
      fingers,
      arrPs: row[6] / 10,
      stageDelayPs: row[7] / 10,
      inWavefront: Boolean(waveState && waveState.cellWavefront && waveState.cellWavefront[idx]),
      toggling: Boolean(waveState && waveState.cellToggling && waveState.cellToggling[idx]),
      isCrit,
      hasOverride,
    };
  }

  /* ==========================================================================
   * CANVAS A · `#cvHelix3D` — 3D Electromagnetic Complex I/Q Corkscrew & 3-Wall Box
   * ========================================================================== */
  const PHASE_PALETTE = [
    '#1D4ED8', // 0 deg: Cobalt
    '#0369A1', // 30 deg: Deep Cerulean
    '#0F766E', // 60 deg: Teal
    '#15803D', // 90 deg: Emerald
    '#4D7C0F', // 120 deg: Olive-Emerald
    '#B45309', // 150 deg: Amber
    '#C2410C', // 180 deg: Vermilion
    '#B91C1C', // 210 deg: Crimson
    '#9F1239', // 240 deg: Rose-Crimson
    '#7E22CE', // 270 deg: Royal Violet
    '#4338CA', // 300 deg: Indigo
    '#1E40AF', // 330 deg: Navy-Cobalt
  ];

  function phaseToColor(iVal, qVal) {
    const ang = Math.atan2(qVal, iVal); // -PI..PI
    const norm = (ang < 0 ? ang + Math.PI * 2 : ang) / (Math.PI * 2);
    const idx = Math.floor(norm * PHASE_PALETTE.length) % PHASE_PALETTE.length;
    return PHASE_PALETTE[idx];
  }

  function drawHelix3D(canvas, opts) {
    if (!canvas || typeof canvas.getContext !== 'function') return null;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    const dpr = Math.min((rootGlobal && rootGlobal.devicePixelRatio) || 1, 2.5);
    const rect = typeof canvas.getBoundingClientRect === 'function'
      ? canvas.getBoundingClientRect()
      : { width: canvas.width, height: canvas.height };
    const w = Math.max(1, Math.floor(rect.width || canvas.width || 960));
    const h = Math.max(1, Math.floor(rect.height || canvas.height || 300));
    const pw = Math.round(w * dpr);
    const ph = Math.round(h * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Warm archival drafting background
    ctx.fillStyle = '#FDFCF9';
    ctx.fillRect(0, 0, w, h);

    const iArr = (opts && opts.iArr) || [];
    const qArr = (opts && opts.qArr) || [];
    const nTotal = Math.min(iArr.length, qArr.length);
    if (nTotal === 0) return null;

    const cycle = Math.max(0, Math.min(nTotal - 1, Number(opts.cycle || 0) | 0));
    const zoomSpan = Number(opts.zoomSpan || 0);
    let wStart = 0;
    let wEnd = nTotal - 1;
    if (zoomSpan > 0 && zoomSpan < nTotal) {
      const half = Math.floor(zoomSpan / 2);
      wStart = Math.max(0, cycle - half);
      wEnd = Math.min(nTotal - 1, wStart + zoomSpan);
      wStart = Math.max(0, wEnd - zoomSpan);
    }

    const adcWidth = Math.max(4, Number(opts.adcWidth || 10));
    let rMax = 1 << (adcWidth - 1);
    for (let k = wStart; k <= wEnd; k++) {
      const ai = Math.abs(iArr[k]);
      const aq = Math.abs(qArr[k]);
      if (ai > rMax) rMax = ai;
      if (aq > rMax) rMax = aq;
    }
    rMax = Math.max(4, rMax);

    const cam = (opts && opts.cam) || {};
    const yaw = Number.isFinite(cam.yaw) ? cam.yaw : -0.46;
    const pitch = Number.isFinite(cam.pitch) ? cam.pitch : 0.38;
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);

    // World box: X in [-L, +L] (time), Y in [-1, +1] (In-Phase I), Z in [-1, +1] (Quadrature Q)
    const L = w < 560 ? 1.38 : 1.88;
    let scaleBase = 1;
    let cx = 0;
    let cy = 0;
    const camDist = 5.6;

    const project = (wx, wy, wz) => {
      // Rotate around vertical Y axis by yaw, then tilt by pitch around X axis
      const x1 = wx * cosY + wz * sinY;
      const z1 = -wx * sinY + wz * cosY;
      const y2 = wy * cosP - z1 * sinP;
      const z2 = wy * sinP + z1 * cosP;
      const persp = camDist / Math.max(1.8, camDist - z2 * 0.65);
      return [
        cx + x1 * scaleBase * persp,
        cy - y2 * scaleBase * persp,
        z2,
        persp,
      ];
    };

    // Fit the projected time/I/Q box, including the near face, between the readouts.
    const corners = [];
    for (const x of [-L, L]) for (const y of [-1, 1]) for (const z of [-1, 1]) {
      corners.push(project(x, y, z));
    }
    const xs = corners.map(p => p[0]);
    const ys = corners.map(p => p[1]);
    const xLo = Math.min(...xs), xHi = Math.max(...xs);
    const yLo = Math.min(...ys), yHi = Math.max(...ys);
    scaleBase = Math.min(Math.max(1, w - 28) / (xHi - xLo), Math.max(1, h - 66) / (yHi - yLo));
    cx = (w - (xLo + xHi) * scaleBase) / 2;
    cy = (h - (yLo + yHi) * scaleBase) / 2;

    const spanDen = Math.max(1, wEnd - wStart);
    const uOf = (idx) => -L + ((idx - wStart) / spanDen) * (2 * L);
    const nOf = (v) => Math.max(-1.05, Math.min(1.05, v / rMax));

    // Choose non-occluding projection walls automatically from camera orientation:
    // Back wall is Z = -1 (or +1 if cosY < 0), Floor is Y = -1 (always below since pitch > 0),
    // End-cap is X = +L (or -L if sinY > 0.65)
    const zWall = cosY >= 0 ? -1 : 1;
    const yFloor = -1;
    const xCap = sinY <= 0.55 ? L : -L;

    // 1. Draw 3 Architectural Projection Walls (Back Wall, Floor, End-Cap)
    const backPts = [
      project(-L, -1, zWall),
      project(L, -1, zWall),
      project(L, 1, zWall),
      project(-L, 1, zWall),
    ];
    fillStrokePoly(ctx, backPts, 'rgba(244, 240, 232, 0.72)', '#D5CCB8', 1.0);

    const floorPts = [
      project(-L, yFloor, -1),
      project(L, yFloor, -1),
      project(L, yFloor, 1),
      project(-L, yFloor, 1),
    ];
    fillStrokePoly(ctx, floorPts, 'rgba(238, 232, 219, 0.68)', '#D5CCB8', 1.0);

    const capPts = [
      project(xCap, -1, -1),
      project(xCap, -1, 1),
      project(xCap, 1, 1),
      project(xCap, 1, -1),
    ];
    fillStrokePoly(ctx, capPts, 'rgba(235, 242, 252, 0.52)', '#B8C4D8', 1.1);

    // Graticules on Back Wall (I=0 axis & time divisions) and Floor (Q=0 axis)
    ctx.strokeStyle = '#DDD5C4';
    ctx.lineWidth = 0.85;
    for (let g = -3; g <= 3; g++) {
      const ug = (g / 4) * L;
      const b0 = project(ug, -1, zWall);
      const b1 = project(ug, 1, zWall);
      const f0 = project(ug, yFloor, -1);
      const f1 = project(ug, yFloor, 1);
      ctx.beginPath();
      ctx.moveTo(b0[0], b0[1]);
      ctx.lineTo(b1[0], b1[1]);
      ctx.moveTo(f0[0], f0[1]);
      ctx.lineTo(f1[0], f1[1]);
      ctx.stroke();
    }

    // Zero-reference axes on Back Wall (I=0), Floor (Q=0), End-Cap (I=0, Q=0), and central 3D propagation spine
    ctx.strokeStyle = '#BFB59E';
    ctx.lineWidth = 1.0;
    const bwZ0 = project(-L, 0, zWall);
    const bwZ1 = project(L, 0, zWall);
    const flZ0 = project(-L, yFloor, 0);
    const flZ1 = project(L, yFloor, 0);
    const cpH0 = project(xCap, 0, -1);
    const cpH1 = project(xCap, 0, 1);
    const cpV0 = project(xCap, -1, 0);
    const cpV1 = project(xCap, 1, 0);
    ctx.beginPath();
    ctx.moveTo(bwZ0[0], bwZ0[1]);
    ctx.lineTo(bwZ1[0], bwZ1[1]);
    ctx.moveTo(flZ0[0], flZ0[1]);
    ctx.lineTo(flZ1[0], flZ1[1]);
    ctx.moveTo(cpH0[0], cpH0[1]);
    ctx.lineTo(cpH1[0], cpH1[1]);
    ctx.moveTo(cpV0[0], cpV0[1]);
    ctx.lineTo(cpV1[0], cpV1[1]);
    ctx.stroke();

    // Unit amplitude circle on Right End-Cap constellation plane
    ctx.strokeStyle = 'rgba(29, 78, 216, 0.30)';
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    for (let s = 0; s <= 36; s++) {
      const a = (s / 36) * Math.PI * 2;
      const p = project(xCap, Math.sin(a) * 0.78, Math.cos(a) * 0.78);
      if (s === 0) ctx.moveTo(p[0], p[1]);
      else ctx.lineTo(p[0], p[1]);
    }
    ctx.stroke();

    // Build sampled vertex list for crisp 60fps rendering
    const count = wEnd - wStart + 1;
    const maxPts = 360;
    const stride = count > maxPts ? Math.ceil(count / maxPts) : 1;
    const indices = [];
    for (let k = wStart; k <= wEnd; k += stride) {
      indices.push(k);
    }
    if (indices[indices.length - 1] !== wEnd) indices.push(wEnd);

    // 2. Orthographic Projection 1: Back Wall Shadow Trace I[t] (Cobalt)
    ctx.strokeStyle = 'rgba(29, 78, 216, 0.76)';
    ctx.lineWidth = 1.55;
    ctx.beginPath();
    for (let m = 0; m < indices.length; m++) {
      const k = indices[m];
      const p = project(uOf(k), nOf(iArr[k]), zWall);
      if (m === 0) ctx.moveTo(p[0], p[1]);
      else ctx.lineTo(p[0], p[1]);
    }
    ctx.stroke();

    // 3. Orthographic Projection 2: Floor Shadow Trace Q[t] (Emerald/Teal)
    ctx.strokeStyle = 'rgba(15, 118, 110, 0.78)';
    ctx.lineWidth = 1.55;
    ctx.beginPath();
    for (let m = 0; m < indices.length; m++) {
      const k = indices[m];
      const p = project(uOf(k), yFloor, nOf(qArr[k]));
      if (m === 0) ctx.moveTo(p[0], p[1]);
      else ctx.lineTo(p[0], p[1]);
    }
    ctx.stroke();

    // 4. Orthographic Projection 3: End-Cap Constellation Scatter Trail (I[k], Q[k])
    ctx.fillStyle = 'rgba(29, 78, 216, 0.28)';
    const trailStride = Math.max(1, Math.floor(indices.length / 96));
    for (let m = 0; m < indices.length; m += trailStride) {
      const k = indices[m];
      const p = project(xCap, nOf(iArr[k]), nOf(qArr[k]));
      ctx.fillRect(p[0] - 1.5, p[1] - 1.5, 3, 3);
    }

    // Central 3D Time Propagation Spine (I=0, Q=0)
    const sp0 = project(-L, 0, 0);
    const sp1 = project(L, 0, 0);
    ctx.save();
    ctx.strokeStyle = 'rgba(107, 101, 94, 0.45)';
    ctx.lineWidth = 1.0;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(sp0[0], sp0[1]);
    ctx.lineTo(sp1[0], sp1[1]);
    ctx.stroke();
    ctx.restore();

    // 5. Volumetric 3D Corkscrew Trajectory Ribbon + Radial E-Field Phasor Spokes
    const spokeEvery = Math.max(1, Math.floor(indices.length / 44));
    for (let m = 0; m < indices.length; m += spokeEvery) {
      const k = indices[m];
      const u = uOf(k);
      const inrm = nOf(iArr[k]);
      const qnrm = nOf(qArr[k]);
      const pAxis = project(u, 0, 0);
      const pTip = project(u, inrm, qnrm);
      ctx.strokeStyle = 'rgba(180, 83, 9, 0.20)';
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.moveTo(pAxis[0], pAxis[1]);
      ctx.lineTo(pTip[0], pTip[1]);
      ctx.stroke();
    }

    let prevPt = null;
    for (let m = 0; m < indices.length; m++) {
      const k = indices[m];
      const iv = iArr[k];
      const qv = qArr[k];
      const pt = project(uOf(k), nOf(iv), nOf(qv));
      if (prevPt) {
        const depthFactor = Math.max(0.55, Math.min(1.55, 0.95 + pt[2] * 0.28));
        ctx.strokeStyle = phaseToColor(iv, qv);
        ctx.lineWidth = 2.15 * depthFactor;
        ctx.beginPath();
        ctx.moveTo(prevPt[0], prevPt[1]);
        ctx.lineTo(pt[0], pt[1]);
        ctx.stroke();
      }
      prevPt = pt;
    }

    // 6. Active Cursor Sample `S.cycle`: 3-Wall Dashed Drop-Lines, End-Cap Phasor Vector & Glowing 3D Ring
    const curU = uOf(cycle);
    const curI = iArr[cycle];
    const curQ = qArr[cycle];
    const curIn = nOf(curI);
    const curQn = nOf(curQ);

    const pCur = project(curU, curIn, curQn);
    const pAxisCur = project(curU, 0, 0);
    const pBackCur = project(curU, curIn, zWall);
    const pFloorCur = project(curU, yFloor, curQn);
    const pCapOrigin = project(xCap, 0, 0);
    const pCapCur = project(xCap, curIn, curQn);

    ctx.save();
    ctx.setLineDash([3.5, 3]);
    ctx.lineWidth = 1.15;
    // Drop-line to Back Wall (I)
    ctx.strokeStyle = '#1D4ED8';
    ctx.beginPath();
    ctx.moveTo(pCur[0], pCur[1]);
    ctx.lineTo(pBackCur[0], pBackCur[1]);
    ctx.stroke();
    // Drop-line to Floor (Q)
    ctx.strokeStyle = '#0F766E';
    ctx.beginPath();
    ctx.moveTo(pCur[0], pCur[1]);
    ctx.lineTo(pFloorCur[0], pFloorCur[1]);
    ctx.stroke();
    // Drop-line to Right End-Cap (I, Q)
    ctx.strokeStyle = '#C2410C';
    ctx.beginPath();
    ctx.moveTo(pCur[0], pCur[1]);
    ctx.lineTo(pCapCur[0], pCapCur[1]);
    ctx.stroke();
    ctx.restore();

    // Live Phasor Vector on Right End-Cap (0,0) -> (I[cycle], Q[cycle])
    ctx.strokeStyle = '#C2410C';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(pCapOrigin[0], pCapOrigin[1]);
    ctx.lineTo(pCapCur[0], pCapCur[1]);
    ctx.stroke();

    // Glowing transverse 3D cursor ring at t = S.cycle
    const curRad = Math.max(0.08, Math.hypot(curIn, curQn));
    ctx.strokeStyle = 'rgba(217, 119, 6, 0.75)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let s = 0; s <= 28; s++) {
      const a = (s / 28) * Math.PI * 2;
      const pr = project(curU, Math.sin(a) * curRad, Math.cos(a) * curRad);
      if (s === 0) ctx.moveTo(pr[0], pr[1]);
      else ctx.lineTo(pr[0], pr[1]);
    }
    ctx.stroke();

    // Cursor radial phasor spoke at t = S.cycle
    ctx.strokeStyle = '#B45309';
    ctx.lineWidth = 2.3;
    ctx.beginPath();
    ctx.moveTo(pAxisCur[0], pAxisCur[1]);
    ctx.lineTo(pCur[0], pCur[1]);
    ctx.stroke();

    // Wall projection dots & main 3D cursor bead
    const drawDot = (pt, r, fill, stroke) => {
      ctx.beginPath();
      ctx.arc(pt[0], pt[1], r, 0, Math.PI * 2);
      ctx.fillStyle = fill;
      ctx.fill();
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
    };
    drawDot(pBackCur, 3.6, '#1D4ED8', '#FDFCF9');
    drawDot(pFloorCur, 3.6, '#0F766E', '#FDFCF9');
    drawDot(pCapCur, 4.2, '#C2410C', '#FDFCF9');
    drawDot(pCur, 5.4, '#F59E0B', '#1A1917');

    // Front Wireframe Frame Edges for crisp architectural closure
    ctx.strokeStyle = 'rgba(158, 146, 123, 0.55)';
    ctx.lineWidth = 0.9;
    const zFront = -zWall;
    const fTop0 = project(-L, 1, zFront);
    const fTop1 = project(L, 1, zFront);
    const fBot0 = project(-L, -1, zFront);
    const fBot1 = project(L, -1, zFront);
    ctx.beginPath();
    ctx.moveTo(fTop0[0], fTop0[1]);
    ctx.lineTo(fTop1[0], fTop1[1]);
    ctx.moveTo(fBot0[0], fBot0[1]);
    ctx.lineTo(fBot1[0], fBot1[1]);
    ctx.moveTo(fTop0[0], fTop0[1]);
    ctx.lineTo(fBot0[0], fBot0[1]);
    ctx.stroke();

    // Non-overlapping corner HUD legends (strictly pre-decode neutral I/Q observables)
    const mag = Math.hypot(curI, curQ);
    const phaseDeg = (Math.atan2(curQ, curI) * 180) / Math.PI;
    const narrowHelix = w < 560;
    const maxHelixChipW = Math.max(80, w - 16);
    drawChip(
      ctx,
      8,
      8,
      narrowHelix
        ? `clk ${cycle} · I=${curI >= 0 ? '+' : ''}${curI}`
        : `clk ${cycle} [${wStart}..${wEnd}] · Back: I[n]=${curI >= 0 ? '+' : ''}${curI}`,
      '#1D4ED8',
      undefined,
      undefined,
      narrowHelix ? 11 : 10.5,
      maxHelixChipW
    );
    drawChip(
      ctx,
      8,
      h - 27,
      narrowHelix
        ? `Q=${curQ >= 0 ? '+' : ''}${curQ} · |IQ|=${mag.toFixed(1)} ∠${phaseDeg >= 0 ? '+' : ''}${phaseDeg.toFixed(1)}°`
        : `Floor: Q[n]=${curQ >= 0 ? '+' : ''}${curQ} · End-Cap Phasor: |IQ|=${mag.toFixed(1)} ∠${phaseDeg >= 0 ? '+' : ''}${phaseDeg.toFixed(1)}°`,
      '#0F766E',
      undefined,
      undefined,
      narrowHelix ? 11 : 10.5,
      maxHelixChipW
    );

    return {
      iVal: curI,
      qVal: curQ,
      mag,
      phaseDeg,
      wStart,
      wEnd,
    };
  }

  /* ==========================================================================
   * CANVAS B · `#cvSilicon3D` — Volumetric 3D 130 nm CMOS Wafer & Dual-Die Race
   * ========================================================================== */
  function drawWaferViewport(ctx, vp, die, waveState, opts, outCellBoxes) {
    if (!die) return;
    const vx = vp.x;
    const vy = vp.y;
    const vw = vp.w;
    const vh = vp.h;

    const dw = die.die_width_nm;
    const dh = die.die_height_nm;
    const cxNm = dw * 0.5;
    const cyNm = dh * 0.5;
    const diagNm = Math.hypot(dw, dh);

    const cam = opts.cam || {};
    const isoMode = cam.isoMode !== false;
    const yaw = isoMode ? (Number.isFinite(cam.yaw) ? cam.yaw : -0.58) : 0;
    const pitch = isoMode ? (Number.isFinite(cam.pitch) ? cam.pitch : 0.88) : 0;
    const zoom = Number.isFinite(cam.zoom) ? cam.zoom : 1.08;
    const explode = isoMode ? Math.max(1.0, Math.min(7.5, Number(opts.explode || 2.4))) : 0;

    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);

    const compact = opts.phone || vw < 520;
    // Physical 6-stratum Z heights in nm
    const uZ = Math.max(920, diagNm * (compact ? 0.024 : 0.0128));
    const zSubBot = isoMode ? -uZ * 1.85 : 0;
    const zSubTop = 0;

    const thickScale = Math.min(1.85, 0.72 + 0.28 * explode);
    const z0WellTop = isoMode ? uZ * 0.22 : 0;
    const z1DiffBot = isoMode ? uZ * 0.72 * explode : 0;
    const z1DiffTop = z1DiffBot + (isoMode ? uZ * 0.34 * thickScale : 0);
    const z2PolyBot = isoMode ? uZ * 1.62 * explode : 0;
    const z2PolyTop = z2PolyBot + (isoMode ? uZ * 0.40 * thickScale : 0);
    const z3M1Bot = isoMode ? uZ * 2.68 * explode : 0;
    const z3M1Top = z3M1Bot + (isoMode ? uZ * 0.42 * thickScale : 0);
    const z4M2Bot = isoMode ? uZ * 3.92 * explode : 0;
    const z4M2Top = z4M2Bot + (isoMode ? uZ * 0.44 * thickScale : 0);
    const z5M3Bot = isoMode ? uZ * 5.24 * explode : 0;
    const z5M3Top = z5M3Bot + (isoMode ? uZ * 0.48 * thickScale : 0);

    // Fit the full projected stack. Leave room for the desktop layer legend.
    const layered = !compact && !opts.isSplit && isoMode && explode >= 1.6;
    const spanX = dw * Math.abs(cosY) + dh * Math.abs(sinY);
    const spanY = (dw * Math.abs(sinY) + dh * Math.abs(cosY)) * cosP + (z5M3Top - zSubBot) * sinP;
    const legend = layered ? 104 : 0;
    const pad = compact ? 14 : 40;
    const baseScale = Math.min(Math.max(1, vw - legend - pad) / spanX,
                               Math.max(1, vh - pad) / spanY) * zoom / 1.08;
    const ox = vx + (vw + legend) / 2 + (cam.panX || 0);
    const oy = vy + (vh + (z5M3Top + zSubBot) * sinP * baseScale) / 2 + (cam.panY || 0);

    const proj = (xNm, yNm, zNm) => {
      const dx = xNm - cxNm;
      const dy = cyNm - yNm;
      const rx = dx * cosY - dy * sinY;
      const ry = dx * sinY + dy * cosY;
      return [
        ox + rx * baseScale,
        oy + (ry * cosP - zNm * sinP) * baseScale,
      ];
    };

    // Determine which 2 vertical prism side walls face the viewer for any axis-aligned [x0,x1]x[y0,y1] box
    const xFrontIsMax = sinY >= 0;
    const yFrontIsMax = cosY <= 0;

    const drawQuad = (x0, y0, x1, y1, z, fill, stroke, lw) => {
      const p0 = proj(x0, y0, z);
      const p1 = proj(x1, y0, z);
      const p2 = proj(x1, y1, z);
      const p3 = proj(x0, y1, z);
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.lineTo(p3[0], p3[1]);
      closePathSafe(ctx, p0[0], p0[1]);
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lw || 0.8;
        ctx.stroke();
      }
      return [p0, p1, p2, p3];
    };

    const drawPrism = (x0, y0, x1, y1, zBot, zTop, topCol, sideXCol, sideYCol, strokeCol, lw) => {
      if (!isoMode || zTop - zBot <= 1 || (zTop - zBot) * sinP * baseScale < 0.85) {
        return drawQuad(x0, y0, x1, y1, zTop, topCol, strokeCol, lw);
      }
      // X-facing vertical wall
      const xf = xFrontIsMax ? x1 : x0;
      const xw0 = proj(xf, y0, zBot);
      const xw1 = proj(xf, y1, zBot);
      const xw2 = proj(xf, y1, zTop);
      const xw3 = proj(xf, y0, zTop);
      fillStrokePoly(ctx, [xw0, xw1, xw2, xw3], sideXCol || topCol, null, 0);

      // Y-facing vertical wall
      const yf = yFrontIsMax ? y1 : y0;
      const yw0 = proj(x0, yf, zBot);
      const yw1 = proj(x1, yf, zBot);
      const yw2 = proj(x1, yf, zTop);
      const yw3 = proj(x0, yf, zTop);
      fillStrokePoly(ctx, [yw0, yw1, yw2, yw3], sideYCol || sideXCol || topCol, null, 0);

      // Top face
      return drawQuad(x0, y0, x1, y1, zTop, topCol, strokeCol, lw);
    };

    const layers = opts.layers || { wells: true, poly: true, rails: true, routing: true, crit: true };
    const coneMode = opts.activeCone || '__all__';
    const selCellId = opts.selectedCellId;
    const mosfetCellId = opts.mosfetCellId;
    const critCellSet = new Set(((die.critical_path && die.critical_path.critical_cell_ids) || []).map(String));

    // ---- STRATUM z0: Extruded 3D P-Type Silicon Wafer Slab, Micron Scale Bar & N-Well Tubs ----
    drawPrism(0, 0, dw, dh, zSubBot, zSubTop, '#F5EFE2', '#DDD4C0', '#CBC0A8', '#9E927B', 1.35);

    const coreBbox = die.core_bbox_nm || [0, 0, dw, dh];
    drawQuad(coreBbox[0], coreBbox[1], coreBbox[2], coreBbox[3], zSubTop + 12, '#FAF7F0', '#C8BFA8', 0.9);

    if (!compact) {
      // Physical Micron Scale Bar along front-bottom wafer edge
      const barUm = dw >= 140000 ? 25 : 10;
      const barNm = barUm * 1000;
      const sb0 = proj(dw * 0.06, -dh * 0.045, zSubTop);
      const sb1 = proj(dw * 0.06 + barNm, -dh * 0.045, zSubTop);
      ctx.strokeStyle = '#57534E';
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(sb0[0], sb0[1]);
      ctx.lineTo(sb1[0], sb1[1]);
      ctx.moveTo(sb0[0], sb0[1] - 3.5);
      ctx.lineTo(sb0[0], sb0[1] + 3.5);
      ctx.moveTo(sb1[0], sb1[1] - 3.5);
      ctx.lineTo(sb1[0], sb1[1] + 3.5);
      ctx.stroke();
      ctx.fillStyle = '#57534E';
      ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillText(`${barUm} µm`, (sb0[0] + sb1[0]) * 0.5 - 14, sb0[1] + 12);
    }

    const instances = die.instances || [];
    const nInst = instances.length;
    const cellPxApprox = (die.row_height_nm || 2720) * baseScale;
    const denseDie = nInst > 900;
    const showCellDetail = !denseDie || cellPxApprox >= 11 || zoom >= 1.65;

    const isCellInFilter = (inst) => {
      if (selCellId !== null && selCellId !== undefined && !opts.isSplit) {
        return String(inst.id) === String(selCellId);
      }
      if (coneMode === '__all__' || opts.isSplit) return true;
      if (coneMode === '__crit__') return critCellSet.has(String(inst.id));
      return (inst.cones || []).includes(coneMode);
    };

    // Cell base footprints & N-Well tubs on z0
    for (let i = 0; i < nInst; i++) {
      const inst = instances[i];
      const mac = die.cell_macros && die.cell_macros[inst.cell];
      if (!mac) continue;
      const cw = mac.width_nm;
      const ch = mac.height_nm;
      const ix = inst.x;
      const iy = inst.y;
      const active = isCellInFilter(inst);
      const isCrit = critCellSet.has(String(inst.id));
      const isSel = !opts.isSplit && selCellId !== null && String(inst.id) === String(selCellId);
      const isProbe = mosfetCellId !== null && mosfetCellId !== undefined &&
        (!opts.probeDieId || opts.probeDieId === die.die_id) &&
        String(inst.id) === String(mosfetCellId);

      const inWave = waveState && waveState.cellWavefront[i] === 1;
      const outHigh = waveState && waveState.cellValue[i] === 1;

      ctx.globalAlpha = active ? 1.0 : 0.16;

      let fillCol = 'rgba(100, 116, 139, 0.11)';
      let strokeCol = 'rgba(140, 132, 118, 0.36)';
      let lw = 0.6;
      if (isSel || isProbe) {
        fillCol = 'rgba(253, 224, 71, 0.82)';
        strokeCol = '#1A1917';
        lw = 1.9;
      } else if (inWave) {
        fillCol = 'rgba(245, 158, 11, 0.68)';
        strokeCol = '#B45309';
        lw = 1.45;
      } else if (outHigh) {
        fillCol = 'rgba(37, 99, 235, 0.24)';
        strokeCol = isCrit && layers.crit ? '#D97706' : 'rgba(29, 78, 216, 0.48)';
        lw = isCrit && layers.crit ? 1.15 : 0.7;
      } else if (isCrit && layers.crit) {
        fillCol = 'rgba(245, 158, 11, 0.22)';
        strokeCol = '#B45309';
        lw = 1.05;
      }

      const qPts = drawQuad(ix, iy, ix + cw, iy + ch, z0WellTop, fillCol, strokeCol, lw);
      if (outCellBoxes) {
        let minX = qPts[0][0];
        let maxX = qPts[0][0];
        let minY = qPts[0][1];
        let maxY = qPts[0][1];
        for (let k = 1; k < 4; k++) {
          if (qPts[k][0] < minX) minX = qPts[k][0];
          if (qPts[k][0] > maxX) maxX = qPts[k][0];
          if (qPts[k][1] < minY) minY = qPts[k][1];
          if (qPts[k][1] > maxY) maxY = qPts[k][1];
        }
        // A clipped or panned gate must never steal a tap from the other die.
        if (maxX >= vx && minX <= vx + vw && maxY >= vy && minY <= vy + vh) {
          outCellBoxes.push({
            dieId: die.die_id, id: inst.id,
            minX: Math.max(vx, minX), maxX: Math.min(vx + vw, maxX),
            minY: Math.max(vy, minY), maxY: Math.min(vy + vh, maxY),
          });
        }
      }

      if (layers.wells && (showCellDetail || inWave || isSel || isProbe) && mac.polygons && mac.polygons.NWELL) {
        const nw = mac.polygons.NWELL;
        for (let p = 0; p < nw.length; p++) {
          const b = nw[p];
          drawQuad(ix + b[0], iy + b[1], ix + b[2], iy + b[3], z0WellTop + 8, 'rgba(21, 128, 61, 0.17)', null, 0);
        }
      }
    }
    ctx.globalAlpha = 1.0;

    // ---- STRATUM z1: Extruded 3D P+ / N+ Active Diffusion Islands ----
    if (layers.wells) {
      for (let i = 0; i < nInst; i++) {
        const inst = instances[i];
        const mac = die.cell_macros && die.cell_macros[inst.cell];
        if (!mac || !mac.polygons || !mac.polygons.DIFF) continue;
        const active = isCellInFilter(inst);
        const inWave = waveState && waveState.cellWavefront[i] === 1;
        const isFocus = inWave || (String(inst.id) === String(mosfetCellId));
        if (!showCellDetail && !isFocus && !(active && coneMode !== '__all__')) continue;

        ctx.globalAlpha = active ? 0.94 : 0.15;
        const ch = mac.height_nm;
        const df = mac.polygons.DIFF;
        for (let p = 0; p < df.length; p++) {
          const b = df[p];
          const isPmos = b[1] >= ch * 0.48;
          if (isPmos) {
            drawPrism(
              inst.x + b[0], inst.y + b[1], inst.x + b[2], inst.y + b[3],
              z1DiffBot, z1DiffTop,
              inWave ? '#F59E0B' : '#D97706',
              '#B45309', '#92400E', null, 0
            );
          } else {
            drawPrism(
              inst.x + b[0], inst.y + b[1], inst.x + b[2], inst.y + b[3],
              z1DiffBot, z1DiffTop,
              inWave ? '#10B981' : '#0284C7',
              '#0369A1', '#075985', null, 0
            );
          }
        }
      }
      ctx.globalAlpha = 1.0;
    }

    // ---- STRATUM z2: Extruded 3D 130 nm Crimson Polysilicon Gate Bridges ----
    if (layers.poly) {
      for (let i = 0; i < nInst; i++) {
        const inst = instances[i];
        const mac = die.cell_macros && die.cell_macros[inst.cell];
        if (!mac || !mac.polygons || !mac.polygons.POLY) continue;
        const active = isCellInFilter(inst);
        const inWave = waveState && waveState.cellWavefront[i] === 1;
        const outHigh = waveState && waveState.cellValue[i] === 1;
        const isFocus = inWave || (String(inst.id) === String(mosfetCellId));
        if (!showCellDetail && !isFocus && !(active && coneMode !== '__all__')) continue;

        ctx.globalAlpha = active ? 0.96 : 0.14;
        const pl = mac.polygons.POLY;
        // On dense zooms, draw main vertical gate fingers (even indices in mac.polygons.POLY)
        const step = denseDie && cellPxApprox < 18 ? 2 : 1;
        for (let p = 0; p < pl.length; p += step) {
          const b = pl[p];
          drawPrism(
            inst.x + b[0], inst.y + b[1], inst.x + b[2], inst.y + b[3],
            z2PolyBot, z2PolyTop,
            inWave ? '#FBBF24' : (outHigh ? '#DC2626' : '#991B1B'),
            inWave ? '#D97706' : '#7F1D1D',
            inWave ? '#B45309' : '#651717',
            null, 0
          );
        }
      }
      ctx.globalAlpha = 1.0;
    }

    // ---- STRATUM z3..z5: Extruded 3D VDD (1.8V) & VSS (0.0V) Power Busbars, Trunks & Stitch Vias ----
    if (layers.rails && die.power_rails) {
      for (let r = 0; r < die.power_rails.length; r++) {
        const pr = die.power_rails[r];
        const b = pr.bbox;
        const isVdd = pr.net === 'VDD';
        const pLayer = pr.layer || 'MET1';
        let pZLo = z3M1Bot;
        let pZHi = z3M1Top;
        if (pLayer === 'VIA1') {
          pZLo = z3M1Top;
          pZHi = z4M2Bot;
        } else if (pLayer === 'MET2') {
          pZLo = z4M2Bot;
          pZHi = z4M2Top;
        } else if (pLayer === 'VIA2') {
          pZLo = z4M2Top;
          pZHi = z5M3Bot;
        } else if (pLayer === 'MET3') {
          pZLo = z5M3Bot;
          pZHi = z5M3Top;
        }
        drawPrism(
          b[0], b[1], b[2], b[3],
          pZLo, pZHi,
          isVdd ? 'rgba(37, 99, 235, 0.50)' : 'rgba(71, 85, 105, 0.42)',
          isVdd ? 'rgba(29, 78, 216, 0.62)' : 'rgba(51, 65, 85, 0.55)',
          isVdd ? 'rgba(30, 64, 175, 0.68)' : 'rgba(30, 41, 59, 0.60)',
          isVdd ? 'rgba(29, 78, 216, 0.55)' : 'rgba(71, 85, 105, 0.48)',
          0.55
        );
      }
    }

    const routes = die.expanded_routes || [];
    const totalVias = (die.stats && die.stats.total_via_count) || 0;
    const viaStride = totalVias > 8000 && zoom < 1.8 ? 4 : (totalVias > 3000 && zoom < 1.25 ? 2 : 1);

    const drawViaShaft3D = (bx, zLo, zHi, isWave, isHigh) => {
      if (!isoMode) return;
      const cxV = (bx[0] + bx[2]) * 0.5;
      const cyV = (bx[1] + bx[3]) * 0.5;
      const pLo = proj(cxV, cyV, zLo);
      const pHi = proj(cxV, cyV, zHi);
      ctx.strokeStyle = isWave ? '#F59E0B' : (isHigh ? '#2563EB' : 'rgba(120, 113, 108, 0.58)');
      ctx.lineWidth = isWave ? Math.max(1.8, 1.75 * zoom)
        : Math.max(compact ? 0.45 : 0.8, Math.min(1.1 * zoom, (bx[2] - bx[0]) * baseScale));
      ctx.beginPath();
      ctx.moveTo(pLo[0], pLo[1]);
      ctx.lineTo(pHi[0], pHi[1]);
      ctx.stroke();
    };

    const routeVisible = (rt) => {
      const isCritRt = Boolean(rt.is_crit);
      if (!layers.routing && !(isCritRt && layers.crit)) return false;
      if (coneMode === '__crit__' && !opts.isSplit) return isCritRt;
      if (coneMode !== '__all__' && !opts.isSplit) return (rt.cones || []).includes(coneMode);
      return true;
    };

    // ---- VIA1 Vertical Tungsten Prism Shafts (z3M1Top -> z4M2Bot) ----
    if (isoMode) {
      for (let i = 0; i < routes.length; i++) {
        const rt = routes[i];
        if (!routeVisible(rt)) continue;
        const nid = rt.net;
        const isWave = Boolean(waveState && nid >= 0 && waveState.netWavefront[nid]);
        const isHigh = Boolean(waveState && nid >= 0 && waveState.netValue[nid]);
        const isCritRt = Boolean(rt.is_crit && layers.crit);
        const v1s = rt.v1 || [];
        const step = isWave || isCritRt ? 1 : viaStride;
        ctx.globalAlpha = isWave ? 1.0 : (isHigh || isCritRt ? 0.85 : 0.42);
        for (let k = 0; k < v1s.length; k += step) {
          drawViaShaft3D(v1s[k], z3M1Top, z4M2Bot, isWave, isHigh);
        }
      }
      ctx.globalAlpha = 1.0;
    }

    // ---- STRATUM z4: Extruded 3D MET2 Horizontal Copper Traces & Perimeter Bond Pads ----
    if (die.pins) {
      for (let p = 0; p < die.pins.length; p++) {
        const pin = die.pins[p];
        const b = pin.bbox;
        if (!b || b.length < 4) continue;
        const nid = pin.net;
        const isWave = Boolean(waveState && nid >= 0 && waveState.netWavefront[nid]);
        const isHigh = Boolean(waveState && nid >= 0 && waveState.netValue[nid]);
        const isOut = pin.direction === 'output';
        const topC = isWave ? '#FBBF24' : (isHigh ? (isOut ? '#16A34A' : '#2563EB') : (isOut ? '#64748B' : '#94A3B8'));
        const sideC = isWave ? '#D97706' : (isHigh ? (isOut ? '#15803D' : '#1D4ED8') : '#475569');
        drawPrism(b[0], b[1], b[2], b[3], z4M2Bot, z4M2Top + uZ * 0.14, topC, sideC, sideC, '#1A1917', 0.55);
      }
    }

    // Two-pass MET2 rendering: quiescent/energized first, active wavefront & critical path glowing on top
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < routes.length; i++) {
        const rt = routes[i];
        const m2s = rt.m2;
        if (!m2s || m2s.length === 0 || !routeVisible(rt)) continue;
        const nid = rt.net;
        const isWave = Boolean(waveState && nid >= 0 && waveState.netWavefront[nid]);
        const isHigh = Boolean(waveState && nid >= 0 && waveState.netValue[nid]);
        const isCritRt = Boolean(rt.is_crit && layers.crit);
        const hiPass = isWave || isCritRt;
        if ((pass === 0 && hiPass) || (pass === 1 && !hiPass)) continue;

        ctx.globalAlpha = isWave ? 1.0 : (isHigh ? 0.90 : (isCritRt ? 0.86 : 0.36));
        const topC = isWave ? '#FDE047' : (isHigh ? '#0284C7' : (isCritRt ? '#D97706' : '#64748B'));
        const sideC = isWave ? '#F59E0B' : (isHigh ? '#0369A1' : (isCritRt ? '#B45309' : '#475569'));
        const haloStroke = isWave ? 'rgba(245, 158, 11, 0.96)' : null;
        const haloLw = isWave ? 2.1 : 0;
        const zBoost = isWave ? uZ * 0.10 : 0;

        for (let k = 0; k < m2s.length; k++) {
          const b = m2s[k];
          if (denseDie && !hiPass && !isHigh && zoom < 1.4) {
            drawQuad(b[0], b[1], b[2], b[3], z4M2Top, topC, null, 0);
          } else {
            drawPrism(b[0], b[1], b[2], b[3], z4M2Bot, z4M2Top + zBoost, topC, sideC, sideC, haloStroke, haloLw);
          }
        }
      }
    }
    ctx.globalAlpha = 1.0;

    // ---- VIA2 Vertical Prism Shafts (z4M2Top -> z5M3Bot) ----
    if (isoMode) {
      for (let i = 0; i < routes.length; i++) {
        const rt = routes[i];
        if (!routeVisible(rt)) continue;
        const nid = rt.net;
        const isWave = Boolean(waveState && nid >= 0 && waveState.netWavefront[nid]);
        const isHigh = Boolean(waveState && nid >= 0 && waveState.netValue[nid]);
        const isCritRt = Boolean(rt.is_crit && layers.crit);
        const v2s = rt.v2 || [];
        const step = isWave || isCritRt ? 1 : viaStride;
        ctx.globalAlpha = isWave ? 1.0 : (isHigh || isCritRt ? 0.86 : 0.40);
        for (let k = 0; k < v2s.length; k += step) {
          drawViaShaft3D(v2s[k], z4M2Top, z5M3Bot, isWave, isHigh);
        }
      }
      ctx.globalAlpha = 1.0;
    }

    // ---- STRATUM z5: Extruded 3D MET3 Vertical Copper Highways ----
    for (let pass = 0; pass < 2; pass++) {
      for (let i = 0; i < routes.length; i++) {
        const rt = routes[i];
        const m3s = rt.m3;
        if (!m3s || m3s.length === 0 || !routeVisible(rt)) continue;
        const nid = rt.net;
        const isWave = Boolean(waveState && nid >= 0 && waveState.netWavefront[nid]);
        const isHigh = Boolean(waveState && nid >= 0 && waveState.netValue[nid]);
        const isCritRt = Boolean(rt.is_crit && layers.crit);
        const hiPass = isWave || isCritRt;
        if ((pass === 0 && hiPass) || (pass === 1 && !hiPass)) continue;

        ctx.globalAlpha = isWave ? 1.0 : (isHigh ? 0.94 : (isCritRt ? 0.88 : 0.36));
        const topC = isWave ? '#FEF08A' : (isHigh ? '#EA580C' : (isCritRt ? '#B45309' : '#78716C'));
        const sideC = isWave ? '#F59E0B' : (isHigh ? '#9A3412' : (isCritRt ? '#92400E' : '#57534E'));
        const haloStroke = isWave ? 'rgba(245, 158, 11, 0.98)' : null;
        const haloLw = isWave ? 2.3 : 0;
        const zBoost = isWave ? uZ * 0.12 : 0;

        for (let k = 0; k < m3s.length; k++) {
          const b = m3s[k];
          if (denseDie && !hiPass && !isHigh && zoom < 1.4) {
            drawQuad(b[0], b[1], b[2], b[3], z5M3Top, topC, null, 0);
          } else {
            drawPrism(b[0], b[1], b[2], b[3], z5M3Bot, z5M3Top + zBoost, topC, sideC, sideC, haloStroke, haloLw);
          }
        }
      }
    }
    ctx.globalAlpha = 1.0;

    // The cell footprint is below the routing. Keep its location visible through the stack.
    if (opts.probeDieId === die.die_id && selCellId != null && outCellBoxes) {
      const box = outCellBoxes.find(b => b.dieId === die.die_id && b.id === selCellId);
      if (box) {
        ctx.beginPath();
        ctx.arc((box.minX + box.maxX) / 2, (box.minY + box.maxY) / 2,
          Math.max(8, Math.hypot(box.maxX - box.minX, box.maxY - box.minY) * 0.5), 0, 2 * Math.PI);
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 5;
        ctx.stroke();
        ctx.strokeStyle = '#9A3412';
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }
    }

    // ---- Architectural 3D Stratum Callouts (`explode >= 1.6x`) ----
    if (layered) {
      const strata = [
        { z: (z5M3Bot + z5M3Top) * 0.5, label: 'z5 MET3', col: '#C2410C' },
        { z: (z4M2Bot + z4M2Top) * 0.5, label: 'z4 MET2 + VIA1', col: '#0369A1' },
        { z: (z3M1Bot + z3M1Top) * 0.5, label: 'z3 MET1 1.8V', col: '#1D4ED8' },
        { z: (z2PolyBot + z2PolyTop) * 0.5, label: 'z2 POLY 130nm', col: '#B91C1C' },
        { z: (z1DiffBot + z1DiffTop) * 0.5, label: 'z1 P+/N+ DIFF', col: '#B45309' },
        { z: zSubBot * 0.35, label: 'z0 P-SUB / N-WELL', col: '#15803D' },
      ];
      const anchorX = 0;
      const anchorY = dh * 0.65;
      const labelX = vx + 8;
      let lastLabelY = vy + 32;

      for (let s = 0; s < strata.length; s++) {
        const st = strata[s];
        const pEdge = proj(anchorX, anchorY, st.z);
        const ly = Math.max(lastLabelY, Math.min(vy + vh - 34 - (strata.length - 1 - s) * 18, pEdge[1] - 8));
        lastLabelY = ly + 18.5;

        const chip = drawChip(ctx, labelX, ly, st.label, st.col, 'rgba(253, 252, 249, 0.93)', '#D5CCB8', 9.5);
        ctx.save();
        ctx.strokeStyle = st.col;
        ctx.globalAlpha = 0.52;
        ctx.lineWidth = 0.9;
        ctx.setLineDash([2.5, 2.5]);
        ctx.beginPath();
        ctx.moveTo(labelX + chip.width + 2, ly + chip.height * 0.5);
        ctx.lineTo(pEdge[0], pEdge[1]);
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  function formatDieLiveOutputBadge(dieId, waveState, sealOutputs) {
    if (!waveState) return 'Gate-DAG ready';
    const isRfDie = dieId === 'logicnet_core' || dieId === 'gbdt_core';
    if (isRfDie && sealOutputs) {
      return 'Output: SEALED (predict in Sec 02)';
    }
    const out = waveState.outputs || {};
    if (isRfDie) {
      const modNames = ['IDLE', 'OOK_PWM', 'MANCH', 'FSK2', 'BPSK', 'QPSK'];
      const mv = out.mod_vote !== undefined ? (modNames[out.mod_vote] || `m${out.mod_vote}`) : '';
      return `1.8V Out: mod=${mv} · b1=${out.bit_b1 || 0} b0=${out.bit_b0 || 0} · ood=${out.ood_vote || 0}`;
    }
    if (dieId === 'ir_pulse_ai_core') {
      const pNames = ['NONE', 'NEC', 'SAM32', 'SIRC12', 'RC5', 'RAW'];
      const pv = pNames[out.proto_vote || 0] || `p${out.proto_vote}`;
      return `1.8V Out: proto=${pv} · bit=${out.bit_vote || 0} · ldr=${out.is_leader_vote || 0}`;
    }
    if (dieId === 'tt_um_silicon_ai') {
      const uo = out.uo_out || 0;
      const pktValid = (uo >> 7) & 1;
      const crcOk = (uo >> 6) & 1;
      return `TT uo_out=0x${uo.toString(16).padStart(2, '0').toUpperCase()} (valid=${pktValid} crc_ok=${crcOk})`;
    }
    return `Active transitions: ${waveState.togglingCellCount} gates`;
  }

  function drawWafer3D(canvas, opts) {
    if (!canvas || typeof canvas.getContext !== 'function') return null;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    const dpr = Math.min((rootGlobal && rootGlobal.devicePixelRatio) || 1, 2.5);
    const rect = typeof canvas.getBoundingClientRect === 'function'
      ? canvas.getBoundingClientRect()
      : { width: canvas.width, height: canvas.height };
    const w = Math.max(1, Math.floor(rect.width || canvas.width || 840));
    const h = Math.max(1, Math.floor(rect.height || canvas.height || 480));
    const pw = Math.round(w * dpr);
    const ph = Math.round(h * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Warm archival drafting background & subtle 44px engineering grid
    ctx.fillStyle = '#FDFCF9';
    ctx.fillRect(0, 0, w, h);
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

    const cellBoxes = [];
    const tPs = Number.isFinite(opts.tPs) ? Number(opts.tPs) : 2070.4;
    const explode = Number.isFinite(opts.explode) ? Number(opts.explode) : 2.4;
    const sealOutputs = Boolean(opts.sealOutputs);

    if (opts.raceMode && opts.leftDie && opts.rightDie) {
      const halfW = Math.floor(w * 0.5);
      const leftWave = opts.leftWave || computeWavefrontState(
        opts.leftDie.gate_dag, opts.prevStim, opts.currStim, null, tPs
      );
      const rightWave = opts.rightWave || computeWavefrontState(
        opts.rightDie.gate_dag, opts.prevStim, opts.currStim, null, tPs
      );

      if (opts.phone) {
        // Landscape has room for columns. Reserve the actual HTML control area.
        const columns = opts.raceLabelHeight > 0;
        const tileW = columns ? w / 2 : w - Math.min(w / 2, opts.raceLabelWidth || 112);
        const tileH = columns ? h - opts.raceLabelHeight : h / 2;
        for (const [i, chip, wave] of [[0, opts.leftDie, leftWave], [1, opts.rightDie, rightWave]]) {
          const row = { x: columns ? i * tileW : 0, y: columns ? 0 : i * tileH, w: tileW, h: tileH };
          ctx.save();
          ctx.beginPath();
          ctx.rect(row.x, row.y, row.w, row.h);
          ctx.clip();
          drawWaferViewport(ctx, row, chip, wave, { ...opts, isSplit: true, explode }, cellBoxes);
          ctx.restore();
        }
        ctx.fillStyle = '#DDD6C7';
        if (columns) ctx.fillRect(Math.floor(tileW), 0, 1, tileH);
        else ctx.fillRect(0, Math.floor(tileH), tileW, 1);
        return { screenCellBoxes: cellBoxes, leftWave, rightWave };
      }

      // Left Viewport: K=6 LUT-LogicNet (1,448 FETs, 2,070.4 ps)
      ctx.save();
      if (typeof ctx.clip === 'function') {
        ctx.beginPath();
        ctx.rect(0, 0, halfW - 1, h);
        ctx.clip();
      }
      drawWaferViewport(
        ctx,
        { x: 0, y: 24, w: halfW - 1, h: h - 52 },
        opts.leftDie,
        leftWave,
        { ...opts, isSplit: true, showSplitStrata: w >= 720, explode },
        cellBoxes
      );
      ctx.restore();

      // Right Viewport: 12-Tree Oblivious GBDT (14,740 FETs, 10,731.9 ps)
      ctx.save();
      if (typeof ctx.clip === 'function') {
        ctx.beginPath();
        ctx.rect(halfW + 1, 0, w - halfW - 1, h);
        ctx.clip();
      }
      drawWaferViewport(
        ctx,
        { x: halfW + 1, y: 24, w: w - halfW - 1, h: h - 52 },
        opts.rightDie,
        rightWave,
        { ...opts, isSplit: true, showSplitStrata: false, explode },
        cellBoxes
      );
      ctx.restore();

      // Center Race Split Divider
      ctx.strokeStyle = '#C8BFA8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(halfW + 0.5, 0);
      ctx.lineTo(halfW + 0.5, h);
      ctx.stroke();

      // Non-overlapping Race Header & Finish-Line Status Badges
      const lnCrit = leftWave.maxCritPs;
      const gbCrit = rightWave.maxCritPs;
      const lnDone = tPs >= lnCrit;
      const gbDone = tPs >= gbCrit;
      const delayRatio = (gbCrit / Math.max(1, lnCrit)).toFixed(2);
      const gbPct = gbDone ? 100 : Math.min(99, Math.round((tPs / Math.max(1, gbCrit)) * 100));

      const compact = w < 640;
      const ultraNarrow = halfW < 210;
      const paneChipCap = Math.max(64, halfW - 14);
      drawChip(
        ctx,
        8,
        8,
        ultraNarrow
          ? 'LogicNet · 1,448 FETs'
          : (compact ? 'LUT-LogicNet · 1,448 FETs' : 'LUT-LogicNet · 1,448 FETs · 16 gate levels'),
        '#15803D',
        '#ECFDF3',
        '#86EFAC',
        compact ? 9.5 : 10.5,
        paneChipCap
      );
      drawChip(
        ctx,
        halfW + 8,
        8,
        ultraNarrow
          ? 'GBDT · 14,740 FETs'
          : (compact ? 'Oblivious GBDT · 14,740 FETs' : 'Oblivious GBDT · 14,740 FETs · 41 gate levels'),
        '#C2410C',
        '#FFF3ED',
        '#FDBA74',
        compact ? 9.5 : 10.5,
        paneChipCap
      );

      // Progress bars above bottom badges
      const barW = Math.max(60, halfW - 16);
      const drawRaceBar = (bx, by, pct, col) => {
        ctx.fillStyle = '#EAE3D2';
        ctx.fillRect(bx, by, barW, 5);
        ctx.fillStyle = col;
        ctx.fillRect(bx, by, Math.round((barW * Math.max(0, Math.min(100, pct))) / 100), 5);
      };
      drawRaceBar(8, h - 56, Math.min(100, (tPs / Math.max(1, lnCrit)) * 100), '#15803D');
      drawRaceBar(halfW + 8, h - 56, gbPct, gbDone ? '#15803D' : '#D97706');

      const lnStatus = lnDone
        ? (ultraNarrow ? `✓ DONE @ ${lnCrit.toFixed(0)}ps` : `✓ SETTLED @ ${lnCrit.toFixed(1)} ps`)
        : (ultraNarrow ? `⚡ ${tPs.toFixed(0)}/${lnCrit.toFixed(0)}ps` : `⚡ Wave @ ${tPs.toFixed(0)} / ${lnCrit.toFixed(1)} ps`);
      const gbStatus = gbDone
        ? (ultraNarrow ? `✓ ${gbCrit.toFixed(0)}ps (${delayRatio}×)` : `✓ SETTLED @ ${gbCrit.toFixed(1)} ps · ${delayRatio}× delay`)
        : (ultraNarrow
          ? `Carry ${gbPct}% · ${delayRatio}× delay`
          : (compact
            ? `Carry @ ${tPs.toFixed(0)}/${gbCrit.toFixed(0)}ps · ${delayRatio}× delay`
            : `Carry Wave @ ${tPs.toFixed(0)} / ${gbCrit.toFixed(1)} ps (${gbPct}%) · ${delayRatio}× delay`));

      drawChip(
        ctx,
        8,
        h - 47,
        lnStatus,
        lnDone ? '#15803D' : '#B45309',
        lnDone ? '#ECFDF3' : '#FEF7EC',
        lnDone ? '#86EFAC' : '#F59E0B',
        compact ? 9.0 : 10.0,
        paneChipCap
      );
      drawChip(
        ctx,
        halfW + 8,
        h - 47,
        gbStatus,
        gbDone ? '#15803D' : '#C2410C',
        gbDone ? '#ECFDF3' : '#FFF3ED',
        gbDone ? '#86EFAC' : '#FDBA74',
        compact ? 9.0 : 10.0,
        paneChipCap
      );

      const leftOutTxt = ultraNarrow && sealOutputs
        ? 'SEALED (Sec 02)'
        : formatDieLiveOutputBadge('logicnet_core', leftWave, sealOutputs);
      const rightOutTxt = ultraNarrow && sealOutputs
        ? 'SEALED (Sec 02)'
        : formatDieLiveOutputBadge('gbdt_core', rightWave, sealOutputs);
      drawChip(ctx, 8, h - 24, leftOutTxt, sealOutputs ? '#B45309' : '#1A1917', 'rgba(253,252,249,0.95)', '#D5CCB8', 9.3, paneChipCap);
      drawChip(
        ctx,
        halfW + 8,
        h - 24,
        rightOutTxt,
        sealOutputs ? '#B45309' : '#1A1917',
        'rgba(253,252,249,0.95)',
        '#D5CCB8',
        9.3,
        paneChipCap
      );

      return { screenCellBoxes: cellBoxes, leftWave, rightWave };
    }

    // Single-Die Full Volumetric Theatre Mode
    const die = opts.die;
    if (!die) return { screenCellBoxes: [] };
    const waveState = opts.waveState || (die.gate_dag
      ? computeWavefrontState(die.gate_dag, opts.prevStim, opts.currStim, opts.prevDffQ || null, tPs)
      : null);

    drawWaferViewport(
      ctx,
      opts.phone ? { x: 0, y: 0, w, h } : { x: 0, y: 28, w, h: h - 56 },
      die,
      waveState,
      { ...opts, isSplit: false, explode },
      cellBoxes
    );

    // Compact layouts put the labels in selectable HTML outside the drawing.
    if (opts.phone) return { screenCellBoxes: cellBoxes, waveState };

    const dwUm = (die.die_width_nm / 1000).toFixed(1);
    const dhUm = (die.die_height_nm / 1000).toFixed(1);
    const maxPs = waveState ? waveState.maxCritPs : ((die.stats && die.stats.critical_path_ps) || 0);
    const narrowWafer = w < 440;
    const maxWaferChipW = Math.max(80, w - 20);
    const statusTxt = waveState && waveState.latched
      ? (narrowWafer ? `t=${tPs.toFixed(0)}ps ✓` : `t=${tPs.toFixed(1)} ps (✓ Settled @ ${maxPs.toFixed(1)} ps)`)
      : (narrowWafer
        ? `t=${tPs.toFixed(0)}/${maxPs.toFixed(0)}ps (${waveState ? waveState.wavefrontCellCount : 0} active)`
        : `t=${tPs.toFixed(1)} / ${maxPs.toFixed(1)} ps (${waveState ? waveState.wavefrontCellCount : 0} gates in wavefront)`);

    drawChip(
      ctx,
      10,
      8,
      narrowWafer
        ? `${dwUm}×${dhUm}µm · ${explode.toFixed(1)}× · ${statusTxt}`
        : `${dwUm}×${dhUm} µm · Explode ${explode.toFixed(1)}× · ${statusTxt}`,
      '#1A1917',
      undefined,
      undefined,
      narrowWafer ? 9.4 : 10.5,
      maxWaferChipW
    );
    drawChip(
      ctx,
      10,
      h - 27,
      formatDieLiveOutputBadge(die.die_id, waveState, sealOutputs),
      sealOutputs && (die.die_id === 'logicnet_core' || die.die_id === 'gbdt_core') ? '#B45309' : '#15803D',
      undefined,
      undefined,
      narrowWafer ? 9.4 : 10.5,
      maxWaferChipW
    );

    return { screenCellBoxes: cellBoxes, waveState };
  }

  /* ==========================================================================
   * CANVAS C · `#cvMosfet3D` — Interactive 3D 130 nm MOSFET Cutaway Microscope
   * ========================================================================== */
  function drawMosfetMicroscope3D(canvas, opts) {
    if (!canvas || typeof canvas.getContext !== 'function') return null;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    const dpr = Math.min((rootGlobal && rootGlobal.devicePixelRatio) || 1, 2.5);
    const rect = typeof canvas.getBoundingClientRect === 'function'
      ? canvas.getBoundingClientRect()
      : { width: canvas.width, height: canvas.height };
    const w = Math.max(1, Math.floor(rect.width || canvas.width || 540));
    const h = Math.max(1, Math.floor(rect.height || canvas.height || 320));
    const pw = Math.round(w * dpr);
    const ph = Math.round(h * dpr);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = '#FDFCF9';
    ctx.fillRect(0, 0, w, h);

    // Subtle microscope graticule cross-ticks
    ctx.strokeStyle = '#EFE9DA';
    ctx.lineWidth = 1;
    for (let gx = 20; gx < w; gx += 36) {
      ctx.beginPath();
      ctx.moveTo(gx + 0.5, 0);
      ctx.lineTo(gx + 0.5, h);
      ctx.stroke();
    }
    for (let gy = 20; gy < h; gy += 36) {
      ctx.beginPath();
      ctx.moveTo(0, gy + 0.5);
      ctx.lineTo(w, gy + 0.5);
      ctx.stroke();
    }

    const cellState = opts && opts.cellState;
    if (!cellState) return null;

    const cam = (opts && opts.cam) || {};
    const yaw = Number.isFinite(cam.yaw) ? cam.yaw : -0.48;
    const pitch = Number.isFinite(cam.pitch) ? cam.pitch : 0.62;
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);

    const fingers = cellState.fingers || [];
    const nF = Math.max(1, fingers.length);
    const halfX = Math.max(1.25, 0.52 * nF + 0.42);
    const halfY = 1.12;

    const narrow = w < 480;
    const projectedWidth = 2 * (halfX * Math.abs(cosY) + halfY * Math.abs(sinY));
    const projectedHeight = 2 * (halfX * Math.abs(sinY) + halfY * Math.abs(cosY)) * cosP + 1.52 * sinP;
    const scale = Math.min(Math.max(1, w - 24) / projectedWidth, Math.max(1, h - 68) / projectedHeight);
    const ox = w * 0.5;
    const oy = h * 0.5;

    // Right-handed 3D semiconductor cutaway coords:
    // x in [-halfX..+halfX] (source->drain), y in [-halfY..+halfY] (-y front NMOS, +y back PMOS N-Well), z vertical stack
    const proj = (x, y, z) => {
      const rx = x * cosY - y * sinY;
      const ry = x * sinY + y * cosY;
      const sy = -ry * cosP - z * sinP;
      return [ox + rx * scale, oy + sy * scale];
    };

    const xFrontIsMax = sinY <= 0;
    const yFrontIsMin = cosY >= 0;

    const drawBox = (x0, x1, y0, y1, z0, z1, topC, sideXC, sideYC, strokeC, lw) => {
      const xf = xFrontIsMax ? x1 : x0;
      const yf = yFrontIsMin ? y0 : y1;

      fillStrokePoly(
        ctx,
        [proj(xf, y0, z0), proj(xf, y1, z0), proj(xf, y1, z1), proj(xf, y0, z1)],
        sideXC || topC,
        strokeC || null,
        (lw || 0.7) * 0.75
      );
      fillStrokePoly(
        ctx,
        [proj(x0, yf, z0), proj(x1, yf, z0), proj(x1, yf, z1), proj(x0, yf, z1)],
        sideYC || sideXC || topC,
        strokeC || null,
        (lw || 0.7) * 0.75
      );
      fillStrokePoly(
        ctx,
        [proj(x0, y0, z1), proj(x1, y0, z1), proj(x1, y1, z1), proj(x0, y1, z1)],
        topC,
        strokeC || null,
        lw || 0.8
      );
    };

    // 1. P-Type Silicon Substrate Base Block (z in [-0.72, 0.0])
    drawBox(-halfX, halfX, -halfY, halfY, -0.72, 0.0, '#EFE9DA', '#DDD4C0', '#CFC3AA', '#9E927B', 1.1);

    // 2. Recessed Emerald N-Well Tub under PMOS back half (y in [0.04, halfY - 0.05], z in [-0.40, 0.02])
    drawBox(
      -halfX + 0.06, halfX - 0.06,
      0.04, halfY - 0.05,
      -0.40, 0.02,
      'rgba(21, 128, 61, 0.22)',
      'rgba(21, 128, 61, 0.34)',
      'rgba(21, 128, 61, 0.28)',
      '#15803D',
      0.9
    );

    if (fingers.length > 0) {
      const xSpan = (halfX - 0.30) * 2;
      const pitchX = xSpan / nF;
      const gateHalfW = Math.min(0.13, pitchX * 0.20);

      // Compute finger X centers and S/D diffusion region intervals
      const fCenters = [];
      for (let i = 0; i < nF; i++) {
        fCenters.push(-halfX + 0.30 + pitchX * (i + 0.5));
      }

      const sdIntervals = [];
      sdIntervals.push([-halfX + 0.14, fCenters[0] - gateHalfW]);
      for (let i = 0; i < nF - 1; i++) {
        sdIntervals.push([fCenters[i] + gateHalfW, fCenters[i + 1] - gateHalfW]);
      }
      sdIntervals.push([fCenters[nF - 1] + gateHalfW, halfX - 0.14]);

      // 3. Extruded P+ (PMOS top/back) & N+ (NMOS bottom/front) Source/Drain Diffusion Islands
      for (let s = 0; s < sdIntervals.length; s++) {
        const sx0 = sdIntervals[s][0];
        const sx1 = sdIntervals[s][1];
        if (sx1 - sx0 <= 0.02) continue;
        // NMOS N+ S/D island (front half y in [-0.76, -0.18])
        drawBox(sx0, sx1, -0.76, -0.18, -0.14, 0.12, '#38BDF8', '#0284C7', '#0369A1', '#075985', 0.8);
        // PMOS P+ S/D island (back N-Well half y in [0.18, 0.76])
        drawBox(sx0, sx1, 0.18, 0.76, -0.14, 0.12, '#F59E0B', '#D97706', '#B45309', '#92400E', 0.8);
      }

      // 4. Live Glowing Hole (PMOS) & Electron (NMOS) Inversion Channels + SiO2 Oxide + 130 nm Poly Gate Bridges
      for (let i = 0; i < nF; i++) {
        const fx = fCenters[i];
        const fg = fingers[i];
        const gx0 = fx - gateHalfW;
        const gx1 = fx + gateHalfW;

        // NMOS Electron Inversion Channel (conducts when gateV == 1 / 1.8V)
        if (fg.nmosOn) {
          drawBox(
            gx0 - 0.085, gx1 + 0.085, -0.74, -0.20, -0.02, 0.145,
            '#34D399', '#10B981', '#059669', '#064E3B', 1.25
          );
        } else {
          drawBox(
            gx0, gx1, -0.68, -0.26, -0.04, 0.05,
            'rgba(100, 116, 139, 0.25)', null, null, null, 0.5
          );
        }

        // PMOS Hole Inversion Channel (conducts when gateV == 0 / 0.0V)
        if (fg.pmosOn) {
          drawBox(
            gx0 - 0.085, gx1 + 0.085, 0.20, 0.74, -0.02, 0.145,
            '#FDE047', '#FACC15', '#EAB308', '#854D0E', 1.25
          );
        } else {
          drawBox(
            gx0, gx1, 0.26, 0.68, -0.04, 0.05,
            'rgba(120, 113, 108, 0.25)', null, null, null, 0.5
          );
        }

        // Translucent SiO2 Gate Oxide Dielectric Slab (z in [0.13, 0.21])
        drawBox(
          gx0 - 0.01, gx1 + 0.01, -0.79, 0.79, 0.13, 0.21,
          'rgba(224, 242, 254, 0.85)', 'rgba(186, 230, 253, 0.8)', 'rgba(125, 211, 252, 0.75)', '#7DD3FC', 0.65
        );

        // Extruded 3D Crimson 130 nm Polysilicon Gate Bridge (z in [0.21, 0.48])
        const polyHi = fg.gateV === 1;
        drawBox(
          gx0, gx1, -0.84, 0.84, 0.21, 0.48,
          polyHi ? '#EF4444' : '#991B1B',
          polyHi ? '#DC2626' : '#7F1D1D',
          polyHi ? '#B91C1C' : '#651717',
          '#450A0A',
          0.95
        );

        // Pin Voltage Callout Tag floating above each 130 nm Polysilicon Gate Bridge
        const pTop = proj(fx, 0, 0.60);
        const vTag = narrow ? `${fg.label}=${fg.gateV}` : `${fg.label}=${fg.gateV} (${fg.gateV ? '1.8V' : '0V'})`;
        drawChip(
          ctx,
          Math.round(pTop[0] - (vTag.length * 3.1 + 6)),
          Math.round(pTop[1] - 18),
          vTag,
          polyHi ? '#B91C1C' : '#334155',
          polyHi ? '#FEF2F2' : '#F8FAFC',
          polyHi ? '#FCA5A5' : '#CBD5E1',
          9.5
        );
      }

      // 5. Tungsten Supply Contacts + Extruded MET1 VDD (1.8V) & VSS (0.0V) Power Rails + Output Strap Y
      const leftSrcX = (sdIntervals[0][0] + sdIntervals[0][1]) * 0.5;
      const rightDrnX = (sdIntervals[sdIntervals.length - 1][0] + sdIntervals[sdIntervals.length - 1][1]) * 0.5;

      // Tungsten LICON vertical pillars + MET1 supply straps connecting left source to VDD/VSS rails
      drawBox(leftSrcX - 0.06, leftSrcX + 0.06, 0.42, 0.54, 0.12, 0.62, '#94A3B8', '#64748B', '#475569', '#334155', 0.6);
      drawBox(leftSrcX - 0.07, leftSrcX + 0.07, 0.40, 0.86, 0.58, 0.73, 'rgba(37, 99, 235, 0.74)', '#1D4ED8', '#1E40AF', '#1E3A8A', 0.75);
      drawBox(leftSrcX - 0.06, leftSrcX + 0.06, -0.54, -0.42, 0.12, 0.62, '#94A3B8', '#64748B', '#475569', '#334155', 0.6);
      drawBox(leftSrcX - 0.07, leftSrcX + 0.07, -0.86, -0.40, 0.58, 0.73, 'rgba(100, 116, 139, 0.70)', '#475569', '#334155', '#1E293B', 0.75);

      // MET1 VDD = 1.8V Back Rail & MET1 VSS = 0.0V Front Rail
      drawBox(-halfX, halfX, 0.84, 1.04, 0.58, 0.76, 'rgba(37, 99, 235, 0.72)', '#1D4ED8', '#1E40AF', '#1E3A8A', 0.85);
      drawBox(-halfX, halfX, -1.04, -0.84, 0.58, 0.76, 'rgba(100, 116, 139, 0.68)', '#475569', '#334155', '#1E293B', 0.85);

      if (!narrow) {
        // Crisp opaque rail badges with >7:1 contrast and zero bar overlap
        const pVdd = proj(halfX * 0.48, 1.04, 0.84);
        const pVss = proj(halfX * 0.18, -1.04, 0.25);
        drawChip(
          ctx,
          Math.min(w - 118, Math.max(8, Math.round(pVdd[0] - 20))),
          Math.max(8, Math.round(pVdd[1] - 18)),
          'MET1 VDD (1.8V)',
          '#1D4ED8',
          'rgba(239, 244, 255, 0.94)',
          '#93C5FD',
          8.8
        );
        drawChip(
          ctx,
          Math.min(w - 118, Math.max(8, Math.round(pVss[0] - 10))),
          Math.min(h - 26, Math.round(pVss[1] + 6)),
          'MET1 VSS (0.0V)',
          '#334155',
          'rgba(248, 250, 252, 0.94)',
          '#CBD5E1',
          8.8
        );
      }

      // MET1 Output Drain Strap (Y / Q) bridging PMOS drain & NMOS drain on right side
      if (cellState.outputPin) {
        const outHi = cellState.outputPin.voltage === 1;
        drawBox(rightDrnX - 0.06, rightDrnX + 0.06, 0.40, 0.52, 0.12, 0.60, '#94A3B8', '#64748B', '#475569', '#334155', 0.6);
        drawBox(rightDrnX - 0.06, rightDrnX + 0.06, -0.52, -0.40, 0.12, 0.60, '#94A3B8', '#64748B', '#475569', '#334155', 0.6);
        drawBox(
          rightDrnX - 0.09, rightDrnX + 0.12, -0.56, 0.56, 0.58, 0.74,
          outHi ? '#16A34A' : '#64748B',
          outHi ? '#15803D' : '#475569',
          outHi ? '#166534' : '#334155',
          '#1A1917',
          0.95
        );
      }
    }

    // Microscope HUD Chips
    const maxMosfetChipW = Math.max(80, w - 16);
    drawChip(
      ctx,
      8,
      8,
      `Cell #${cellState.id} · ${cellState.cellType} (${cellState.mosfetCount} FETs · 130 nm)`,
      '#1A1917',
      undefined,
      undefined,
      narrow ? 11 : 10.5,
      maxMosfetChipW
    );

    if (!narrow) {
      const pSubPt = proj(-halfX + 0.08, -halfY - 0.12, -0.58);
      ctx.fillStyle = '#57534E';
      ctx.font = '600 9.0px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillText('P-SUB (0.0V)', Math.max(6, Math.min(w - 92, pSubPt[0] - 18)), Math.min(h - 34, pSubPt[1] + 6));
    }

    if (cellState.outputPin) {
      const outP = cellState.outputPin;
      const vStr = outP.voltage === 1 ? '1 (1.8V VDD)' : '0 (0.0V VSS)';
      const modeTag = cellState.hasOverride ? (w < 400 ? ' [MANUAL]' : ' [MANUAL PIN OVERRIDE]') : '';
      drawChip(
        ctx,
        8,
        h - 26,
        `${outP.name} = ${cellState.expr} → ${vStr}${modeTag}`,
        outP.voltage === 1 ? '#15803D' : '#1D4ED8',
        outP.voltage === 1 ? '#ECFDF3' : '#EFF4FF',
        outP.voltage === 1 ? '#86EFAC' : '#93C5FD',
        narrow ? 11 : 9.8,
        maxMosfetChipW
      );
    } else {
      drawChip(ctx, 8, h - 26, cellState.expr, '#57534E', undefined, undefined, narrow ? 11 : 9.8, maxMosfetChipW);
    }

    return cellState;
  }

  const Silicon3DEngine = {
    OP_NAMES,
    CELL_PIN_SPECS,
    evaluateGateDag,
    getMaxCritPs,
    computeWavefrontState,
    crc8_0x07,
    buildTinyTapeoutLiveState,
    pickDefaultMosfetCellId,
    extractCellPinState,
    drawHelix3D,
    formatDieLiveOutputBadge,
    drawWafer3D,
    drawMosfetMicroscope3D,
  };

  if (rootGlobal) {
    rootGlobal.Silicon3DEngine = Silicon3DEngine;
  }
  if (typeof window !== 'undefined') {
    window.Silicon3DEngine = Silicon3DEngine;
  }
  if (typeof globalThis !== 'undefined') {
    globalThis.Silicon3DEngine = Silicon3DEngine;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = Silicon3DEngine;
  }
})(typeof globalThis !== 'undefined' ? globalThis : (typeof window !== 'undefined' ? window : this));
