// Tabs "GPU kernels", "Memory & bus" and "Math" for demo/dashboard.html (loaded after its main script, whose
// helpers el, sv, fmt, pct, mean, clock, P, Q, num, srcs, hasRelated, EVAL, R and render it uses).
//
// Measured and simulated numbers come from the generated macros (P: this repo's paper; Q: the related bus study)
// or the run. Everything marked "toy" is a small model computed in the browser to show a mechanism; it is not
// the measurement or the study's simulator, and its numbers are not results.

// ---------- small UI helpers ----------
function slider(label, min, max, step, value, onInput, fmtv = v => v) {
  const out = el("b", {}, fmtv(value));
  const inp = el("input", { type: "range", min, max, step, value, style: "width:100%" });
  inp.addEventListener("input", () => { out.textContent = fmtv(+inp.value); onInput(+inp.value); });
  return el("label", { class: "ctl" }, el("span", {}, label, " ", out), inp);
}
function select(label, options, value, onChange) {
  const s = el("select", {}, options.map(([v, t]) => el("option", { value: v, ...(v === value ? { selected: "" } : {}) }, t)));
  s.addEventListener("change", () => onChange(s.value));
  return el("label", { class: "ctl" }, el("span", {}, label), s);
}
function button(text, onClick) { return el("button", { class: "btn", onclick: onClick }, text); }
const toy = text => el("p", { class: "toy" }, el("b", {}, "Toy model, computed in your browser. "), text);
const measured = text => el("p", { class: "note" }, text);
const ctlRow = (...kids) => el("div", { class: "ctls" }, kids);
const fmtUs = ns => ns >= 1e6 ? `${fmt(ns / 1e6, 2)} ms` : `${fmt(ns / 1e3, 2)} µs`;
const lg = Math.log10;

// a log or linear axis mapping
function axis(lo, hi, a, b, log = false) {
  return log ? v => a + (lg(v) - lg(lo)) / (lg(hi) - lg(lo)) * (b - a) : v => a + (v - lo) / (hi - lo) * (b - a);
}
function ticks(lo, hi, log) {
  if (log) { const t = []; for (let e = Math.floor(lg(lo)); e <= Math.ceil(lg(hi)); e++) [1, 2, 5].forEach(m => { const v = m * 10 ** e; if (v >= lo && v <= hi) t.push(v); }); return t; }
  const step = 10 ** Math.floor(lg((hi - lo) / 4)); const t = []; for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) t.push(+v.toFixed(10)); return t.length > 8 ? t.filter((_, i) => i % 2 === 0) : t;
}
const short = v => v >= 1000 ? (v / 1000) + "k" : String(+v.toPrecision(3));
function frame(W, H, m, xs, ys, xlab, ylab, xlog, ylog) {
  const g = [];
  ticks(...xs, xlog).forEach(v => { const x = axis(...xs, m.l, W - m.r, xlog)(v); g.push(sv("line", { x1: x, x2: x, y1: m.t, y2: H - m.b, stroke: "#eee" }), sv("text", { x: x - 8, y: H - m.b + 14 }, short(v))); });
  ticks(...ys, ylog).forEach(v => { const y = axis(...ys, H - m.b, m.t, ylog)(v); g.push(sv("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, stroke: "#eee" }), sv("text", { x: 4, y: y + 4 }, short(v))); });
  g.push(sv("text", { x: (W + m.l) / 2 - 60, y: H - 4 }, xlab), sv("text", { x: m.l, y: m.t - 6 }, ylab));
  return g;
}

// ============================================================================================================
// GPU kernels
// ============================================================================================================
function viewKernels() {
  return [
    el("section", {}, el("h2", {}, "The kernel ladder: what each version costs"), kernelLadder()),
    el("section", {}, el("h2", {}, "Roofline: is attention limited by memory or by arithmetic?"), roofline()),
    el("div", { class: "grid2" },
      el("section", {}, el("h2", {}, "Tiling: reusing data from fast memory"), tilingSim()),
      el("section", {}, el("h2", {}, "Online softmax, one score at a time"), onlineSoftmax())),
    el("div", { class: "grid2" },
      el("section", {}, el("h2", {}, "Occupancy: how many warps fit on an SM"), occupancy()),
      el("section", {}, el("h2", {}, "Amdahl's law on a caption"), amdahl())),
    el("section", {}, el("h2", {}, "Same code, different clock"), clockChart())];
}

function kernelLadder() {
  const rows = [["V1 naive", "Vone"], ["V2 tiled", "Vtwo"], ["V3 fused", "Vthree"], ["PyTorch FP32 math", "Bmath"], ["PyTorch FP32 mem-efficient", "Beff"]]
    .map(([name, k]) => ({ name, ms: num(P(`Pin${k}Ms`)), lo: num(P(`Pin${k}PredLo`)), hi: num(P(`Pin${k}PredHi`)) }));
  const W = 820, H = 40 + rows.length * 38, m = { l: 190, r: 20, t: 24, b: 30 }, x = axis(0.5, 40, m.l, W - m.r, true);
  const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" }, frame(W, H, m, [0.5, 40], [0, 1], "milliseconds per call (log scale)", "", true, false).filter(e => e.tagName !== "text" || +e.getAttribute("y") > H - 40),
    rows.map((r, i) => { const y = m.t + 10 + i * 38; return sv("g", {},
      sv("text", { x: 4, y: y + 13, style: "fill:#1d1d1f;font-size:12px" }, r.name),
      sv("rect", { x: x(r.lo), y: y + 2, width: Math.max(2, x(r.hi) - x(r.lo)), height: 18, fill: "#e4ecfb", rx: 3 }, sv("title", {}, `predicted ${r.lo}–${r.hi} ms (rescaled to the pinned clock)`)),
      sv("line", { x1: m.l, x2: x(r.ms), y1: y + 11, y2: y + 11, stroke: "#2f5bd3", "stroke-width": 6, "stroke-linecap": "round" }),
      sv("circle", { cx: x(r.ms), cy: y + 11, r: 6, fill: "#2f5bd3" }, sv("title", {}, `${r.ms} ms measured`)),
      sv("text", { x: x(r.ms) + 10, y: y + 15, style: "fill:#1d1d1f" }, `${r.ms} ms`)); }));
  return [svg, el("div", { class: "legend" }, el("span", {}, el("span", { class: "sw", style: "background:#2f5bd3" }), "measured at a pinned " + P("PinMhz") + " MHz"), el("span", {}, el("span", { class: "sw", style: "background:#e4ecfb" }), "range predicted before the kernels existed, rescaled to that clock")),
    measured(`12 heads, N = 1024, d = 64, FP32. Tiling (V1 → V2) is the big step; fusing (V2 → V3) saves only ${P("PinSavingMs")} ms. For scale, the deployed bfloat16 flash-attention kernel takes ${P("BfFlashMs")} ms. ${srcs("paper", ["PinVoneMs", "BfFlashMs"])}`)];
}

function roofline() {
  const peak = num(P("PeakTflops")) * 1000, bw = num(P("DramGBs")), ghz = num(P("PeakGhz")), pin = num(P("PinMhz")) / 1000;
  const peakPin = peak * pin / ghz, H_ = 12, d = 64;
  const W = 820, H = 360, m = { l: 60, r: 20, t: 24, b: 40 }, xs = [1, 4000], ys = [20, 20000];
  const x = axis(...xs, m.l, W - m.r, true), y = axis(...ys, H - m.b, m.t, true);
  const box = el("div"), info = el("div", { class: "note" });
  const draw = N => {
    const flops = 4 * H_ * N * N * d, qkvo = 16 * H_ * N * d, nxn = 16 * H_ * N * N;
    const iU = flops / (qkvo + nxn), iF = flops / qkvo;
    const roof = (pk, dash) => { const ridge = pk / bw; return sv("polyline", { points: `${x(xs[0])},${y(bw * xs[0])} ${x(ridge)},${y(pk)} ${x(xs[1])},${y(pk)}`, fill: "none", stroke: "#1d1d1f", "stroke-width": 2, ...(dash ? { "stroke-dasharray": "5 4", opacity: .5 } : {}) }); };
    const pts = [];
    if (N === 1024) [["V1", num(P("PinVoneMs")), iU], ["V2", num(P("PinVtwoMs")), iU], ["V3", num(P("PinVthreeMs")), iF]].forEach(([n, ms, ai]) => {
      const gf = flops / (ms * 1e-3) / 1e9;
      pts.push(sv("circle", { cx: x(ai), cy: y(gf), r: 6, fill: "#c0362c" }, sv("title", {}, `${n}: ${fmt(gf, 0)} GFLOP/s at ~${fmt(ai, 0)} FLOP/B (measured time, pinned clock)`)), sv("text", { x: x(ai) + 9, y: y(gf) + 4, style: "fill:#c0362c" }, n));
    });
    box.replaceChildren(sv("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" }, frame(W, H, m, xs, ys, "arithmetic intensity (FLOP per DRAM byte)", "GFLOP/s", true, true),
      roof(peak, true), roof(peakPin, false),
      sv("text", { x: x(2000) - 70, y: y(peak) - 6 }, `${P("PeakGhz")} GHz peak`), sv("text", { x: x(2000) - 70, y: y(peakPin) + 14 }, `at ${P("PinMhz")} MHz`),
      [[iU, "#d9a441", "unfused (N×N in DRAM)"], [iF, "#2e7d4f", "fused (Q, K, V, O only)"]].map(([ai, c, t]) => [sv("line", { x1: x(ai), x2: x(ai), y1: m.t, y2: H - m.b, stroke: c, "stroke-width": 2, "stroke-dasharray": "4 3" }), sv("text", { x: x(ai) + 4, y: m.t + 12, style: `fill:${c}` }, t)]),
      pts));
    const gb = 4 * N * N / 2 ** 30, size = gb >= 1 ? `${fmt(gb, 2)} GiB` : `${fmt(gb * 1024, gb * 1024 < 10 ? 1 : 0)} MiB`;
    info.replaceChildren(`N = ${N}: ${fmt(flops / 1e9, 2)} GFLOP. Unfused intensity N·d ÷ (4d + 4N) = ${fmt(iU, 1)} FLOP/B; fused N ÷ 4 = ${fmt(iF, 0)} FLOP/B; ridge ${fmt(peakPin / bw, 0)} FLOP/B at the pinned clock. One head's N×N matrix needs ${size}`, gb > 4 ? el("b", { class: "err" }, " (more than the 4 GB card: V1 and V2 cannot run)") : "", ".");
  };
  draw(1024);
  return [ctlRow(slider("sequence length N", 7, 15, 1, 10, v => draw(2 ** v), v => 2 ** v)), box, info,
    measured(`Red dots: the measured kernels at N = 1024 (FLOPs ÷ measured time). Lines: the roof min(peak, bandwidth × intensity) from the measured peaks, ${P("PeakTflops")} TFLOPS and ${P("DramGBs")} GB/s. Intensities are derived from the shape. ${srcs("paper", ["PeakTflops", "PinVoneMs"])}`)];
}

function tilingSim() {
  const n = 16, c = 14, box = el("div"), info = el("div", { class: "note" });
  let T = 4, step = 0;
  const draw = () => {
    const tiles = n / T, ti = Math.floor(step / tiles) % tiles, tj = step % tiles;
    const mat = (ox, label, hl) => [sv("text", { x: ox, y: 12 }, label), ...Array.from({ length: n * n }, (_, k) => { const i = Math.floor(k / n), j = k % n; return sv("rect", { x: ox + j * c, y: 18 + i * c, width: c - 1, height: c - 1, rx: 2, fill: hl(i, j) }); })];
    const A = (i, j) => Math.floor(i / T) === ti ? "#d3e0fb" : "#f1efea", B = (i, j) => Math.floor(j / T) === tj ? "#f8e0b0" : "#f1efea";
    const C = (i, j) => Math.floor(i / T) === ti && Math.floor(j / T) === tj ? "#2f5bd3" : "#f1efea";
    box.replaceChildren(sv("svg", { viewBox: `0 0 ${3 * n * c + 60} ${n * c + 24}`, width: "100%" }, mat(0, "A (rows)", A), mat(n * c + 30, "B (columns)", B), mat(2 * n * c + 60, "C = A·B", C)));
    const naive = 2 * n * n * n, tiled = naive / T;
    info.replaceChildren(`Output tile (${ti}, ${tj}) of ${tiles}×${tiles}: its ${T}×${T} outputs need the blue rows of A and the orange columns of B. Loaded once into shared memory, each value is reused ${T} times. Global loads for a ${n}×${n}×${n} product: ${naive} without tiling, ${tiled} with ${T}×${T} tiles (2·n³ ÷ T).`);
  };
  draw();
  return [ctlRow(slider("tile size T", 0, 4, 1, 2, v => { T = 2 ** v; step = 0; draw(); }, v => 2 ** v), button("next tile", () => { step++; draw(); })), box, info,
    measured(`V2 uses ${P("VtwoTile")} tiles, each thread accumulating an ${P("VtwoThreadTile")} block, and runs ${fmt(num(P("PinVoneMs")) / num(P("PinVtwoMs")), 1)}× faster than the naive V1.`)];
}

function onlineSoftmax() {
  const xs = [2.0, 0.5, 3.1, -1.0, 4.2, 1.7, 0.3, 3.9];
  let k = 0;
  const box = el("div");
  const draw = () => {
    let m = -Infinity, l = 0;
    const rows = [];
    for (let i = 0; i < k; i++) {
      const m2 = Math.max(m, xs[i]), scale = m === -Infinity ? 0 : Math.exp(m - m2);
      const l2 = l * scale + Math.exp(xs[i] - m2);
      rows.push(el("tr", {}, el("td", {}, i + 1), el("td", {}, fmt(xs[i], 1)), el("td", {}, fmt(m2, 1)), el("td", {}, m === -Infinity ? "–" : fmt(scale, 3)), el("td", {}, fmt(l2, 4)), el("td", { class: m2 > m && i ? "note" : "" }, m2 > m && i ? "new max: old sum rescaled" : "")));
      m = m2; l = l2;
    }
    const exactM = Math.max(...xs), exactL = xs.reduce((a, v) => a + Math.exp(v - exactM), 0);
    box.replaceChildren(el("p", {}, "scores x = [", xs.map((v, i) => [i ? ", " : "", i < k ? el("b", {}, fmt(v, 1)) : fmt(v, 1)]), "]"),
      el("table", {}, el("tr", {}, ["step", "x", "running max m", "rescale e^(m−m′)", "running sum ℓ", ""].map(h => el("th", {}, h))), rows),
      k === xs.length ? el("p", {}, `Done in one pass: m = ${fmt(m, 1)}, ℓ = ${fmt(l, 4)}. Two-pass softmax gives the same: max ${fmt(exactM, 1)}, Σ e^(x−max) = ${fmt(exactL, 4)}. Each probability is e^(x−m) ÷ ℓ.`) : el("p", { class: "note" }, "Each step keeps only m and ℓ, so the kernel never stores the row."));
  };
  draw();
  return [ctlRow(button("next score", () => { if (k < xs.length) { k++; draw(); } }), button("all", () => { k = xs.length; draw(); }), button("reset", () => { k = 0; draw(); })), box,
    measured(`V3 does this per query row while walking the keys in tiles of ${P("VthreeKeys")}, so probabilities pass through shared memory and never DRAM. That removes ${P("NxNMB")} MB of traffic but saves only ${P("PinSavingMs")} ms, because V3 runs at ${P("PinVthreeOver")}× its compute floor.`)];
}

function occupancy() {
  // sm_86 limits (CUDA C++ Programming Guide, compute capability 8.6), simplified: no allocation granularity.
  const LIM = { smem: 100, threads: 1536, blocks: 16, regs: 65536, warps: 48 };
  let smem = num(P("VthreeSmemKB")) || 68.6, threads = +P("VthreeThreads") || 256, regs = 64;
  const box = el("div");
  const draw = () => {
    const lim = { "shared memory": smem > 0 ? Math.floor(LIM.smem / smem) : LIM.blocks, threads: Math.floor(LIM.threads / threads), registers: Math.floor(LIM.regs / (regs * threads)), "block slots": LIM.blocks };
    const blocks = Math.min(...Object.values(lim)), warps = blocks * threads / 32, occ = warps / LIM.warps;
    const limiter = Object.entries(lim).filter(([, v]) => v === blocks).map(([k]) => k).join(", ");
    box.replaceChildren(el("div", { class: "tiles" }, tile(blocks, "blocks per SM"), tile(warps, "active warps (of 48)"), tile(pct(occ), "occupancy"), tile(limiter || "–", "limited by")),
      el("div", { class: "meter", style: "height:14px;margin-top:10px" }, el("div", { style: `width:${occ * 100}%;background:${occ < .25 ? "var(--warn)" : "var(--accent)"}` })),
      el("table", { style: "margin-top:8px" }, Object.entries(lim).map(([k, v]) => el("tr", {}, el("td", {}, k), el("td", {}, `${v} blocks`)))));
  };
  draw();
  return [ctlRow(slider("shared memory per block (KB)", 0, 99, 0.1, smem, v => { smem = v; draw(); }),
    slider("threads per block", 32, 1024, 32, threads, v => { threads = v; draw(); }),
    slider("registers per thread", 16, 255, 1, regs, v => { regs = v; draw(); })), box,
    el("p", { class: "note" }, "Limits for compute capability 8.6 (RTX 30-series): 100 KB shared memory, 1,536 threads, 16 blocks and 65,536 registers per SM. Simplified: allocation granularity is ignored. Registers per thread default to an assumed 64."),
    measured(`Starts at V3's launch: ${P("VthreeSmemKB")} KB of shared memory and ${P("VthreeThreads")} threads per block, so one block of eight warps per SM, as the paper reports.`)];
}

function amdahl() {
  const parts = [["generating text", "EsGenPct"], ["CPU preprocessing", "EsPrePct"], ["vision encoder", "EsEncPct"], ["frame decoding", "EsDecPct"], ["reading the prompt", "EsPrefillPct"]].map(([n, k]) => [n, num(P(k))]);
  const colors = ["#2f5bd3", "#d9a441", "#2e7d4f", "#8a6fd1", "#c0362c"];
  const attn = num(P("EncAttnPct")) / 100 * num(P("EsEncPct")) / 100;
  const choices = [["attention", attn], ...parts.map(([n, v]) => [n, v / 100])];
  let which = 0, s = 10;
  const bar = el("div", { style: "display:flex;height:26px;border-radius:6px;overflow:hidden;margin:6px 0" }, parts.map(([n, v], i) => el("div", { title: `${n}: ${v}%`, style: `width:${v}%;background:${colors[i]};color:#fff;font-size:11px;padding:4px;white-space:nowrap;overflow:hidden` }, `${n} ${v}%`)));
  const out = el("div"), W = 380, H = 160;
  const draw = () => {
    const p = choices[which][1], sp = x => 1 / ((1 - p) + p / x), x = axis(1, 100, 40, W - 10, true), y = axis(1, Math.max(1.05, 1 / (1 - p)) * 1.05, H - 24, 10);
    const pts = []; for (let v = 1; v <= 100; v *= 1.1) pts.push(`${x(v)},${y(sp(v))}`);
    out.replaceChildren(el("p", {}, `Speeding up ${choices[which][0]} (p = ${pct(p, 1)} of a caption) by ${s}× gives `, el("b", {}, `${fmt(sp(s), 3)}×`), ` overall; the limit as s → ∞ is ${fmt(1 / (1 - p), 3)}×.`),
      sv("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" }, sv("polyline", { points: pts.join(" "), fill: "none", stroke: "#2f5bd3", "stroke-width": 2 }),
        sv("line", { x1: 40, x2: W - 10, y1: y(1 / (1 - p)), y2: y(1 / (1 - p)), stroke: "#c0362c", "stroke-dasharray": "4 3" }), sv("circle", { cx: x(s), cy: y(sp(s)), r: 5, fill: "#2f5bd3" }),
        sv("text", { x: 42, y: H - 6 }, "1×"), sv("text", { x: W - 40, y: H - 6 }, "100×"), sv("text", { x: 44, y: y(1 / (1 - p)) - 4, style: "fill:#c0362c" }, "limit")));
  };
  draw();
  return [measured(`Where a caption's ${P("EsTotalMs")} ms go:`), bar,
    ctlRow(select("speed up", choices.map(([n], i) => [String(i), n]), "0", v => { which = +v; draw(); }), slider("by a factor of", 1, 100, 1, s, v => { s = v; draw(); }, v => v + "×")), out,
    measured(`Attention is ${P("EncAttnPct")}% of the encoder's time, so about ${P("AttnCaptionMeasPct")}% of a caption. ${srcs("paper", ["EsTotalMs", "EncAttnPct"])}`)];
}

function clockChart() {
  const rows = [["V2", num(P("DepVtwoMs")), num(P("DepVtwoGhz")), num(P("PinVtwoMs"))], ["V3", num(P("DepVthreeMs")), num(P("DepVthreeGhz")), num(P("PinVthreeMs"))]];
  const W = 820, H = 150, x = axis(0, 2.2, 150, W - 30);
  return [sv("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" }, rows.flatMap(([n, dep, ghz, pin], i) => {
    const y = 14 + i * 64;
    return [sv("text", { x: 0, y: y + 14, style: "fill:#1d1d1f" }, `${n} unpinned (${ghz} GHz)`), sv("rect", { x: 150, y, width: x(dep) - 150, height: 20, fill: "#d9a441", rx: 3 }), sv("text", { x: x(dep) + 6, y: y + 15 }, `${dep} ms`),
      sv("text", { x: 0, y: y + 40, style: "fill:#1d1d1f" }, `${n} at ${P("PinMhz")} MHz`), sv("rect", { x: 150, y: y + 26, width: x(pin) - 150, height: 20, fill: "#2f5bd3", rx: 3 }), sv("text", { x: x(pin) + 6, y: y + 41 }, `${pin} ms`)];
  })), measured(`Under the laptop's power cap each kernel settles at its own clock, so unpinned V3 looked ${P("DepSavingMs")} ms faster than V2; at equal clock the gap is ${P("PinSavingMs")} ms. Compare kernels at a pinned clock. ${srcs("paper", ["DepVtwoGhz", "PinVtwoMs"])}`)];
}

// ============================================================================================================
// Memory & bus
// ============================================================================================================
const RP = () => EVAL?.related_params || {};
function viewBus() {
  const rel = hasRelated() && RP().dram;
  return [
    el("section", {}, el("h2", {}, "A shared bus, simulated in your browser"), rel ? busSim() : el("p", { class: "note" }, "Needs the DMA-Sense bus study (github.com/charithra754-boop/dma_sense): clone it to ~/Projects/dma_sense, or start the dashboard with --related pointing at its paper/generated/numbers.tex.")),
    el("div", { class: "grid2" },
      el("section", {}, el("h2", {}, "Utilisation and the saturation knee"), rel ? kneeCalc() : el("p", { class: "note" }, "Needs the bus study.")),
      el("section", {}, el("h2", {}, "Power cap and the DVFS governor"), rel ? powerSim() : el("p", { class: "note" }, "Needs the bus study."))),
    el("section", {}, el("h2", {}, "Cache simulator"), cacheSim()),
    rel ? el("section", {}, el("h2", {}, "What the full simulation found"), studyCharts()) : null];
}

function rng(seed) { return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

// Toy shared-bus simulation: camera DMA, NPU reads and IMU packets on one non-preemptive bus.
function simulateBus({ policy, burst, fps, ms, params }) {
  const bw = params.dram.peak_bw_GBps, Bo = params.sim.burst_overhead_B, F = params.camera.frame_bytes;
  const cap = params.sim.cap_B, split = params.sim.split_B, imuB = params.imu.packet_bytes, imuT = 1e9 / params.imu.rate_hz;
  const npuB = params.npu.burst_B, end = ms * 1e6, rand = rng(7);
  const svc = b => (b + Bo) / bw;                       // ns for a piece of b bytes
  const ev = [];                                         // [time, master, bytes]
  const period = 1e9 / fps, readout = params.camera.readout_frac * period;
  for (let f = 0; f * period < end; f++) {
    const t0 = f * period, n = Math.ceil(F / burst);
    for (let k = 0; k < n; k++) ev.push([t0 + (k + 1) / n * readout, "cam", Math.min(burst, F - k * burst)]);
    const nr = Math.ceil(F / npuB);                      // the NPU reads the previous frame back, spread over the period
    if (f > 0) for (let k = 0; k < nr; k++) ev.push([t0 + (k + rand()) / nr * period * 0.9, "npu", npuB]);
  }
  for (let t = imuT * 0.37; t < end; t += imuT * (0.98 + 0.04 * rand())) ev.push([t, "imu", imuB]);
  ev.sort((a, b) => a[0] - b[0]);
  // Queues are arrays read from a head index: shift() copies the array, and past the knee the camera and NPU
  // queues grow to many thousands of requests, which froze the page for seconds at a time.
  const q = { imu: [], npu: [], cam: [] }, head = { imu: 0, npu: 0, cam: 0 }, order = ["imu", "npu", "cam"];
  const waiting = k => q[k].length - head[k];
  let t = 0, i = 0, rr = 0, busy = 0;
  const log = [], waits = [];
  while (i < ev.length || order.some(waiting)) {
    while (i < ev.length && ev[i][0] <= t) { const [ta, k, b] = ev[i++]; q[k].push({ ta, left: b }); }
    const ready = order.filter(waiting);
    if (!ready.length) { t = ev[i][0]; continue; }
    let k;
    if (policy === "rr") { for (let j = 0; j < 3; j++) { const c = order[(rr + j) % 3]; if (waiting(c)) { k = c; rr = (rr + j + 1) % 3; break; } } }
    else k = ready[0];                                   // fixed priority: IMU > NPU > camera
    const r = q[k][head[k]];
    let piece = r.left;
    if (k === "cam" && policy === "cap") piece = Math.min(piece, cap);
    if (k === "cam" && policy === "adaptive") {
      const imuSoon = waiting("imu") || (i < ev.length && ev.slice(i, i + 50).some(e => e[1] === "imu" && e[0] < t + svc(piece)));
      if (imuSoon) piece = Math.min(piece, split);
    }
    const d = svc(piece);
    if (k === "imu") waits.push(t - r.ta);
    if (t > 50e6 && t < 56e6) log.push([t, d, k]);       // a window after the NPU has started reading
    t += d; busy += d; r.left -= piece;
    if (r.left <= 0) head[k]++;
    if (t > end * 1.5) break;                            // overloaded: stop
  }
  waits.sort((a, b) => a - b);
  const p99 = waits[Math.min(waits.length - 1, Math.floor(0.99 * waits.length))];
  const camPiece = policy === "cap" ? Math.min(burst, cap) : policy === "adaptive" ? Math.min(burst, split) : burst;
  const bound = (policy === "rr" ? svc(camPiece) + svc(npuB) : svc(Math.max(camPiece, npuB))) + svc(imuB);  // others' pieces + its own
  return { waits, p99, max: waits[waits.length - 1], util: busy / Math.max(t, end), log, bound, backlog: t > end * 1.02 };
}

function busSim() {
  const params = RP();
  let policy = "fp", burst = 1024, fps = 60;
  const box = el("div"), stats = el("div");
  const run = () => {
    const r = simulateBus({ policy, burst, fps, ms: 400, params });
    // Gantt: 100 µs around the first IMU grant after 50 ms
    const imuAt = (r.log.find(e => e[2] === "imu") || r.log[0] || [0])[0], t0 = imuAt - 60e3, t1 = imuAt + 40e3;
    const W = 820, H = 120, x = axis(t0, t1, 60, W - 10), rows = { imu: 20, npu: 50, cam: 80 }, col = { imu: "#c0362c", npu: "#2e7d4f", cam: "#2f5bd3" };
    const gantt = sv("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" },
      Object.entries(rows).map(([k, y]) => sv("text", { x: 0, y: y + 12, style: "fill:#1d1d1f" }, k === "cam" ? "camera DMA" : k.toUpperCase())),
      r.log.filter(([s, d]) => s + d > t0 && s < t1).map(([s, d, k]) => sv("rect", { x: x(Math.max(s, t0)), y: rows[k], width: Math.max(1, x(Math.min(s + d, t1)) - x(Math.max(s, t0)) - 0.5), height: 18, fill: col[k], rx: 2 }, sv("title", {}, `${k} ${fmt(d / 1e3, 2)} µs`))),
      sv("text", { x: 60, y: H - 4 }, "100 µs of bus time around one IMU packet; each block is one non-preemptive piece"));
    // histogram of IMU waits
    const maxW = Math.max(...r.waits, 1), bins = 24, hist = Array(bins).fill(0);
    r.waits.forEach(w => hist[Math.min(bins - 1, Math.floor(w / maxW * bins))]++);
    const hm = Math.max(...hist), HW = 380, HH = 120;
    const histo = sv("svg", { viewBox: `0 0 ${HW} ${HH}`, width: "100%" }, hist.map((h, i) => sv("rect", { x: 10 + i * (HW - 20) / bins, y: HH - 20 - h / hm * (HH - 30), width: (HW - 20) / bins - 2, height: h / hm * (HH - 30), fill: "#c0362c", opacity: .7 })),
      sv("text", { x: 10, y: HH - 4 }, "0"), sv("text", { x: HW - 60, y: HH - 4 }, fmtUs(maxW)));
    box.replaceChildren(gantt);
    stats.replaceChildren(el("div", { class: "grid2", style: "gap:16px" },
      el("div", {}, el("div", { class: "tiles" }, tile(fmtUs(r.p99), "IMU wait, 99th percentile"), tile(fmtUs(r.max), "IMU wait, worst"), tile(fmtUs(r.bound), "bound: one piece + the IMU's own"), tile(pct(r.util), "bus utilisation")),
        r.backlog ? el("p", { class: "err" }, "The bus cannot keep up at this frame rate: the queue grows without bound (past the knee).") : null),
      el("div", {}, el("p", { class: "note", style: "margin:0" }, `IMU wait times, ${r.waits.length} packets`), histo)));
  };
  run();
  return [ctlRow(select("arbitration", [["fp", "fixed priority (IMU > NPU > camera)"], ["rr", "round-robin"], ["cap", `burst-capped (${params.sim.cap_B} B pieces)`], ["adaptive", `adaptive split (${params.sim.split_B} B when the IMU is due)`]], policy, v => { policy = v; run(); }),
    slider("camera burst (bytes)", 6, 11, 1, 10, v => { burst = 2 ** v; run(); }, v => 2 ** v), slider("frame rate (fps)", 15, 240, 15, fps, v => { fps = v; run(); })),
    box, stats,
    toy(`Three masters on one ${params.dram.peak_bw_GBps} GB/s bus with a ${params.sim.burst_overhead_B}-byte overhead per piece, using the study's parameter file: a camera DMA writing ${params.camera.frame_bytes.toLocaleString()}-byte frames in bursts, an NPU reading each frame back in ${params.npu.burst_B}-byte bursts, and ${params.imu.packet_bytes}-byte IMU packets at ${params.imu.rate_hz} Hz. 400 ms of bus time. No cache, DRAM rows, power cap or NPU compute: the study's simulator has all of those, so its numbers differ.`)];
}

function kneeCalc() {
  const p = RP(), F = p.camera.frame_bytes, bw = p.dram.peak_bw_GBps * 1e9, Bo = p.sim.burst_overhead_B, imu = p.imu.rate_hz * p.imu.packet_bytes;
  let B = 1024;
  const box = el("div");
  const draw = () => {
    const eta = B / (B + Bo), rho = fps => (2 * fps * F + imu) / (bw * eta), knee = (bw * eta - imu) / (2 * F);
    const W = 380, H = 220, m = { l: 40, r: 10, t: 16, b: 32 }, x = axis(0, 240, m.l, W - m.r), y = axis(0, 1.6, H - m.b, m.t);
    const marks = [[num(Q("kneePredFps")), "#1d1d1f", "predicted"], [num(Q("kneePinnedFps")), "#2e7d4f", "pinned clock"], [num(Q("kneeFps")), "#c0362c", "power-capped"]];
    box.replaceChildren(sv("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" }, frame(W, H, m, [0, 240], [0, 1.6], "frames per second", "utilisation ρ", false, false),
      sv("line", { x1: x(0), x2: x(240), y1: y(1), y2: y(1), stroke: "#c0362c", "stroke-dasharray": "4 3" }),
      sv("polyline", { points: [0, Math.min(240, (1.6 * bw * eta - imu) / (2 * F))].map(f => `${x(f)},${y(rho(f))}`).join(" "), fill: "none", stroke: "#2f5bd3", "stroke-width": 2 }),
      marks.map(([f, c, t], i) => [sv("line", { x1: x(f), x2: x(f), y1: m.t, y2: H - m.b, stroke: c, opacity: .6 }), sv("text", { x: x(f) + 3, y: m.t + 12 + i * 13, style: `fill:${c}` }, `${t} ${f}`)])),
      el("p", {}, `ρ(fps) = (2·fps·F + IMU bytes/s) ÷ (BW · η(B)), with η(${B}) = ${fmt(eta, 3)}: the knee (ρ = 1) is at `, el("b", {}, `${fmt(knee, 0)} fps`), "."));
  };
  draw();
  return [ctlRow(slider("camera burst B (bytes)", 6, 11, 1, 10, v => { B = 2 ** v; draw(); }, v => 2 ** v)), box,
    measured(`The line assumes the NPU reads each frame once (camera writes F, NPU reads F). At 1 KB bursts it reproduces the study's predicted ${Q("kneePredFps")} fps. The simulated knee came at ${Q("kneeFps")} fps (${Q("kneePinnedFps")} with the clock pinned): row activations, NPU compute and the power cap are not in the formula. ${srcs("related", ["kneeFps", "kneePredFps"])}`)];
}

function powerSim() {
  const p = RP().power, steps = [...p.dvfs_steps_MHz].sort((a, b) => a - b), lo = steps[0], hi = steps[steps.length - 1];
  const eb = p.e_bit_pJ * 8e-12;
  const power = (busy, dramMBs, f) => { const v = p.v_min + (p.v_max - p.v_min) * (f - lo) / Math.max(1, hi - lo); return { v, P: p.static_W + p.c_eff_nF * 1e-9 * v * v * f * 1e6 * (0.1 + 0.9 * busy) + eb * dramMBs * 1e6 }; };
  let busy = 0.6, dram = 80;
  const box = el("div");
  const draw = () => {
    const rows = steps.map(f => ({ f, ...power(busy, dram, f) })), ok = rows.filter(r => r.P <= p.cap_W), pick = ok.length ? ok[ok.length - 1].f : lo;
    const W = 380, H = 170, x = axis(0, 0.5, 80, W - 20);
    box.replaceChildren(sv("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" },
      rows.map((r, i) => [sv("text", { x: 0, y: 30 + i * 44, style: "fill:#1d1d1f" }, `${r.f} MHz`), sv("text", { x: 0, y: 44 + i * 44 }, `V = ${fmt(r.v, 2)}`),
        sv("rect", { x: 80, y: 18 + i * 44, width: x(Math.min(0.5, r.P)) - 80, height: 22, rx: 3, fill: r.f === pick ? "#2f5bd3" : r.P > p.cap_W ? "#f8cfc9" : "#d3e0fb" }),
        sv("text", { x: x(Math.min(0.5, r.P)) + 4, y: 34 + i * 44 }, `${fmt(r.P, 3)} W`)]),
      sv("line", { x1: x(p.cap_W), x2: x(p.cap_W), y1: 8, y2: H - 8, stroke: "#c0362c", "stroke-dasharray": "4 3" }), sv("text", { x: x(p.cap_W) + 3, y: H - 6, style: "fill:#c0362c" }, `cap ${p.cap_W} W`)),
      el("p", {}, "The governor runs at ", el("b", {}, `${pick} MHz`), `: the fastest step whose power stays under the cap${ok.length ? "" : " (none does: it stays at the lowest)"}.`));
  };
  draw();
  return [ctlRow(slider("bus busy fraction", 0, 1, 0.05, busy, v => { busy = v; draw(); }, v => pct(v)), slider("DRAM traffic (MB/s)", 0, 200, 5, dram, v => { dram = v; draw(); })), box,
    measured(`P = P_static + C·V²·f·(0.1 + 0.9·busy) + e_bit·traffic, with V rising linearly from ${p.v_min} to ${p.v_max} V across the clock steps: the study's power function and its assumed constants (C = ${p.c_eff_nF} nF, ${p.e_bit_pJ} pJ/bit, ${p.static_W} W static). In the full simulation this cap moved the knee from ${Q("kneePinnedFps")} to ${Q("kneeFps")} fps.`)];
}

function cacheSim() {
  // Defaults and the timings quoted below come from the bus study's parameter file when it is loaded.
  const pc = RP().cache, pd = RP().dram;
  let size = pc?.size_KB ?? 16, ways = pc?.ways ?? 4, line = pc?.line_B ?? 32, pattern = "seq", stride = 64;
  const box = el("div");
  const trace = () => {
    const n = 4096, out = [], r = rng(3), ws = size * 1024 * 2;
    for (let i = 0; i < n; i++) {
      if (pattern === "seq") out.push(i * 4);
      else if (pattern === "stride") out.push((i * stride) % (1 << 20));
      else if (pattern === "rand") out.push(Math.floor(r() * ws / 4) * 4);
      else { const N = 128, row = i % N, col = Math.floor(i / N) % N; out.push((row * N + col) * 4); }  // column walk of a row-major 128×128 float matrix
    }
    return out;
  };
  const draw = () => {
    const sets = Math.max(1, size * 1024 / line / ways), cache = Array.from({ length: sets }, () => []);
    let hits = 0; const strip = [];
    trace().forEach((a, i) => {
      const blk = Math.floor(a / line), s = blk % sets, set = cache[s], j = set.indexOf(blk);
      const hit = j >= 0; if (hit) { hits++; set.splice(j, 1); } else if (set.length >= ways) set.shift();
      set.push(blk); if (i < 512) strip.push(hit);
    });
    const rate = hits / 4096, amat = 10 + (1 - rate) * 60;
    box.replaceChildren(el("div", { class: "tiles" }, tile(pct(rate, 1), "hit rate"), tile(sets, "sets"), tile(`${fmt(amat, 0)} ns`, "average access time (toy)")),
      el("p", { class: "note", style: "margin-top:8px" }, "The first 512 accesses (green hit, red miss):"),
      el("div", { style: "display:flex;flex-wrap:wrap;gap:1px" }, strip.map(h => el("span", { style: `width:6px;height:10px;background:${h ? "#2e7d4f" : "#c0362c"};opacity:.8` }))));
  };
  draw();
  return [ctlRow(select("access pattern", [["seq", "sequential scan (4-byte words)"], ["stride", "strided"], ["rand", "random, working set 2× the cache"], ["col", "column walk of a row-major matrix"]], pattern, v => { pattern = v; draw(); }),
    slider("stride (bytes)", 4, 512, 4, stride, v => { stride = v; draw(); }),
    slider("cache size (KB)", 1, 64, 1, size, v => { size = v; draw(); }),
    select("associativity", [["1", "direct-mapped"], ["2", "2-way"], ["4", "4-way"], ["8", "8-way"]], String(ways), v => { ways = +v; draw(); }),
    select("line size", [["16", "16 B"], ["32", "32 B"], ["64", "64 B"]], String(line), v => { line = +v; draw(); })), box,
    toy(`A set-associative LRU cache over 4,096 word accesses. Average access time assumes a 10 ns hit and a 60 ns miss penalty${pd ? ` (between the study's ${pd.row_hit_ns} ns SDRAM row hit and ${pd.row_miss_ns} ns row miss)` : ""}. A sequential scan hits on all but the first word of each line; a column walk over a row-major matrix touches a new line every access, which is why the GPU kernels tile their matrices.${pc ? ` Defaults match the study's ${pc.size_KB} KB ${pc.ways}-way cache with ${pc.line_B}-byte lines.` : ""}`)];
}

function studyCharts() {
  const pols = [["Drop", "frame dropping"], ["FP", "fixed priority"], ["RR", "round-robin"], ["Cap", "burst-capped"], ["Adapt", "adaptive split"], ["Edf", "deadline-aware"]];
  const fpsK = [["Sixty", 60], ["OneTwenty", 120], ["OneEighty", 180]], cols = ["#9fb7ec", "#2f5bd3", "#16307a"];
  const W = 820, H = 260, m = { l: 50, r: 10, t: 20, b: 40 }, y = axis(1, 3000, H - m.b, m.t, true), gw = (W - m.l - m.r) / pols.length;
  const chart = sv("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%" }, frame(W, H, m, [0, 1], [1, 3000], "", "IMU p99 latency (µs, log scale)", false, true).filter(e => !(e.tagName === "text" && +e.getAttribute("y") > H - 30)),
    pols.flatMap(([k, name], i) => [sv("text", { x: m.l + i * gw + 6, y: H - 22, style: "fill:#1d1d1f" }, name),
      ...fpsK.map(([fk, f], j) => { const v = num(Q(`imu${k}${fk}`)); return sv("rect", { x: m.l + i * gw + 8 + j * (gw - 16) / 3, y: y(Math.max(1, v)), width: (gw - 16) / 3 - 3, height: H - m.b - y(Math.max(1, v)), fill: cols[j], rx: 2 }, sv("title", {}, `${name} at ${f} fps: ${Q(`imu${k}${fk}`)} µs; frames dropped ${Q(`drop${k}${fk}`)}%`)); })]),
    sv("line", { x1: m.l, x2: W - m.r, y1: y(1000), y2: y(1000), stroke: "#c0362c", "stroke-dasharray": "4 3" }), sv("text", { x: W - 230, y: y(1000) - 4, style: "fill:#c0362c" }, "1 ms deadline"));
  return [chart, el("div", { class: "legend" }, fpsK.map(([, f], j) => el("span", {}, el("span", { class: "sw", style: `background:${cols[j]}` }), `${f} fps`)), el("span", {}, "hover for frames dropped")),
    measured(`${Q("nRuns")} runs of the full simulator (cache, SDRAM rows, power cap, NPU compute) over ${Q("nClips")} aerial clips. Every scheduler keeps the IMU far under its deadline except deadline-aware arbitration past the knee (${Q("imuEdfOneEighty")} µs at 180 fps). ${srcs("related", ["imuFPOneTwenty", "nRuns"])}`)];
}

// ============================================================================================================
// Math
// ============================================================================================================
const eq = (...kids) => el("div", { class: "eq" }, kids);
const sub = t => el("sub", {}, t), sup = t => el("sup", {}, t);
function mathBlock(title, formula, explain, worked) {
  return el("div", { class: "mblock" }, el("h3", {}, title), eq(formula), el("p", {}, explain), worked ? el("div", { class: "worked" }, el("b", {}, "Worked, with real numbers"), worked) : null);
}
function viewMath() {
  const d = R.diag, T = d.timeline, w = T.find(x => x.index === sel) || T[0], E1 = EVAL?.e1, E2 = EVAL?.e2, p = RP();
  const L = d.language, A = d.summary.anatomy;
  const w2 = T[Math.min(T.length - 1, 1)];
  const jac = w && (() => { const a = new Set(w.caption.toLowerCase().match(/[a-z]+/g)), b = new Set(w2.caption.toLowerCase().match(/[a-z]+/g)); const i = [...a].filter(x => b.has(x)).length; return [i, new Set([...a, ...b]).size]; })();
  const gap = E1?.length_gap, lp = gap != null ? Math.exp(-(gap ** 2) / (2 * 36)) : null;
  const N = 1024, H_ = 12, dd = 64;
  const text = !w ? [el("p", { class: "note" }, "No window of this run was captioned, so the worked examples that use its captions are left out.")] : [
    mathBlock("Next-token probability and greedy decoding", ["p(w | context) = e", el("sup", {}, "z", sub("w")), " ÷ Σ", sub("j"), " e", el("sup", {}, "z", sub("j")), "      w", sub("t"), " = argmax", sub("w"), " p(w | images, w", sub("<t"), ")"],
      "The model outputs a score z for every token in its vocabulary; softmax turns scores into probabilities. Greedy decoding takes the most likely token at every step.",
      `This run used ${R.settings.decoding} decoding, at most ${R.settings.max_new_tokens} new tokens per caption.`),
    mathBlock("Sequence probability and the confidence score", ["log p(w", sub("1..T"), ") = Σ", sub("t"), " log p(w", sub("t"), " | w", sub("<t"), ")      score = (1/T) Σ", sub("t"), " log p(w", sub("t"), " | w", sub("<t"), ")      p̄ = e", sup("score")],
      "The chain rule makes a sequence's probability the product of its token probabilities. Dividing the log by T removes the length effect, and e^score is the geometric-mean token probability.",
      `Window ${clock(w.start_s)}: score ${fmt(w.mean_logprob, 3)}, so p̄ = e^${fmt(w.mean_logprob, 3)} = ${fmt(Math.exp(w.mean_logprob), 3)}. Cutoff ${fmt(d.cutoff, 3)} (the 10th percentile on training clips) → ${w.mean_logprob < d.cutoff ? "flagged uncertain" : "not flagged"}.`),
    mathBlock("Jaccard similarity, distinct-n and novelty", ["J(A, B) = |A ∩ B| ÷ |A ∪ B|      distinct-n = |unique n-grams| ÷ |n-grams|      novelty", sub("k"), " = |C", sub("k"), " ∖ ∪", sub("j<k"), " C", sub("j"), "| ÷ |C", sub("k"), "|"],
      "Jaccard compares two word sets; distinct-n measures repetition over all captions; novelty is the share of a caption's content words never used before.",
      `All words of the captions at ${clock(w.start_s)} and ${clock(w2.start_s)}: ${jac[0]} shared of ${jac[1]}, J = ${fmt(jac[0] / jac[1], 2)}. This run: distinct-1 ${fmt(L.distinct_1)}, distinct-2 ${fmt(L.distinct_2)}; the summary reuses ${pct(A.bigrams_in_captions)} of its bigrams from the captions.`),
    mathBlock("BLEU", ["p", sub("n"), " = Σ min(count", sub("cand"), "(g), max", sub("ref"), " count(g)) ÷ Σ count", sub("cand"), "(g)      BP = min(1, e", sup("1 − r/c"), ")      BLEU = BP · exp(Σ", sub("n=1..4"), " ¼ log p", sub("n"), ")"],
      "Modified n-gram precision clips each n-gram's count at the most any reference uses it; the brevity penalty punishes candidates shorter than the references (r reference length, c candidate length).",
      E1 ? `E1 on ${E1.clips} test clips: BLEU-1 ${fmt(E1.scores["BLEU-1"], 3)} down to BLEU-4 ${fmt(E1.scores["BLEU-4"], 3)}: longer n-grams match much less often.` : null),
    mathBlock("CIDEr-D", ["g", sup("n"), "(s) = TF-IDF vector of s's n-grams      CIDEr", sub("n"), " = (10/m) Σ", sub("refs"), " e", sup("−(l_c − l_r)² / 2σ²"), " · min(g", sup("n"), "(c), g", sup("n"), "(r)) · g", sup("n"), "(r) ÷ (‖g", sup("n"), "(c)‖ ‖g", sup("n"), "(r)‖)"],
      "Each n-gram is weighted by how distinctive it is across the dataset (TF-IDF), candidate and reference vectors are compared by cosine, n = 1..4 are averaged, and a Gaussian penalty (σ = 6 words) punishes length differences.",
      E1 && gap != null ? `Captions run ${fmt(E1.outputs.mean_words, 1)} words against the references' ${fmt(E1.outputs.reference_mean_words, 1)}: the mean gap of ${fmt(gap, 2)} words gives a penalty factor e^(−${fmt(gap, 2)}²/72) = ${fmt(lp, 2)} for a typical pair. Corpus CIDEr is ${fmt(E1.scores.CIDEr, 3)} with the penalty and ${fmt(E1.cider_no_length_penalty, 3)} without it (results/e1/diagnostics_test.json, a diagnostic).` : null),
    mathBlock("Macro-F1", ["P", sub("c"), " = TP", sub("c"), " ÷ (TP", sub("c"), " + FP", sub("c"), ")   R", sub("c"), " = TP", sub("c"), " ÷ (TP", sub("c"), " + FN", sub("c"), ")   F1", sub("c"), " = 2P", sub("c"), "R", sub("c"), " ÷ (P", sub("c"), " + R", sub("c"), ")   macro-F1 = (1/K) Σ", sub("c"), " F1", sub("c")],
      "Macro-F1 averages per-class F1, so every class counts equally however rare: always answering the largest class gets good accuracy but terrible macro-F1.",
      E2 ? `E2: accuracy ${fmt(E2.strict.accuracy, 3)}, macro-F1 ${fmt(E2.strict.macro_f1, 3)}; always answering "no event" gets accuracy ${fmt(E2.baselines.always_NonEvent.accuracy, 3)} but macro-F1 ${fmt(E2.baselines.always_NonEvent.macro_f1, 3)}.` : null),
    ngramCalc()];
  const flops = 4 * H_ * N * N * dd, qkvo = 16 * H_ * N * dd, nxn = 16 * H_ * N * N;
  const par = [
    mathBlock("Scaled dot-product attention", ["S = Q K", sup("T"), " ÷ √d      P = softmax", sub("row"), "(S)      O = P V      Q, K, V, O ∈ ℝ", sup("H × N × d")],
      "Each of N tokens attends to all N tokens in each of H heads: two matrix products around a row-wise softmax.",
      `The encoder's shape: H = ${H_}, N = ${N}, d = ${dd}.`),
    mathBlock("FLOPs and bytes", ["FLOPs = 2·H·N²·d (QK", sup("T"), ") + 2·H·N²·d (PV) = 4·H·N²·d      bytes", sub("QKVO"), " = 4 tensors · H·N·d · 4 B      bytes", sub("N×N"), " = 4 passes · H·N² · 4 B"],
      "Each multiply–add is 2 FLOPs. The unfused kernels write and read the N×N matrix twice (scores, then probabilities).",
      `4·${H_}·${N}²·${dd} = ${fmt(flops / 1e9, 2)} GFLOP. Q, K, V, O: ${fmt(qkvo / 1e6, 1)} MB. N×N traffic: 16·${H_}·${N}² = ${fmt(nxn / 1e6, 0)} MB (the paper measures ${P("NxNMB")} MB).`),
    mathBlock("Arithmetic intensity and the roofline", ["I = FLOPs ÷ bytes      T ≥ max(FLOPs ÷ π, bytes ÷ β)      ridge = π ÷ β      I", sub("unfused"), " = N·d ÷ (4d + 4N)      I", sub("fused"), " = N ÷ 4"],
      "Divide the FLOPs by the bytes: with the N×N matrix in DRAM the intensity saturates near d/4 = 16 as N grows; fused, it grows with N.",
      `π = ${P("PeakTflops")} TFLOPS, β = ${P("DramGBs")} GB/s → ridge ${fmt(num(P("PeakTflops")) * 1000 / num(P("DramGBs")), 1)} FLOP/B. I_unfused = ${N}·${dd} ÷ (${4 * dd} + ${4 * N}) = ${fmt(N * dd / (4 * dd + 4 * N), 1)} (below the ridge: memory-bound); I_fused = ${N}/4 = ${N / 4} (above: compute-bound). Floor of the N×N traffic alone: ${P("NxNMB")} MB ÷ ${P("DramGBs")} GB/s = ${P("NxNFloorMs")} ms.`),
    mathBlock("Online softmax", ["m′ = max(m, x)      ℓ′ = ℓ · e", sup("m − m′"), " + e", sup("x − m′"), "      o′ = o · e", sup("m − m′"), " + e", sup("x − m′"), " v", sub("x")],
      "Invariant: after any prefix, ℓ = Σ e^(x_i − m) over the prefix, with m its maximum. A new maximum rescales the old sum (and the partial output) by e^(m − m′), so one pass gives exactly the two-pass result. Subtracting the maximum keeps every exponent ≤ 0, so nothing overflows.",
      `V3 applies it per query row over key tiles of ${P("VthreeKeys")} (see the step-through on the GPU kernels tab).`),
    mathBlock("Tiling reuse", ["global loads", sub("naive"), " = 2·M·N·K      global loads", sub("tiled"), " = 2·M·N·K ÷ T"],
      "Without tiling every output element streams a full row and column. With T×T tiles in shared memory, each loaded value is used T times.",
      `V2's ${P("VtwoTile")} tiles cut the matrix products' global loads by about 64× against one thread per output. The measured V1 → V2 gain is smaller, ${fmt(num(P("PinVoneMs")) / num(P("PinVtwoMs")), 1)}× (${P("PinVoneMs")} → ${P("PinVtwoMs")} ms): V1's loads mostly hit L1, and loads are not its only cost.`),
    mathBlock("Amdahl's law", ["S(s) = 1 ÷ ((1 − p) + p ÷ s)      lim", sub("s→∞"), " S = 1 ÷ (1 − p)"],
      "Only the fraction p of the time that you speed up gets faster.",
      `Attention: p = ${P("EncAttnPct")}% × ${P("EsEncPct")}% = ${fmt(num(P("EncAttnPct")) * num(P("EsEncPct")) / 100, 2)}% of a caption → at most ${fmt(1 / (1 - num(P("EncAttnPct")) * num(P("EsEncPct")) / 1e4), 3)}×. Generation: p = ${P("EsGenPct")}% → up to ${fmt(1 / (1 - num(P("EsGenPct")) / 100), 2)}×.`),
    mathBlock("Clock scaling", ["t", sub("compute"), " ∝ 1 ÷ f      t", sub("memory"), " ≈ constant in f"],
      "Compute-bound time scales with the SM clock; DRAM-bound time mostly does not. That is why predictions written at the FMA peak's clock had to be rescaled, and why kernels must be compared at one pinned clock.",
      `${P("PeakGhz")} GHz → ${P("PinMhz")} MHz is a factor ${fmt(num(P("PeakGhz")) * 1000 / num(P("PinMhz")), 3)}. V2's predicted range moved from ${P("PredVtwoLo")}–${P("PredVtwoHi")} ms to ${P("PinVtwoPredLo")}–${P("PinVtwoPredHi")} ms; it measured ${P("PinVtwoMs")} ms.`)];
  const bus = p.dram ? (() => {
    const bw = p.dram.peak_bw_GBps, Bo = p.sim.burst_overhead_B, F = p.camera.frame_bytes, cap = p.sim.cap_B, pw = p.power;
    const hold = (1024 + Bo) / bw, Tc = Math.ceil(F / cap) * (cap + Bo) / bw / 1e6, Tu = Math.ceil(F / 1024) * (1024 + Bo) / bw / 1e6;
    const P100 = pw.static_W + pw.c_eff_nF * 1e-9 * pw.v_max ** 2 * 100e6;
    return [
      mathBlock("Burst efficiency", ["η(B) = B ÷ (B + B", sub("o"), ")"], "Every piece on the bus pays a fixed overhead B_o (arbitration and command). Long bursts amortise it.",
        `B_o = ${Bo} B: η(64) = ${fmt(64 / (64 + Bo), 3)}, η(1024) = ${fmt(1024 / (1024 + Bo), 3)}.`),
      mathBlock("Blocking bounds", ["W", sup("FP"), " ≤ t", sub("a"), " + B", sub("max"), " ÷ BW      W", sup("RR"), " ≤ t", sub("a"), " + (N − 1)·B", sub("max"), " ÷ BW      W", sup("cap"), " ≤ t", sub("a"), " + B", sub("cap"), " ÷ BW"],
        "A non-preemptive bus: an urgent request can wait for the piece already on the bus (fixed priority), for one piece from each other master (round-robin), or only for a capped piece.",
        `A 1 KB camera burst holds the ${bw} GB/s bus for (1024 + ${Bo}) B ÷ ${bw} B/ns = ${fmt(hold / 1e3, 2)} µs, which is the study's fixed-priority bound of ${Q("predFPBound")} µs. With the clock pinned the simulated p99 was ${Q("pinFPPNinetyNine")} µs.`),
      mathBlock("The cost of capping", ["T", sub("c"), " = ⌈F ÷ B", sub("cap"), "⌉ · (B", sub("cap"), " + B", sub("o"), ") ÷ BW"],
        "Smaller pieces shorten the wait for others but pay the overhead more often, so the frame takes longer to transfer.",
        `F = ${F.toLocaleString()} B: with 1 KB bursts ${fmt(Tu, 2)} ms per frame, capped at ${cap} B ${fmt(Tc, 2)} ms (+${pct(Tc / Tu - 1)}).`),
      mathBlock("Utilisation and the knee", ["ρ = (D", sub("cam"), " + D", sub("IMU"), " + D", sub("NPU"), ") ÷ (BW · η(B))      D", sub("cam"), " = fps · F      knee: ρ = 1"],
        "Demand over effective bandwidth. At ρ = 1 the queue grows without bound and frames must be dropped.",
        `Camera writes and NPU reads each frame once: 2·fps·F = ${fmt(2 * F / 1e6, 2)} MB per frame-per-second, against ${fmt(bw * 1e3 * 1024 / (1024 + Bo), 0)} MB/s effective at 1 KB bursts → about ${Q("kneePredFps")} fps (the study's prediction). Simulated: ${Q("kneeFps")} fps.`),
      mathBlock("Power and the governor", ["P = P", sub("s"), " + C·V²·f·(0.1 + 0.9·busy) + e", sub("bit"), "·8·r", sub("DRAM"), "      f = max{ f′ ∈ steps : P(f′) ≤ P", sub("cap"), " }      E = (1/N", sub("frames"), ") ∫ P dt"],
        "Dynamic power grows with voltage squared and frequency; the governor picks the fastest clock step under the cap every 100 µs. Energy per frame divides by the frames actually processed.",
        `Fully busy at ${pw.f_max_MHz} MHz and ${pw.v_max} V, before DRAM traffic: ${pw.static_W} + ${pw.c_eff_nF}e−9 · ${pw.v_max}² · 100e6 = ${fmt(P100, 3)} W, over the ${pw.cap_W} W cap, so the governor steps down.`),
      mathBlock("Average memory access time", ["AMAT = t", sub("hit"), " + miss rate · t", sub("miss penalty"), "      t", sub("SDRAM"), " = h·t", sub("row hit"), " + (1 − h)·t", sub("row miss")],
        "Caches and open DRAM rows both turn locality into speed.",
        `Row hit ${p.dram.row_hit_ns} ns, row miss ${p.dram.row_miss_ns} ns: at a row-hit rate h = 0.8, ${fmt(0.8 * p.dram.row_hit_ns + 0.2 * p.dram.row_miss_ns, 0)} ns per access; at h = 0.2, ${fmt(0.2 * p.dram.row_hit_ns + 0.8 * p.dram.row_miss_ns, 0)} ns.`),
      mathBlock("Equal-budget comparison", ["|r̄", sup("π"), sub("DRAM"), " − r̄", sup("drop"), sub("DRAM"), "| ≤ ε", sub("b"), "      |E", sup("π"), " − E", sup("drop"), "| ≤ ε", sub("e")],
        "A scheduler π is compared with frame dropping only after the dropping rate δ is tuned so both use the same DRAM bandwidth and energy: otherwise the cheaper one wins by spending less, not by being smarter.",
        `Adaptive splitting against matched dropping at ${Q("policyFps")} fps: IMU p99 ${Q("dImuAdaptOneTwenty")} µs (paired bootstrap). The same rule decided the gating question on the GPU: gated encoders against dense encoding at a lower frame rate, at equal cost.`)];
  })() : [el("p", { class: "note" }, "The bus study's formulas need the DMA-Sense study (github.com/charithra754-boop/dma_sense); see the Memory & bus tab.")];
  return [
    el("section", {}, el("h2", {}, "Text and generation"), text),
    el("section", {}, el("h2", {}, "Computing in parallel"), par),
    el("section", {}, el("h2", {}, "Memory, buses and power"), bus)];
}

function ngramCalc() {
  const T = R.diag.timeline;
  let a = 0, b = Math.min(1, T.length - 1), n = 2;
  const box = el("div");
  const words = s => s.toLowerCase().match(/[a-z]+(?:'[a-z]+)?/g) || [];
  const grams = (ws, k) => ws.slice(0, Math.max(0, ws.length - k + 1)).map((_, i) => ws.slice(i, i + k).join(" "));
  const draw = () => {
    const ca = words(T[a].caption), cb = words(T[b].caption);
    const prec = k => { const g = grams(ca, k), ref = {}; grams(cb, k).forEach(x => ref[x] = (ref[x] || 0) + 1); let m = 0; const cnt = {}; g.forEach(x => { cnt[x] = (cnt[x] || 0) + 1; if (cnt[x] <= (ref[x] || 0)) m++; }); return [m, g.length]; };
    const ps = [1, 2, 3, 4].map(prec), bp = ca.length > cb.length ? 1 : Math.exp(1 - cb.length / Math.max(1, ca.length));
    const bleu = ps.some(([m]) => m === 0) ? 0 : bp * Math.exp(ps.reduce((s, [m, t]) => s + Math.log(m / t) / 4, 0));
    const match = new Set(grams(cb, n));
    const hl = []; let i = 0; while (i < ca.length) { const g = ca.slice(i, i + n).join(" "); if (i + n <= ca.length && match.has(g)) { hl.push(el("mark", {}, g), " "); i += n; } else { hl.push(ca[i] + " "); i++; } }
    box.replaceChildren(el("p", {}, el("b", {}, "candidate: "), hl), el("p", {}, el("b", {}, "reference: "), T[b].caption),
      el("table", {}, el("tr", {}, ["n", "matched ÷ candidate n-grams", "p_n"].map(h => el("th", {}, h))), ps.map(([m, t], k) => el("tr", {}, el("td", {}, k + 1), el("td", {}, `${m} ÷ ${t}`), el("td", {}, fmt(t ? m / t : 0, 3))))),
      el("p", {}, `brevity penalty ${fmt(bp, 3)} · BLEU-4 = `, el("b", {}, fmt(bleu, 3)), bleu === 0 ? " (some p_n is zero: unsmoothed BLEU is 0)" : ""));
  };
  draw();
  const opts = T.map((w, i) => [String(i), `${clock(w.start_s)}: ${w.caption.slice(0, 50)}…`]);
  return el("div", { class: "mblock" }, el("h3", {}, "Try it: n-gram overlap between two of this run's captions"),
    ctlRow(select("candidate", opts, String(a), v => { a = +v; draw(); }), select("reference", opts, String(b), v => { b = +v; draw(); }), slider("highlight n", 1, 4, 1, n, v => { n = v; draw(); })), box,
    el("p", { class: "note" }, "Sentence-level BLEU with one reference, no smoothing; the evaluation used corpus-level scores against CapERA's five references, which are not shown here."));
}
