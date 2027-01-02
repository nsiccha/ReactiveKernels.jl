// Times the generated shader and the generated WebAssembly of one kernel in this
// browser. Both take arrays of JavaScript and return arrays of JavaScript.
import { prepare } from "./shader.mjs";

const ITEMS = 4000;
const spread = (from, to) => Float64Array.from({ length: ITEMS }, (_, i) => from + ((to - from) * i) / ITEMS);
const INPUTS = {
  cl: spread(3, 7), v1: spread(20, 40), q: spread(4, 10), v2: spread(40, 80), ka: spread(0.3, 2.3), dose: 100,
  given: Float64Array.from({ length: 7 }, (_, k) => 24 * k),
  times: Float64Array.from({ length: 481 }, (_, k) => 0.4 * k),
};

// Calls `tell` with each result as soon as it is there, and with what runs now.
export async function measure(tell) {
  const cores = navigator.hardwareConcurrency || 1;
  tell({ cores });
  // A shader that does not run leaves the WebAssembly to be timed.
  const shader = await measureShader(tell).catch((e) => {
    tell({ missing: `The shader did not run: ${e?.message ?? e}.`, first: undefined, shader: undefined });
  });
  tell({ now: "Loading the WebAssembly" });
  const module = await WebAssembly.compileStreaming(fetch(new URL("subject.wasm", import.meta.url)));
  const single = await measureWorkers(1, module, tell);
  tell({ single: single.time });
  const all = cores > 1 ? await measureWorkers(cores, module, tell) : single;
  tell({ all: all.time });
  if (shader) tell({ difference: largestDifference(shader, all.results) });
}

// The results of the shader, or nothing where the browser has no WebGPU.
async function measureShader(tell) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    tell({ missing: navigator.gpu ? "This browser has WebGPU, but no graphics unit that it may use." : "This browser has no WebGPU." });
    return;
  }
  tell({ graphics: nameOf(adapter), now: "The shader: first run" });
  const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
  const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize, maxBufferSize } });
  try {
    let runner, results;
    const run = async () => { results = await runner.run({ items: ITEMS, inputs: INPUTS }); };
    tell({ first: await timeOf(async () => { runner = await prepare(device); await run(); }) });
    tell({ now: "The shader: more runs" });
    tell({ shader: await medianTime(run) });
    const failed = results.failures.filter((f) => f !== 0).length;
    if (failed > 0) throw new Error(`the shader failed for ${failed} subjects`);
    return results;
  } finally {
    device.destroy();
  }
}

function nameOf(adapter) {
  const info = adapter.info ?? {};
  const name = info.description || [info.vendor, info.architecture].filter(Boolean).join(" ") || "not named by the browser";
  return info.isFallbackAdapter ? `${name} (software on the processor)` : name;
}

async function measureWorkers(count, module, tell) {
  tell({ now: `WebAssembly with ${count} worker${count > 1 ? "s" : ""}` });
  const workers = Array.from({ length: count }, () => new Worker(new URL("worker.mjs", import.meta.url), { type: "module" }));
  try {
    await Promise.all(workers.map((w) => ask(w, { module })));
    let results;
    const run = async () => { results = await simulate(workers); };
    await run();
    return { time: await medianTime(run), results };
  } finally {
    for (const w of workers) w.terminate();
  }
}

function ask(worker, message) {
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => (data.error ? reject(new Error(data.error)) : resolve(data));
    worker.onerror = (e) => reject(new Error(e.message || "a worker did not start"));
    worker.postMessage(message);
  });
}

// All subjects, in parts: a worker that is done takes the next one, because the
// cores of a phone differ in speed.
async function simulate(workers) {
  const n = INPUTS.times.length, size = Math.ceil(ITEMS / (8 * workers.length));
  const all = { curve: new Float64Array(ITEMS * n), auc: new Float64Array(ITEMS), top: new Float64Array(ITEMS) };
  let next = 0;
  await Promise.all(workers.map(async (worker) => {
    await ask(worker, { inputs: INPUTS });
    while (next < ITEMS) {
      const from = next;
      next = Math.min(ITEMS, from + size);
      const part = await ask(worker, { from, to: next });
      all.curve.set(part.curve, from * n);
      all.auc.set(part.auc, from);
      all.top.set(part.top, from);
    }
  }));
  return all;
}

async function timeOf(f) {
  const start = performance.now();
  await f();
  return performance.now() - start;
}

// The median of at least 3 runs, and of more until a second has passed.
async function medianTime(f) {
  const times = [], start = performance.now();
  while (times.length < 3 || performance.now() - start < 1000) times.push(await timeOf(f));
  return times.sort((a, b) => a - b)[times.length >> 1];
}

// Relative to the WebAssembly, which computes in 64 bits, over all numbers.
function largestDifference(shader, wasm) {
  let worst = 0;
  for (const name of ["curve", "auc", "top"])
    wasm[name].forEach((y, k) => {
      const x = shader[name][k];
      if (x !== y) worst = Math.max(worst, Math.abs(x - y) / Math.abs(y));
    });
  return worst;
}
