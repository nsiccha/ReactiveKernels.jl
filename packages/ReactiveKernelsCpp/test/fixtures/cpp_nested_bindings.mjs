import assert from 'node:assert/strict';
import { bind } from './nested.mjs';

// A wasm32 ABI consumer, with memory growth on every allocation. Reading the
// descriptors independently exercises recursive packing and detached views.
const memory = new WebAssembly.Memory({ initial: 1 });
let next = 8;
const live = new Set();
const ex = {
  memory,
  rk_wasm_alloc(bytes) {
    memory.grow(1);
    const ptr = next;
    next += Math.ceil(bytes / 8) * 8;
    live.add(ptr);
    return ptr;
  },
  rk_wasm_free(ptr) { assert(live.delete(ptr)); },
  nested_score(input, output) {
    const m = new DataView(memory.buffer);
    const q = m.getUint32(input, true);
    const rows = m.getUint32(input + 16, true);
    const n = Number(m.getBigInt64(input + 24, true));
    let value = 0;
    if (m.getUint8(input + 32)) {
      for (let i = 0; i < n; ++i) {
        const row = m.getUint32(rows + 16 * i, true);
        const length = Number(m.getBigInt64(rows + 16 * i + 8, true));
        for (let j = 0; j < length; ++j) {
          const index = Number(m.getBigInt64(row + 8 * j, true));
          value += m.getFloat64(q + 8 * (index - 1), true) ** 2;
        }
      }
    }
    m.setFloat64(output, value, true);
    return 0;
  },
};
const { nested_score: score } = bind(ex);
const q = [0.2, -0.5, 1.1];
const rows = [[1, 3], [], [2, 1]];
const saved = structuredClone(rows);
assert(Math.abs(score({ q, rows, enabled: true }) - 1.54) < 1e-14);
assert.equal(score({ q, rows: [], enabled: true }), 0);
assert.equal(score({ q: [], rows: [[]], enabled: true }), 0);
assert.equal(score({ q, rows: [[100]], enabled: false }), 0);
assert.deepEqual(rows, saved);
assert.throws(() => score({ q, rows: [['wrong']], enabled: true }));
assert.equal(live.size, 0);
console.log('nested binding checks passed');
