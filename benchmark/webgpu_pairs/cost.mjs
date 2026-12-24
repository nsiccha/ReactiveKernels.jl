// Cost and accuracy of pairs of 32-bit numbers: the inner sum of the two-compartment model.
const ITEMS = 4000, T = 481, D = 7, f = Math.fround;
const HEAD = (hide) => `
struct U { items: i32, a: i32, b: i32, c: i32 };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> r: array<f32>;
fn k(a: f32) -> f32 { return ${hide ? "bitcast<f32>(bitcast<u32>(a) ^ (bitcast<u32>(u.items) >> 31u))" : "a"}; }
fn quick(a: f32, b: f32) -> vec2<f32> { let s = k(a + b); return vec2(s, b - k(s - a)); }
fn two(a: f32, b: f32) -> vec2<f32> { let s = k(a + b); let v = k(s - a); return vec2(s, (a - k(s - v)) + (b - v)); }
fn high(a: f32) -> f32 { return bitcast<f32>(bitcast<u32>(a) & 0xfffff000u); }
fn times(a: f32, b: f32) -> vec2<f32> { let p = k(a * b); let ah = high(a); let al = a - ah; let bh = high(b); let bl = b - bh;
  return vec2(p, k(k(k(ah * bh) - p) + k(ah * bl)) + k(al * bh) + al * bl); }
fn add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { let s = two(a.x, b.x); let t = two(a.y, b.y); let q = quick(s.x, s.y + t.x); return quick(q.x, q.y + t.y); }
fn mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { let p = times(a.x, b.x); return quick(p.x, p.y + (a.x * b.y + a.y * b.x)); }
fn sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return add(a, -b); }
fn div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { let q = a.x / b.x; let e = sub(a, mul(b, vec2(q, 0.0))); let q2 = e.x / b.x; let e2 = sub(e, mul(b, vec2(q2, 0.0))); let q3 = e2.x / b.x; return add(quick(q, q2), vec2(q3, 0.0)); }
// expm1 of a sixteenth of what is left after powers of 2, doubled four times.
fn em1(y: vec2<f32>) -> vec3<f32> {
  let n = round(y.x * 1.442695f);
  var r = sub(y, mul(vec2(n, 0.0), vec2(0.693147182464599609375f, -1.904654299957767e-9f)));
  r = r * 0.0625;
  let tail = r.x * (0.008333333767950535f + r.x * (0.0013888889225199819f + r.x * 1.98412701138295233249664306640625e-4f));
  var p = add(vec2(0.0416666679084300994873046875f, -1.24176279e-9f), vec2(tail, 0.0));
  p = add(vec2(0.16666667163372039794921875f, -4.96705388e-9f), mul(p, r));
  p = add(vec2(0.5, 0.0), mul(p, r));
  p = add(r, mul(mul(r, r), p));
  for (var j = 0; j < 4; j++) { p = add(p * 2.0, mul(p, p)); }
  return vec3(p, n);
}
fn expd(y: vec2<f32>) -> vec2<f32> { let e = em1(y); let s = add(vec2(1.0, 0.0), e.xy); let h = bitcast<f32>((i32(max(e.z, -126.0)) + 127) << 23u); return select(s * h, vec2(0.0), e.z < -125.0); }
fn expm1d(y: vec2<f32>) -> vec2<f32> { let e = em1(y); let h = bitcast<f32>((i32(max(e.z, -126.0)) + 127) << 23u); if (e.z < -60.0) { return vec2(-1.0, 0.0); } return add(e.xy * h, vec2(h - 1.0, 0.0)); }
fn phid(y: vec2<f32>) -> vec2<f32> { if (y.x == 0.0) { return vec2(1.0, 0.0); } return div(-expm1d(-y), y); }
fn em1f(y: f32) -> f32 { if (abs(y) >= 0.5) { return exp(y) - 1.0; } return y * (1.0 + y * (0.5 + y * (0.16666667f + y * (0.041666668f + y * (0.008333334f + y * (0.0013888889f + y * (0.0001984127f + y * 2.4801588e-5f))))))); }
fn phif(y: f32) -> f32 { if (y == 0.0) { return 1.0; } return -em1f(-y) / y; }
`;
const PAIR = `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x; if (i >= u32(u.items)) { return; }
  let fast = x[4u * i]; let slow = x[4u * i + 1u]; let ka = x[4u * i + 2u]; let share = x[4u * i + 3u]; let rest = sub(vec2(1.0, 0.0), share);
  var a = sub(ka, fast); if (a.x < 0.0) { a = -a; } var b = sub(ka, slow); if (b.x < 0.0) { b = -b; }
  var m = ka; if (sub(fast, ka).x < 0.0) { m = fast; } var l = ka; if (sub(slow, ka).x < 0.0) { l = slow; }
  for (var t = 0u; t < ${T}u; t++) { let time = x[4u * u32(u.items) + t]; var sum = vec2<f32>(0.0);
    for (var d = 0u; d < ${D}u; d++) { let s = sub(time, vec2(f32(24u * d), 0.0)); if (s.x <= 0.0) { continue; }
      sum = add(sum, add(mul(mul(mul(share, expd(-mul(m, s))), s), phid(mul(a, s))), mul(mul(mul(rest, expd(-mul(l, s))), s), phid(mul(b, s))))); }
    r[i * ${T}u + t] = sum.x; } }`;
const SINGLE = `@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x; if (i >= u32(u.items)) { return; }
  let fast = x[4u * i].x; let slow = x[4u * i + 1u].x; let ka = x[4u * i + 2u].x; let share = x[4u * i + 3u].x;
  let a = abs(ka - fast); let b = abs(ka - slow); let m = min(ka, fast); let l = min(ka, slow);
  for (var t = 0u; t < ${T}u; t++) { let time = x[4u * u32(u.items) + t].x; var sum = 0.0f;
    for (var d = 0u; d < ${D}u; d++) { let s = max(time - f32(24u * d), 0.0); if (s <= 0.0) { continue; }
      sum += share * exp(-m * s) * s * phif(a * s) + (1.0 - share) * exp(-l * s) * s * phif(b * s); }
    r[i * ${T}u + t] = sum; } }`;
export default async function () {
  const adapter = await navigator.gpu.requestAdapter(), device = await adapter.requestDevice();
  const P = [], phi = (y) => y === 0 ? 1 : -Math.expm1(-y) / y;
  for (let i = 0; i < ITEMS; i++) { const fast = 0.6 + 0.3 * i / ITEMS, slow = 0.05 + 0.02 * i / ITEMS, ka = i % 3 === 0 ? fast * (1 + 1e-6) : i % 3 === 1 ? slow * (1 - 1e-5) : 0.3 + i / ITEMS, share = 0.7 + 0.1 * i / ITEMS; P.push(fast, slow, ka, share); }
  for (let t = 0; t < T; t++) P.push(t * 0.4);
  const x = new Float32Array(2 * P.length); P.forEach((v, j) => { x[2 * j] = f(v); x[2 * j + 1] = f(v - f(v)); });
  const S = GPUBufferUsage, bytes = 4 * ITEMS * T, buf = (size, usage) => device.createBuffer({ size, usage });
  const u = buf(16, S.UNIFORM | S.COPY_DST), bx = buf(x.byteLength, S.STORAGE | S.COPY_DST), br = buf(bytes, S.STORAGE | S.COPY_SRC), mr = buf(bytes, S.MAP_READ | S.COPY_DST);
  device.queue.writeBuffer(u, 0, new Int32Array([ITEMS, 0, 0, 0])); device.queue.writeBuffer(bx, 0, x);
  const out = [`${adapter.info.vendor}/${adapter.info.architecture}`];
  for (const [name, code] of [["32 bits", HEAD(true) + SINGLE], ["pairs, hidden", HEAD(true) + PAIR], ["pairs, plain", HEAD(false) + PAIR]]) {
    const c0 = performance.now(), pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } }), built = performance.now() - c0;
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [u, bx, br].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const go = async (read) => { const e = device.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(pipeline); p.setBindGroup(0, group); p.dispatchWorkgroups(Math.ceil(ITEMS / 64)); p.end(); if (read) e.copyBufferToBuffer(br, 0, mr, 0, bytes); device.queue.submit([e.finish()]); if (!read) return device.queue.onSubmittedWorkDone(); await mr.mapAsync(GPUMapMode.READ); const y = new Float32Array(mr.getMappedRange().slice(0)); mr.unmap(); return y; };
    await go(false); const ms = [], all = []; const runs = adapter.info.vendor === "nvidia" ? 15 : 1;
    for (let j = 0; j < runs; j++) { let s = performance.now(); await go(false); ms.push(performance.now() - s); s = performance.now(); await go(true); all.push(performance.now() - s); }
    const y = await go(true); let worst = 0; const errs = [];
    for (let i = 0; i < ITEMS; i += 13) { const [fast, slow, ka, share] = P.slice(4 * i, 4 * i + 4); for (let t = 1; t < T; t++) { let sum = 0; for (let d = 0; d < D; d++) { const s = Math.max(P[4 * ITEMS + t] - 24 * d, 0); sum += share * Math.exp(-Math.min(ka, fast) * s) * s * phi(Math.abs(ka - fast) * s) + (1 - share) * Math.exp(-Math.min(ka, slow) * s) * s * phi(Math.abs(ka - slow) * s); } errs.push(Math.abs(y[i * T + t] - sum) / sum); } }
    errs.sort((a, b) => a - b); const mid = (v) => v.sort((a, b) => a - b)[v.length >> 1].toFixed(2);
    out.push(`${name}: compute ${mid(ms)} ms, with reading back ${mid(all)} ms, built in ${built.toFixed(0)} ms, error worst ${errs.at(-1).toExponential(1)} median ${errs[errs.length >> 1].toExponential(1)}`);
  }
  return out.join("\n");
}
