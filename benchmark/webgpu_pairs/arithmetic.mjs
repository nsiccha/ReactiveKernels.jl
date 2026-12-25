// What the device's arithmetic does: exp, exp2, log, pow against 64 bits, and two-sum in several spellings.
const N = 4096;
const CODE = `
struct U { zero: u32, one: f32 };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> r: array<f32>;
fn hide(a: f32) -> f32 { return bitcast<f32>(bitcast<u32>(a) ^ u.zero); }
fn sum_plain(a: f32, b: f32) -> f32 { let s = a + b; let bb = s - a; return (a - (s - bb)) + (b - bb); }
fn sum_hidden(a: f32, b: f32) -> f32 { let s = hide(a + b); let bb = hide(s - a); return (a - hide(s - bb)) + (b - bb); }
fn high(a: f32) -> f32 { return bitcast<f32>(bitcast<u32>(a) & 0xfffff000u); }
fn prod_plain(a: f32, b: f32) -> f32 { let p = a * b; let ah = high(a); let al = a - ah; let bh = high(b); let bl = b - bh; return ((ah * bh - p) + ah * bl + al * bh) + al * bl; }
fn prod_hidden(a: f32, b: f32) -> f32 { let p = hide(a * b); let ah = high(a); let al = a - ah; let bh = high(b); let bl = b - bh; return hide(hide(hide(ah * bh) - p) + hide(ah * bl)) + hide(al * bh) + al * bl; }
fn prod_fma(a: f32, b: f32) -> f32 { let p = a * b; return fma(a, b, -p); }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x; let a = x[2u * i]; let b = x[2u * i + 1u]; let k = 12u * i;
  r[k] = exp(a); r[k + 1u] = exp2(a); r[k + 2u] = log(abs(a)); r[k + 3u] = pow(abs(a), b);
  r[k + 4u] = sum_plain(a, b); r[k + 5u] = sum_hidden(a, b);
  r[k + 6u] = prod_plain(a, b); r[k + 7u] = prod_hidden(a, b); r[k + 8u] = prod_fma(a, b);
  r[k + 9u] = a / b; r[k + 10u] = sqrt(abs(a)); r[k + 11u] = exp(-86.0 - 0.005 * f32(i));
}`;
const f = Math.fround, ulp = (y) => 2 ** (Math.floor(Math.log2(Math.abs(y))) - 23);
export default async function () {
  const adapter = await navigator.gpu.requestAdapter(), device = await adapter.requestDevice();
  const x = new Float32Array(2 * N); let seed = 1; const rnd = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
  for (let i = 0; i < N; i++) { x[2 * i] = (rnd() * 2 - 1) * (i % 2 ? 80 : 2); x[2 * i + 1] = (rnd() * 2 - 1) * (i % 3 ? 5 : 1e-3); }
  const buf = (n, usage) => device.createBuffer({ size: n, usage }), S = GPUBufferUsage;
  const u = buf(16, S.UNIFORM | S.COPY_DST), bx = buf(x.byteLength, S.STORAGE | S.COPY_DST), br = buf(48 * N, S.STORAGE | S.COPY_SRC), m = buf(48 * N, S.MAP_READ | S.COPY_DST);
  const w = new DataView(new ArrayBuffer(16)); w.setFloat32(4, 1, true); device.queue.writeBuffer(u, 0, w.buffer); device.queue.writeBuffer(bx, 0, x);
  const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code: CODE }), entryPoint: "main" } });
  const e = device.createCommandEncoder(), p = e.beginComputePass(); p.setPipeline(pipeline);
  p.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [u, bx, br].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
  p.dispatchWorkgroups(N / 64); p.end(); e.copyBufferToBuffer(br, 0, m, 0, 48 * N); device.queue.submit([e.finish()]); await m.mapAsync(GPUMapMode.READ);
  const r = new Float32Array(m.getMappedRange()), out = [`${adapter.info.vendor}/${adapter.info.architecture}/${adapter.info.description}`];
  const L2E = f(1.4426950408889634);
  const names = ["exp", "exp2", "log", "pow", "sum_plain", "sum_hidden", "prod_plain", "prod_hidden", "prod_fma", "div", "sqrt"];
  const exact = (k, a, b) => [Math.exp(a), 2 ** a, Math.log(Math.abs(a)), Math.abs(a) ** b, a + b - f(a + b), a + b - f(a + b), a * b - f(a * b), a * b - f(a * b), a * b - f(a * b), a / b, Math.sqrt(Math.abs(a))][k];
  names.forEach((name, k) => {
    let worst = 0, at, wrong = 0, spec = 0, model = 0, modelOff = 0;
    for (let i = 0; i < N; i++) {
      const a = x[2 * i], b = x[2 * i + 1], y = r[12 * i + k], z = exact(k, a, b);
      if (k >= 4 && k <= 8) { if (y !== f(z)) wrong++; continue; }
      const d = Math.abs(y - z) / ulp(z); if (d > worst) { worst = d; at = [a, b]; }
      if (k === 0) { spec = Math.max(spec, d / (3 + 2 * Math.abs(a))); const q = f(2 ** f(a * L2E)); modelOff = Math.max(modelOff, Math.abs(q - y) / ulp(z)); model = Math.max(model, Math.abs(q - z) / ulp(z)); }
      if (k === 3) { const q = f(2 ** f(b * f(Math.log2(Math.abs(a))))); modelOff = Math.max(modelOff, Math.abs(q - y) / ulp(z)); model = Math.max(model, Math.abs(q - z) / ulp(z)); }
    }
    out.push(k >= 4 && k <= 8 ? `${name}: ${wrong} of ${N} corrections wrong` : `${name}: worst ${worst.toFixed(1)} last places at ${at.map((v) => v.toPrecision(4))}` + (model ? `; exp2 form off by ${model.toFixed(1)}, device against that form ${modelOff.toFixed(1)}` : ""));
  });
  let last = 0; for (let i = 0; i < N; i++) if (r[12 * i + 11] !== 0) last = Math.min(last, -86 - 0.005 * i);
  out.push(`exp is 0 below ${last.toFixed(2)} (numbers below 1.18e-38 begin at -87.34)`);
  return out.join("\n");
}
