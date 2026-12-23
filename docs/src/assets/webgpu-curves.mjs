import { prepare } from "./concentration.mjs";

// The curves of as many subjects as `ka` and `ke` have numbers.
export async function curves(ka, ke, times) {
  const adapter = await navigator.gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const runner = await prepare(device);
  return runner.run({ items: ka.length, inputs: { ka, ke, v: 10, times } });
}
