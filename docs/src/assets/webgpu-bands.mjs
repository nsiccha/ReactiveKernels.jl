import { prepare } from "./concentration.mjs";
import { prepare as prepareBands } from "./bands.mjs";

// Three percentiles of the subjects' concentrations, at every time.
export async function bands(ka, ke, times) {
  const adapter = await navigator.gpu.requestAdapter();
  // As much room for the curves as this device has.
  const { maxBufferSize, maxStorageBufferBindingSize } = adapter.limits;
  const device = await adapter.requestDevice({ requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } });
  const first = await prepare(device), second = await prepareBands(device);

  const { curve } = await first.run({ items: ka.length, inputs: { ka, ke, v: 10, times }, results: [], leave: ["curve"] });
  const { band } = await second.run({
    items: times.length,
    inputs: { curves: curve, k: times.map((_, i) => i + 1) },
    sizes: { curves: [times.length, ka.length], band: [3] },
  });
  curve.destroy();
  return band;
}
