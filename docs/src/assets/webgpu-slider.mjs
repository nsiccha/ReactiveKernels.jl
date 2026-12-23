import { prepare } from "./concentration.mjs";

// Draws the highest concentration of every subject whenever the slider for the volume moves.
export async function follow(slider, draw, ka, ke, times) {
  const adapter = await navigator.gpu.requestAdapter();
  const runner = await prepare(await adapter.requestDevice());
  runner.keep({ ka, ke, times });
  let newest = new AbortController();
  const show = async () => {
    newest.abort();
    newest = new AbortController();
    try {
      const { top } = await runner.run({ items: ka.length, inputs: { v: slider.valueAsNumber }, results: ["top"], signal: newest.signal });
      draw(top);
    } catch (error) {
      if (error.name !== "AbortError") throw error;
    }
  };
  slider.addEventListener("input", show);
  await show();
}
