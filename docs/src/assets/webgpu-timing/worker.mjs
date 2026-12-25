// Simulates subjects in the generated WebAssembly, on a thread of its own.
import { bind } from "./bindings.mjs";
let kernel, given;

function simulate({ from, to }) {
  const { times, dose } = given, n = times.length, count = to - from;
  const curve = new Float64Array(count * n), auc = new Float64Array(count), top = new Float64Array(count);
  for (let k = 0; k < count; k++) {
    const i = from + k;
    const subject = kernel.subject({ cl: given.cl[i], v1: given.v1[i], q: given.q[i], v2: given.v2[i], ka: given.ka[i],
      dose, given: given.given, times });
    curve.set(subject.curve, k * n);
    auc[k] = subject.auc;
    top[k] = subject.top;
  }
  return { from, curve, auc, top };
}

onmessageerror = () => postMessage({ error: "a worker could not read its message" });
onmessage = async ({ data }) => {
  try {
    if (data.module) kernel = bind((await WebAssembly.instantiate(data.module, {})).exports);
    if (data.inputs) given = data.inputs;
    if (data.to === undefined) return postMessage({});
    const part = simulate(data);
    postMessage(part, [part.curve.buffer, part.auc.buffer, part.top.buffer]);
  } catch (e) {
    postMessage({ error: String(e?.message ?? e) });
  }
};
