# Runs a `WGSLSource` in headless Chrome, on its software WebGPU device.
const RK_WGSL_CHROME = something(Sys.which("google-chrome"), Sys.which("chromium"), Sys.which("chromium-browser"), "")
const RK_WGSL_PYTHON = something(Sys.which("python3"), "")

rk_wgsl_literal(x::Bool) = x ? "1" : "0"
rk_wgsl_literal(x::Real) = isnan(x) ? "NaN" : isinf(x) ? (x > 0 ? "Infinity" : "-Infinity") : string(x)
rk_wgsl_literal(x::Union{AbstractArray,Tuple}) = string("[", join(map(rk_wgsl_literal, x isa Tuple ? collect(Any, x) : vec(x)), ","), "]")
rk_wgsl_literal(x::NamedTuple) = string("{", join((string(repr(string(k)), ":", rk_wgsl_literal(v)) for (k, v) in pairs(x)), ","), "}")

# What `script`, the body of a function of `module.mjs`'s `prepare` and a
# WebGPU `device`, returns. `nothing` where no Chrome gives a device.
function rk_wgsl_script(source, script; files = ())
    dir = mktempdir()
    foreach(((name, text),) -> write(joinpath(dir, name), text), files)
    write(joinpath(dir, "module.mjs"), string(source))
    write(joinpath(dir, "run.mjs"), """
        import { prepare } from "./module.mjs";
        export default async function () {
          const adapter = await navigator.gpu?.requestAdapter();
          if (!adapter) return "no device";
          const device = await adapter.requestDevice();
          $script
        }""")
    answer = readchomp(`$RK_WGSL_PYTHON $(joinpath(@__DIR__, "wgsl_chrome.py")) $RK_WGSL_CHROME $(joinpath(dir, "run.mjs")) 300`)
    startswith(answer, "ERROR") && error(answer)
    answer
end
const RK_WGSL_AVAILABLE = Ref{Union{Nothing,Bool}}(nothing)
function rk_wgsl_available(source)
    RK_WGSL_AVAILABLE[] === nothing || return RK_WGSL_AVAILABLE[]
    RK_WGSL_AVAILABLE[] = !isempty(RK_WGSL_CHROME) && !isempty(RK_WGSL_PYTHON) &&
        rk_wgsl_script(source, "return \"yes\";") == "yes"
end

# The results of `items` items by name, nested ones as `"r.a"`, and `"failures"`.
function rk_wgsl_evaluate(source, inputs::NamedTuple, items; sizes = "{}", device = "device")
    text = rk_wgsl_script(source, """
        const runner = await prepare($device);
        const r = await runner.run({ items: $items, inputs: $(rk_wgsl_literal(inputs)), sizes: $sizes });
        const lines = [], walk = (x, key) => ArrayBuffer.isView(x) ? lines.push(key + " " + x.join(" ")) :
          Object.entries(x).forEach(([k, v]) => walk(v, key ? key + "." + k : k));
        walk(r, "");
        return lines.join("\\n");""")
    Dict(map(split(text, '\n')) do line
        key, numbers... = split(line, ' '; keepempty = false)
        String(key) => parse.(Float64, numbers)
    end)
end
