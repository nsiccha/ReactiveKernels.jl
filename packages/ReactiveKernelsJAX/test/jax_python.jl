# Evaluate a `jax_source` module in Python from a test. `RK_JAX_PYTHON` names
# a Python interpreter with `jax` installed; without it the parity checks do not
# run, which each file that includes this one reports as skipped (`@test_skip`),
# and the emission checks still run.
#
#     python -m venv jaxenv && jaxenv/bin/pip install "jax[cpu]"
#     RK_JAX_PYTHON=$PWD/jaxenv/bin/python julia --project=packages packages/ReactiveKernelsJAX/test/test_jax_source.jl

import ReactiveKernelsJAX

# The variable is a path or a command name on `PATH` (`kb-jax-python`), which
# is resolved to its path: a name that resolves to no file skips the checks.
const RK_JAX_PYTHON = let python = get(ENV, "RK_JAX_PYTHON", "")
    isempty(python) ? python : something(Sys.which(python), python)
end
rk_jax_available() = !isempty(RK_JAX_PYTHON) && isfile(RK_JAX_PYTHON)
rk_jax_available() || @test_skip "the JAX checks of this file need RK_JAX_PYTHON"

# Whether Python ends without an error, for `@test`. The log shows what it prints.
# (`success` of a command alone discards the error message.)
rk_jax_passes(arguments::Cmd) =
    success(pipeline(`$RK_JAX_PYTHON $arguments`; stdout = stdout, stderr = stderr))

# Grouped data exports add two layout entry points after the requested functions.
function rk_jax_prepared_names(entries...)
    names = ["prepare_data", entries...]
    if get(task_local_storage(), :reactivekernels_jax_plate_layout_default, :padded) === :groups
        append!(names, ["prepare_plate_layout", "select_plate_layout"])
    end
    push!(names, "bind_gradient")
end

# A ragged input (one vector per group) crosses as its padded array and
# lengths, as the module's `pad_ragged` builds them. An empty row is zeros of
# the column's element type, so an integer index column stays integer.
function rk_jax_pad(x::AbstractVector{<:AbstractVector})
    lengths = length.(x)
    width = max(1, maximum(lengths; init = 0))
    E = eltype(eltype(x))
    E[isempty(r) ? zero(E) : r[min(i, length(r))] for r in x, i in 1:width], lengths
end
rk_jax_inputs(args) = Any[a for x in args
    for a in (x isa AbstractVector{<:AbstractVector} ? rk_jax_pad(x) : (x,))]

_rk_py(x::Bool) = x ? "True" : "False"
_rk_py(x::Integer) = string(x)
_rk_py(x::AbstractFloat) = isnan(x) ? "float('nan')" :
    isinf(x) ? (x > 0 ? "float('inf')" : "float('-inf')") : repr(Float64(x))
_rk_py(x::AbstractString) = repr(String(x))
_rk_py(::Missing) = "None"
# Any other value (a categorical level) crosses as its label.
_rk_py(x) = repr(string(x))
_rk_py(x::AbstractArray) = ndims(x) == 1 ? "[" * join(map(_rk_py, x), ", ") * "]" :
    "[" * join((_rk_py(selectdim(x, 1, i)) for i in axes(x, 1)), ", ") * "]"
# A `Float32` crosses as float32, as a caller of a module whose authored
# formals declare `Float32` passes it: the module checks the declared dtype
# (RK 0.1.443), as Julia refuses a `Float64` there.
_rk_py_input(x::Float32) = "np.float32(" * _rk_py(x) * ")"
_rk_py_input(x::AbstractArray{<:Number}) = "np.asarray(" * _rk_py(x) * ", dtype=" *
    (eltype(x) <: Bool ? "bool" : eltype(x) <: Unsigned ? "np." * lowercase(string(eltype(x))) :
     eltype(x) <: Integer ? "np.int64" :
     eltype(x) === Float32 ? "np.float32" : "np.float64") * ")" *
    # An empty array of rank two or more (no ragged rows, padded to width 1)
    # prints as `[]`; it keeps its shape.
    (isempty(x) && ndims(x) > 1 ? ".reshape(" * _rk_py(collect(size(x))) * ")" : "")
# A raw ragged input (for `prepare_data`) is a list of arrays.
_rk_py_input(x::AbstractVector{<:AbstractArray{<:Number}}) =
    "[" * join(map(_rk_py_input, x), ", ") * "]"
# A named tuple (the value of a definition `prepare_data` takes as an input,
# `UNTRANSLATED`) is a dict by field name.
_rk_py_input(x::NamedTuple) =
    "{" * join((repr(String(k)) * ": " * _rk_py_input(v) for (k, v) in pairs(x)), ", ") * "}"
_rk_py_input(x::Tuple) = "(" * join(map(_rk_py_input, x), ", ") * (length(x) == 1 ? ",)" : ")")
_rk_py_input(rows::AbstractVector{<:Union{Tuple,NamedTuple}}) = "[" * join(map(_rk_py_input, rows), ", ") * "]"
_rk_py_input(x) = _rk_py(x)

# The args file of a call through `prepare_data`: `ARGS`, and `NAMES`, the
# names `prepare_data` takes its inputs by, which `raw_data` pairs with the
# raw values (in that order) for the documented call `prepare_data(**raw)`.
# `globals` are the values of Julia's globals, by name.
function _rk_jax_args(inputs, src::Union{Nothing,JAXSource} = nothing; globals::NamedTuple = (;))
    text = "ARGS = [" * join(map(_rk_py_input, inputs), ", ") * "]\nGLOBALS = " * _rk_py_input(globals) * "\n"
    src === nothing && return text
    names = first.(only(f for f in src.functions if f.name == "prepare_data").inputs)
    names = filter(n -> !(Symbol(n) in keys(globals)), names)
    text * "NAMES = [" * join(repr.(String.(names)), ", ") * "]\n" * raw"""
def raw_data(values):
    if len(values) != len(NAMES):
        raise ValueError("%d raw values for prepare_data's %d inputs %s" % (len(values), len(NAMES), NAMES))
    return dict(zip(NAMES, values))
"""
end

const _RK_JAX_FORCED_LAYOUT = raw"""
import os
def _rk_forced_layout(module, prepared):
    # `RK_JAX_PLATE_GROUPS=<n>`: run a module emitted with plate layouts in
    # grouped plates, to compare every such test with its native values.
    groups = os.environ.get("RK_JAX_PLATE_GROUPS")
    if groups and hasattr(module, "GROUPED_PLATES"):
        return module.prepare_plate_layout(prepared, abs(int(groups)), int(groups) < 0)
    walk = os.environ.get("RK_JAX_SUBJECT_WALK")
    if walk and hasattr(module, "SUBJECT_SCAN_SCHEDULES"):
        return module.prepare_plate_layout(prepared, subject_walk=walk)
    return prepared
"""

const _RK_JAX_DRIVER_PRELUDE = _RK_JAX_FORCED_LAYOUT * raw"""
import importlib.util, json, math, sys
import numpy as np
def jl(x):
    if isinstance(x, dict):
        return "Dict(" + ", ".join(repr(k).replace("'", '"') + " => " + jl(v) for k, v in x.items()) + ")"
    if isinstance(x, (tuple, list)):
        return "Any[" + ", ".join(jl(v) for v in x) + "]"
    x = np.asarray(x)
    # Keep full-width indices exact, including the type of an empty vector.
    if x.ndim == 1 and x.dtype == np.int64:
        return "Int64[" + ", ".join(jl(v) for v in x) + "]"
    if x.ndim > 0:
        return "Any[" + ", ".join(jl(v) for v in x) + "]"
    v = x.item()
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return "NaN" if math.isnan(v) else ("Inf" if v == math.inf else ("-Inf" if v == -math.inf else repr(v)))
    return repr(v)
"""
const _RK_JAX_DRIVER = _RK_JAX_DRIVER_PRELUDE * raw"""
spec = importlib.util.spec_from_file_location("rk_module", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
import jax
exec(open(sys.argv[2]).read())
f = getattr(module, sys.argv[3])
first, rest = ARGS[0], ARGS[1:]
# `eager`: call the functions as they are, NumPy arguments and all, not jitted.
jit = (lambda g: g) if sys.argv[6] == "eager" else jax.jit
if sys.argv[5] in ("prepare", "arguments"):
    prepared = module.prepare_data(**raw_data(rest))
    prepared = _rk_forced_layout(module, prepared)
    call = lambda u: f(u, **prepared)
else:
    call = lambda u: f(u, *rest)
if sys.argv[5] == "arguments":
    # The prepared data traced as arguments, not closed over.
    value = jit(f)(first, **prepared)
    derivative_function, derivative_kwargs = f, prepared
else:
    value = jit(call)(first)
    derivative_function, derivative_kwargs = call, {}

out = "(value = " + jl(value)
if sys.argv[4] == "grad":
    out += ", grad = " + jl(jit(jax.grad(derivative_function))(first, **derivative_kwargs))
elif sys.argv[4] == "joint":
    # Value and gradient from one jax.value_and_grad, as a sampler takes them.
    joint_value, joint_grad = jit(jax.value_and_grad(derivative_function))(first, **derivative_kwargs)
    out += ", joint_value = " + jl(joint_value) + ", grad = " + jl(joint_grad)
print(out + ",)")
"""

"""
    rk_jax_evaluate(src, name, args; grad = false, prepare = false, jit = true) -> (; value, grad)

Call function `name` of the emitted module `src` on `args`, jitted over its
first argument with the others closed over, as a sampler calls it; with
`grad = true` also return `jax.grad` with respect to the first argument, and
with `grad = :joint` also `joint_value` and `grad` from one
`jax.value_and_grad`, as a sampler evaluates both. With `jit = false` the
functions are called as they are, not jitted, on the NumPy arguments.
With `prepare = true` the other arguments are the raw data, which the
module's `prepare_data` turns into the function's inputs; `prepare =
:arguments` also passes those to the jitted function as traced arguments.
"""
function rk_jax_evaluate(src::JAXSource, name, args; grad::Union{Bool,Symbol} = false,
                         prepare = false, jit::Bool = true)
    grad isa Symbol && grad !== :joint && throw(ArgumentError("grad is a Bool or :joint"))
    mode = grad === :joint ? "joint" : grad ? "grad" : "value"
    dir = mktempdir()
    module_path = joinpath(dir, "rk_module.py")
    write(module_path, src)
    args_path = joinpath(dir, "args.py")
    inputs = prepare === false ? rk_jax_inputs(args) : Any[args...]
    write(args_path, _rk_jax_args(inputs, prepare === false ? nothing : src))
    driver = joinpath(dir, "driver.py")
    write(driver, _RK_JAX_DRIVER)
    errors = joinpath(dir, "stderr.txt")
    cmd = `$RK_JAX_PYTHON $driver $module_path $args_path $(String(name)) $mode $(prepare === :arguments ? "arguments" : prepare === false ? "plain" : "prepare") $(jit ? "jit" : "eager")`
    output = try
        read(pipeline(cmd; stderr = errors), String)
    catch e
        e isa ProcessFailedException || rethrow()
        # The Python traceback names the failing line of the emitted module.
        error("the emitted module failed in Python (module at ", module_path, "):\n",
              join(last(readlines(errors), 12), "\n"))
    end
    _rk_jax_unarray(Base.eval(Module(), Meta.parse(output)))
end
const _RK_JAX_CASES_DRIVER = _RK_JAX_DRIVER_PRELUDE * raw"""
import os, jax, jax.numpy as jnp
def run(path):
    spec = importlib.util.spec_from_file_location("rk_module_" + os.path.basename(path), os.path.join(path, "rk_module.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scope = {"np": np}
    exec(open(os.path.join(path, "args.py")).read(), scope)
    first, rest = scope["ARGS"][0], scope["ARGS"][1:]
    if "NAMES" in scope:
        prepared = _rk_forced_layout(module, module.prepare_data(**scope["raw_data"](rest), **scope["GLOBALS"]))
        call = lambda u: module.kernel(u, **prepared)
    else:
        call = lambda u: module.kernel(u, *rest, **scope["GLOBALS"])
    way = open(os.path.join(path, "way")).read()
    def compiled(f):
        if way == "batched":
            return lambda u: jax.jit(jax.vmap(f))(jnp.stack([jnp.asarray(u)] * 2))[1]
        return f if way == "plain" else jax.jit(f)
    out = "(value = " + jl(compiled(call)(first))
    if os.path.exists(os.path.join(path, "grad")):
        out += ", grad = " + jl(compiled(jax.grad(call))(first))
    return out + ",)"
for path in sys.argv[1:]:
    try:
        print(run(path))
    except Exception as e:
        print("(error = " + json.dumps(" ".join(str(e).split())).replace("$", "\\$") + ",)")
"""

"""
    rk_jax_evaluate_cases(cases) -> Vector of (; value[, grad]) or (; error)

`rk_jax_evaluate` of the function `kernel` of many modules in one Python
process. A case is `(; src, args, grad, prepare)`; one whose module raises
gives the error's text, and the others still run. With `way = "plain"` a case runs
without `jax.jit`, and with `way = "batched"` for two copies of its first argument at once.
`globals = (; SCALE = 2.0)` gives the values of Julia's globals that are no constants.
"""
function rk_jax_evaluate_cases(cases)
    root = mktempdir()
    paths = map(enumerate(cases)) do (k, c)
        dir = mkpath(joinpath(root, "case_" * string(k)))
        write(joinpath(dir, "rk_module.py"), c.src)
        inputs = c.prepare ? Any[c.args...] : rk_jax_inputs(c.args)
        write(joinpath(dir, "args.py"), _rk_jax_args(inputs, c.prepare ? c.src : nothing;
                                                     globals = get(c, :globals, (;))))
        c.grad && write(joinpath(dir, "grad"), "")
        write(joinpath(dir, "way"), get(c, :way, "jit"))
        dir
    end
    driver = joinpath(root, "driver.py")
    write(driver, _RK_JAX_CASES_DRIVER)
    lines = readlines(pipeline(`$RK_JAX_PYTHON $driver $paths`; stderr = joinpath(root, "stderr.txt")))
    length(lines) == length(paths) || error("the driver gave ", length(lines), " results for ", length(paths), " modules")
    [_rk_jax_unarray(Base.eval(Module(), Meta.parse(line))) for line in lines]
end
# Compare each case `(; name, kernel, args, have, data, want, grad)` with Julia, all
# modules in one Python process. `data` go through `prepare_data`; `grad` compares the
# gradient over the first argument with Julia's differences, or is that gradient
# where they do not exist. `types` gives the types of inputs that the kernel leaves open.
# Where Julia throws, the module must raise.
function rk_jax_test_cases(cases)
    rk_jax_available() || return @test_skip "JAX is needed (RK_JAX_PYTHON)"
    source(c) = jax_source(c.kernel; c.have, c.want, types = get(c, :types, nothing), (isempty(c.data) ? (;) : (; c.data))...)
    close_to(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-10, atol = 1e-12)
    differences(f, u::Number) = first(rk_fd_gradient(v -> f(v[1]), [u]))
    differences(f, u) = rk_fd_gradient(f, u)
    # A program that is refused is the failure of its case, not of all of them.
    sources = map(cases) do c
        try
            source(c)
        catch e
            e isa JAXEmissionError || rethrow()
            e
        end
    end
    emitted = findall(s -> !(s isa JAXEmissionError), sources)
    got = Any[(; refused = s) for s in sources]
    got[emitted] = rk_jax_evaluate_cases([(; src = sources[k], cases[k].args, grad = cases[k].grad !== false,
                                           prepare = !isempty(cases[k].data)) for k in emitted])
    @testset "$(c.name)" for (c, g) in zip(cases, got)
        native(u) = prepare(c.kernel; want = c.want, type_stability_level = :rk)(u, c.args[2:end]...)
        expected = try
            native(c.args[1])
        catch e
            e
        end
        if expected isa Exception
            @test haskey(g, :error)
        else
            @test haskey(g, :value) && close_to(g.value, expected)
            c.grad === false && continue
            @test haskey(g, :grad) && (c.grad === true ?
                isapprox(g.grad, differences(native, c.args[1]); rtol = 1e-5, atol = 1e-6) :
                isapprox(g.grad, c.grad; rtol = 1e-12))
        end
    end
end
const _RK_JAX_FLOAT32_DRIVER = _RK_JAX_FORCED_LAYOUT * raw"""
import importlib.util, math, sys
import numpy as np
def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
# The reference (float64) module first: it turns on 64-bit mode, so a float64
# value the float32 module leaks would be float64 in its trace.
reference = load(sys.argv[2], "rk_reference") if sys.argv[2] != "-" else None
module = load(sys.argv[1], "rk_module")
import jax
exec(open(sys.argv[3]).read())
name, prepare = sys.argv[4], sys.argv[5] == "prepare"
def single(x):
    if isinstance(x, np.ndarray) and x.dtype.kind == "f":
        return x.astype(np.float32)
    if isinstance(x, float):
        return np.float32(x)
    return x
def caller(m, cast):
    f = getattr(m, name)
    first, rest = ARGS[0], ARGS[1:]
    if prepare:
        p = m.prepare_data(**raw_data(rest))
        p = _rk_forced_layout(m, p)
        return (single(first) if cast else first), (lambda u: f(u, **p))
    rest = [single(a) for a in rest] if cast else rest
    return (single(first) if cast else first), (lambda u: f(u, *rest))
# A strongly typed float64 value anywhere in a trace, nested jaxprs included.
# A Python literal (`jnp.where(m, x, 0.0)`) is weakly typed: it takes the
# float32 of what it meets, so it is no float64 arithmetic.
def strong_f64(j):
    bad = lambda a: getattr(a, "dtype", None) == np.float64 and not getattr(a, "weak_type", False)
    if any(bad(v.aval) for v in list(j.invars) + list(j.constvars)):
        return True
    for e in j.eqns:
        if any(bad(v.aval) for v in list(e.invars) + list(e.outvars)):
            return True
        for value in e.params.values():
            for x in (value if isinstance(value, (list, tuple)) else [value]):
                sub = getattr(x, "jaxpr", x)
                if hasattr(sub, "eqns") and strong_f64(sub):
                    return True
    return False
u, call = caller(module, True)
f64 = strong_f64(jax.make_jaxpr(call)(u).jaxpr) or strong_f64(jax.make_jaxpr(jax.grad(call))(u).jaxpr)
value, grad = jax.jit(call)(u), jax.jit(jax.grad(call))(u)
def jl(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 0:
        return "Float64[" + ", ".join(jl(v) for v in x.reshape(-1)) + "]"
    v = float(x)
    return "NaN" if math.isnan(v) else ("Inf" if v == math.inf else ("-Inf" if v == -math.inf else repr(v)))
out = "(x64 = %s, f64 = %s, dtype = %r, grad_dtype = %r, value = %s, grad = %s" % (
    "true" if jax.config.read("jax_enable_x64") else "false", "true" if f64 else "false",
    str(value.dtype), str(grad.dtype), jl(value), jl(grad))
if reference is not None:
    u64, call64 = caller(reference, False)
    out += ", reference = %s, reference_grad = %s" % (jl(jax.jit(call64)(u64)), jl(jax.jit(jax.grad(call64))(u64)))
print(out.replace("'", '"') + ")")
"""

"""
    rk_jax_float32(src32, reference, name, args; prepare = false) -> NamedTuple

Call function `name` of the module `src32`, whose floats are float32 (a
`float_type = Float32` module, or one of a `Float32` program), on `args`,
with the float values a caller passes cast to `float32`, and return its value
and `jax.grad` with respect to the first argument, their dtypes, whether
JAX's 64-bit mode was on (`x64`) and whether the traced value or gradient
holds any strongly typed float64 (`f64`; a weakly typed Python literal takes
the float32 of what it meets). With a `reference` module (the `Float64` module of
the same program), it is imported first, which turns 64-bit mode on, and its
value and gradient on the original arguments are returned as `reference` and
`reference_grad`; with `reference = nothing` the float32 module runs alone.
`prepare = true` passes the arguments after the first through `prepare_data`.
"""
function rk_jax_float32(src32::JAXSource, reference, name, args; prepare::Bool = false)
    dir = mktempdir()
    module_path = joinpath(dir, "rk_module.py")
    write(module_path, src32)
    reference_path = "-"
    if reference !== nothing
        reference_path = joinpath(dir, "rk_reference.py")
        write(reference_path, reference)
    end
    args_path = joinpath(dir, "args.py")
    inputs = prepare ? Any[args...] : rk_jax_inputs(args)
    write(args_path, _rk_jax_args(inputs, prepare ? src32 : nothing))
    driver = joinpath(dir, "float32.py")
    write(driver, _RK_JAX_FLOAT32_DRIVER)
    errors = joinpath(dir, "stderr.txt")
    cmd = `$RK_JAX_PYTHON $driver $module_path $reference_path $args_path $(String(name)) $(prepare ? "prepare" : "plain")`
    # Start in 32-bit mode so the test observes which imported module enables x64.
    cmd = addenv(cmd, "JAX_ENABLE_X64" => "0")
    output = try
        read(pipeline(cmd; stderr = errors), String)
    catch e
        e isa ProcessFailedException || rethrow()
        error("the emitted float32 module failed in Python (module at ", module_path, "):\n",
              join(last(readlines(errors), 12), "\n"))
    end
    Base.eval(Module(), Meta.parse(output))
end

const _RK_JAX_LAYOUT_DRIVER = _RK_JAX_FORCED_LAYOUT * raw"""
import importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("rk_module", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
exec(open(sys.argv[2]).read())
prepared = module.prepare_data(**raw_data(ARGS))
prepared = _rk_forced_layout(module, prepared)
params = module.parameters(prepared)
print("(dimension = %d, parameters = Dict(%s))" % (module.dimension(prepared), ", ".join(
    '"%s" => (start = %d, stop = %d, dims = (%s))' % (k, v["start"], v["stop"],
        "".join("%d," % d for d in v["dims"])) for k, v in params.items())))
"""

"""
    rk_jax_layout(src, data) -> (; dimension, parameters)

`dimension(prepared)` and `parameters(prepared)` of an RKPPL module for the
raw `data` (`prepare_data`'s inputs, in order): the length of
`unconstrained` and each parameter's `(start, stop, dims)`.
"""
function rk_jax_layout(src::JAXSource, data)
    dir = mktempdir()
    module_path = joinpath(dir, "rk_module.py")
    write(module_path, src)
    args_path = joinpath(dir, "args.py")
    write(args_path, _rk_jax_args(Any[data...], src))
    driver = joinpath(dir, "layout.py")
    write(driver, _RK_JAX_LAYOUT_DRIVER)
    Base.eval(Module(), Meta.parse(read(`$RK_JAX_PYTHON $driver $module_path $args_path`, String)))
end

_rk_jax_unarray(x::Vector{Int64}) = x
_rk_jax_unarray(x::AbstractVector) = all(v -> v isa Number, x) ? Float64[v for v in x] :
    [_rk_jax_unarray(v) for v in x]
_rk_jax_unarray(x::NamedTuple) = map(_rk_jax_unarray, x)
_rk_jax_unarray(x::Dict) = Dict(k => _rk_jax_unarray(v) for (k, v) in x)
_rk_jax_unarray(x) = x

# Central finite differences of `f` at `u`.
rk_fd_gradient(f, u; h = 1e-6) = [(f(u .+ h .* (1:length(u) .== i)) -
                                   f(u .- h .* (1:length(u) .== i))) / 2h for i in eachindex(u)]

# A Python that parses an emitted module's text: `RK_JAX_PYTHON`, else any
# `python3` (parsing needs no JAX); `nothing` without one.
rk_python_parser() = rk_jax_available() ? RK_JAX_PYTHON : Sys.which("python3")

const _RK_PY_DOCSTRING_DRIVER = raw"""
import ast, sys, warnings
warnings.simplefilter("error")
with open(sys.argv[1], encoding="utf-8") as f:
    tree = ast.parse(f.read())
doc = ast.get_docstring(tree, clean=False)
if doc is None:
    sys.exit("the module has no docstring")
sys.stdout.buffer.write(doc.encode("utf-8"))
"""

"""
    rk_python_docstring(src) -> Union{String,Nothing}

The module docstring of the emitted module `src` as Python reads it, with
every warning an error (an invalid escape sequence among them); `nothing`
without a Python (`rk_python_parser`).
"""
function rk_python_docstring(src)
    py = rk_python_parser()
    py === nothing && return nothing
    mktempdir() do dir
        module_path = joinpath(dir, "module.py")
        write(module_path, string(src))
        driver = joinpath(dir, "docstring.py")
        write(driver, _RK_PY_DOCSTRING_DRIVER)
        read(`$py $driver $module_path`, String)
    end
end

# Python reads `expected` as the module docstring of `src`; a multi-line one
# ends in the newline before its closing quotes. Skipped without a Python.
function rk_test_python_docstring(src, expected)
    doc = rk_python_docstring(src)
    if doc === nothing
        @test_skip false
    else
        @test chomp(doc) == expected
    end
end

# The text of a module with every read of an array that may be empty,
# `(x[i - 1] if len(x) != 0 else jnp.zeros((), dtype=x.dtype))`, as `x[i - 1]`
# (test_jax_empty_axes.jl), for a test of another part of the text.
const _READ_OR_ZERO = r"""(?x)
    \( (?<read> [\w.]+ (?<index> \[ (?: [^\[\]] | (?&index) )* \] )+ )
    [ ]if[ ] (?: len\([^()]*\) | [\w.]+(?&index)? ) [ ]!=[ ]0
    [ ]else[ ]jnp\.zeros\( (?: \([^()]*\) | [^(),]+ ) ,[ ]dtype=[^()]* \) (?&index)? \)"""
function plain_reads(text::AbstractString)
    plain = replace(text, _READ_OR_ZERO => s"\g<read>")
    plain == text ? plain : plain_reads(plain)
end

# The text of the module `source` for a test that looks for a branch or a map. A module with
# several runtime checks calls JAX's `lax.cond` and `vmap` through `_rk_cond` and `_rk_vmap`,
# whose definitions name them too, whether the model has a branch or not. So this leaves the
# definitions out and gives both calls JAX's names.
function model_code(source)
    blocks = split(string(source), r"\n(?=\S)")
    own = filter(b -> !startswith(b, r"def _rk_(?:cond|vmap|check)\("), blocks)
    replace(join(own, '\n'), "_rk_cond(" => "jax.lax.cond(", "_rk_vmap(" => "jax.vmap(")
end
