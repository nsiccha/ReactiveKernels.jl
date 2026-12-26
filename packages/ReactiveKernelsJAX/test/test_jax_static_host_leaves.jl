module JAXStaticHostLeafTests
# A value of the prepared data that no JAX array can hold, a string or an
# array of strings (labels, level names), is host metadata: `prepare_data`
# returns it as a static value, at the top level and as a field of a record
# at any depth. `jax.jit` then takes the prepared data as arguments, keeps
# their numeric leaves traced, and traces again only when such a value
# changes. Before, such a field crossed as a NumPy object array, a pytree leaf
# that `jax.jit` refuses before tracing ("Dtype object is not a valid JAX
# array type"), even when the functions never read it (ReactiveKernels snag
# `unused-string-fi-a281874d`, found in an HSGP model whose declared data
# carry zone labels).
using ReactiveKernels, Test, Enzyme
isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

function native_value_gradient(f, z)
    grad = zeros(length(z))
    Enzyme.autodiff(Reverse, f, Active, Duplicated(z, grad))
    f(z), grad
end

# The snag's form: a record built from the control and the data, whose labels
# the functions never read.
@traceable frame(control, data) = (; control, data)
@traceable from_frame(x, fc) = sum(abs2, x) + fc.control + sum(fc.data.weights)
@kernel framed(x, control, data) = begin
    fc = frame(control, data)
    value = from_frame(x, fc)
end
# Whole-record consumers that read the labels while JAX traces: their count
# scales the value, and one label decides a branch.
@traceable counted(x, fc) = sum(abs2, x) * length(fc.data.labels) + fc.control +
                            sum(fc.data.weights)
@kernel counting(x, control, data) = begin
    fc = frame(control, data)
    value = counted(x, fc)
end
@traceable picked(x, d) = d.labels[1] == "a" ? sum(abs2, x) + sum(d.weights) : sum(x)
@kernel picking(x, data) = begin
    value = picked(x, data)
end
# A nested record with a string scalar and a string matrix beside numbers.
@traceable nested_value(x, c) = sum(abs2, x) * c.scale + sum(c.inner.weights)
@kernel nested(x, c) = begin
    value = nested_value(x, c)
end
# A top-level string vector the functions read, through a helper that also
# reads a parameter, so `prepare_data` returns the vector itself.
@traceable tagged(x, labels, w) = sum(abs2, x) * length(labels) + sum(w)
@kernel top(x, labels, w) = begin
    value = tagged(x, labels, w)
end

const Data = NamedTuple{(:weights, :labels),Tuple{Vector{Float64},Vector{String}}}
const IntData = NamedTuple{(:weights, :labels),Tuple{Vector{Float64},Vector{Int}}}
const Inner = NamedTuple{(:weights, :names),Tuple{Vector{Float64},Matrix{String}}}
const Nested = NamedTuple{(:scale, :zone, :inner),Tuple{Float64,String,Inner}}
const X = Vector{Float64}

# How each module is called: `prepared` takes the control from `prepare_data`
# (declared data, as in the snag), `dynamic` as an argument of each call.
const SPECS = (
    (name = "framed", spec = framed, call = "prepared", data = (:data, :control),
     types = (; x = X, control = Float64, data = Data)),
    (name = "framed_int", spec = framed, call = "prepared", data = (:data, :control),
     types = (; x = X, control = Float64, data = IntData)),
    (name = "mixed", spec = framed, call = "dynamic", data = (:data,),
     types = (; x = X, control = Float64, data = Data)),
    (name = "counting", spec = counting, call = "dynamic", data = (:data,),
     types = (; x = X, control = Float64, data = Data)),
    (name = "picking", spec = picking, call = "plain", data = (:data,),
     types = (; x = X, data = Data)),
    (name = "nested", spec = nested, call = "plain", data = (:c,),
     types = (; x = X, c = Nested)),
    (name = "top", spec = top, call = "plain", data = (:labels, :w),
     types = (; x = X, labels = Vector{String}, w = X)))

function datum(name, labels, w)
    name == "framed_int" && return (weights = w, labels = collect(1:length(labels)))
    name == "nested" && return (scale = w[1], zone = "north",
                                inner = (weights = w, names = permutedims(hcat(labels, labels .* "!"))))
    (weights = w, labels = labels)
end

@testset "jax_source: strings in the prepared data are static host values" begin
    # The emitted module does not depend on the labels the data hold.
    small = jax_source(framed; have = (:x, :control, :data), want = :value,
                       types = (; x = X, control = Float64, data = Data),
                       data = (; data = datum("framed", ["p"], [1.0]), control = 1.5))
    large = jax_source(framed; have = (:x, :control, :data), want = :value,
                       types = (; x = X, control = Float64, data = Data),
                       data = (; data = datum("framed", ["q", "r", "s"], [2.0, 3.0, 4.0]), control = 0.5))
    @test string(small) == string(large)
    mktempdir() do dir
        cases = String[]
        for s in SPECS
            have = keys(s.types)
            src = jax_source(s.spec; have, want = :value, s.types, data = s.data)
            write(joinpath(dir, s.name * ".py"), src)
            native = prepare(s.spec; have, want = :value)
            for (labels, w) in ((["a", "b"], [3.0, 4.0]), (["c", "d"], [0.5, -2.0]),
                                (["a", "e", "f"], [1.0, 2.0, 0.25]))
                d = datum(s.name, labels, w)
                for control in (1.5, -0.5)
                    x = [1.0, 2.0, -0.75]
                    if s.name == "top"
                        f = z -> native(z, labels, w)
                        raw = "{'labels': " * _rk_py_input(labels) * ", 'w': " * _rk_py_input(w) * "}"
                    elseif s.call == "dynamic"
                        f = z -> native(z[1:end-1], z[end], d)
                        raw = "{'data': " * _rk_py_input(d) * "}"
                    elseif s.call == "prepared"
                        f = z -> native(z, control, d)
                        raw = "{'data': " * _rk_py_input(d) * ", 'control': " * _rk_py(control) * "}"
                    else
                        f = z -> native(z, d)
                        raw = "{" * repr(String(s.data[1])) * ": " * _rk_py_input(d) * "}"
                    end
                    z = s.call == "dynamic" ? [x; control] : x
                    value, grad = native_value_gradient(f, z)
                    gx, gc = s.call == "dynamic" ? (grad[1:end-1], grad[end]) : (grad, 0.0)
                    push!(cases, "(" * join((repr(s.name), repr(s.call), _rk_py_input(x),
                        _rk_py(control), raw, _rk_py(value), _rk_py(gx), _rk_py(gc)), ", ") * ")")
                end
            end
        end
        write(joinpath(dir, "cases.py"), "import numpy as np\nCASES = [" * join(cases, ",\n") * "]\n")
        if rk_jax_available()
            driver = joinpath(@__DIR__, "jax_static_host_leaves.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        else
            @test_skip "RK_JAX_PYTHON names no Python with jax"
        end
    end
end

# Two kernels, each emitted as a module of its own, return a record holding
# the prepared data: string labels (a `StaticArray`) and an integer the
# functions read as a range end (a `StaticInt` of the prepared data, an array
# of the result). ReactiveKernelMethods emits
# every kernel of a composed transition this way and joins the results of
# `if` arms in `jax.lax.cond`. JAX compares pytree structures by node type,
# and each module defined these classes itself, so equal records from two
# modules were different structures, which `cond`, `scan` and `while_loop`
# refuse to join (snag `static-prepared-476eb0b9`). The classes are now
# defined once per Python process.
@traceable head_frame(control, data) = (; control = control + sum(data.weights[1:data.count]), data)
@kernel left_frame(control, data) = begin
    fc = head_frame(control, data)
end
@kernel right_frame(control, data) = begin
    fc = head_frame(control + 1.0, data)
end
const Counted = NamedTuple{(:weights, :labels, :count),Tuple{Vector{Float64},Vector{String},Int}}

@testset "jax_source: static prepared values of two modules are one pytree type" begin
    d = (weights = [3.0, 4.0, 0.5], labels = ["a", "b", "c"], count = 2)
    mktempdir() do dir
        expected = String[]
        for (name, k) in (("left", left_frame), ("right", right_frame))
            src = jax_source(k; have = (:control, :data), want = :fc,
                             types = (; control = Float64, data = Counted), data = (:data,))
            text = string(src)
            # One shared definition of each class, kept under a key derived
            # from its text, instead of a class per module.
            @test count("class StaticArray(np.ndarray):", text) == 1
            @test occursin("_rk_shared = _rk_sys.modules.get(\"_reactivekernels_static_host_", text)
            @test occursin("_rk_shared = _rk_sys.modules.get(\"_reactivekernels_StaticInt_", text)
            write(joinpath(dir, name * ".py"), text)
            native = prepare(k; have = (:control, :data), want = :fc)
            fc = native(1.5, d)
            push!(expected, repr(name) * ": " * _rk_py(fc.control))
        end
        write(joinpath(dir, "shared_cases.py"),
              "import numpy as np\nRAW = {'data': {'weights': " * _rk_py_input(d.weights) *
              ", 'labels': " * _rk_py(d.labels) * ", 'count': " * _rk_py(d.count) * "}}\n" *
              "EXPECTED = {" * join(expected, ", ") * "}\n")
        if rk_jax_available()
            driver = joinpath(@__DIR__, "jax_static_host_shared.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        else
            @test_skip "RK_JAX_PYTHON names no Python with jax"
        end
    end
end
end
