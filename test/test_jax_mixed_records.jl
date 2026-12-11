module JAXMixedRecordTests
using ReactiveKernels, Test, Enzyme
include(joinpath(@__DIR__, "jax_python.jl"))

function native_value_gradient(f, z)
    grad = zeros(length(z))
    Enzyme.autodiff(Reverse, f, Active, Duplicated(z, grad))
    f(z), grad
end

# Only data is prepared. A record created by a helper also holds control,
# which must remain a changing, differentiable argument of the exported call.
@traceable frame(control, data) = (; control, data)
@traceable function rsum(x, r)
    s = 0.0
    for i in r
        s += x[i]^2
    end
    s
end
@kernel target(x, data) = begin
    modes = data.modes
    r = 1:prod(modes)
    lp = rsum(x, r)
end
@traceable framed_sum(x, fc) = target(x, fc.data) + fc.control
@kernel mixed(x, control, data) = begin
    fc = frame(control, data)
    result = framed_sum(x, fc)
end
@kernel mixed_direct(x, control, data) = begin
    fc = frame(control, data)
    d = fc.data
    result = target(x, d) + fc.control
end
@kernel nested(x, data) = begin
    result = target(x, data)
end
@traceable function summed(x, fc)
    r = 1:sum(fc.data.inner.counts)
    rsum(x, r) + fc.control
end
@kernel nested_sum(x, control, data) = begin
    fc = frame(control, data)
    result = summed(x, fc)
end
@traceable guarded_sum(x, fc) = fc.control > 0 ? framed_sum(x, fc) : fc.control
@kernel guarded(x, control, data) = begin
    fc = frame(control, data)
    result = guarded_sum(x, fc)
end
@traceable arithmetic_sum(x, fc) = sum(x) + prod(fc.data.modes) * fc.control
@kernel arithmetic(x, control, data) = begin
    fc = frame(control, data)
    result = arithmetic_sum(x, fc)
end
# A tuple mixing a prepared array with control: destructuring it in a kernel
# body keeps each field's provenance, exactly as indexing it does.
@traceable pair(control, data) = (data.modes, control)
@kernel indexed(x, control, data) = begin
    basis = pair(control, data)
    modes = basis[1]
    offset = basis[2]
    r = 1:prod(modes)
    result = rsum(x, r) + offset
end
@kernel unpacked(x, control, data) = begin
    basis = pair(control, data)
    (modes, offset) = basis
    r = 1:prod(modes)
    result = rsum(x, r) + offset
end
@kernel unpacked_call(x, control, data) = begin
    (modes, offset) = pair(control, data)
    r = 1:prod(modes)
    result = rsum(x, r) + offset
end
# A named tuple's fields, one of them the prepared record a nested kernel reads.
@kernel unpacked_record(x, control, data) = begin
    (c, d) = frame(control, data)
    result = target(x, d) + c
end
# Destructuring inside traceable source.
@traceable function unpacked_sum(x, fc)
    (modes, offset) = (fc.data.modes, fc.control)
    rsum(x, 1:prod(modes)) + offset
end
@kernel unpacked_source(x, control, data) = begin
    fc = frame(control, data)
    result = unpacked_sum(x, fc)
end

@testset "jax_source: prepared arrays through mixed records" begin
    mktempdir() do dir
        cases = String[]
        for (name, spec, dynamic, summed, want) in (
                ("direct", target, false, false, :lp),
                ("nested", nested, false, false, :result),
                ("mixed", mixed, true, false, :result),
                ("mixed_direct", mixed_direct, true, false, :result),
                ("nested_sum", nested_sum, true, true, :result),
                ("guarded", guarded, true, false, :result),
                ("arithmetic", arithmetic, true, false, :result),
                ("indexed", indexed, true, false, :result),
                ("unpacked", unpacked, true, false, :result),
                ("unpacked_call", unpacked_call, true, false, :result),
                ("unpacked_record", unpacked_record, true, false, :result),
                ("unpacked_source", unpacked_source, true, false, :result))
            datum(modes) = summed ? (inner = (counts = modes,),) : (modes = modes,)
            have = dynamic ? (:x, :control, :data) : (:x, :data)
            types = dynamic ? (; x = Vector{Float64}, control = Float64, data = typeof(datum([2, 3]))) :
                              (; x = Vector{Float64}, data = typeof(datum([2, 3])))
            src = jax_source(spec; have, want, types, data = (:data,))
            text = string(src)
            if name == "arithmetic"
                @test !occursin("_rk_prepared_prod", text)
            else
                @test occursin("jax.lax.scan", text) || occursin("jax.lax.fori_loop", text)
            end
            write(joinpath(dir, name * ".py"), src)
            # Binding other values and lengths never expands the emitted body.
            small = jax_source(spec; have, want, types, data = (; data = datum([2, 3])))
            large = jax_source(spec; have, want, types, data = (; data = datum([4, 8, 1])))
            @test string(small) == string(large)
            native = prepare(spec; have, want)
            for modes in ([2, 3], [1, 4], [0, 0], Int[], [4, 8, 1]), control in (0.25, 1.5)
                x = collect(range(-0.75, 0.8; length = 32))
                d = datum(modes)
                f = dynamic ? z -> native(z[1:end-1], z[end], d) : z -> native(z[1:end-1], d)
                z = [x; control]
                value, grad = native_value_gradient(f, z)
                push!(cases, "(" * join((repr(name), string(dynamic ? "True" : "False"),
                    _rk_py_input(x), _rk_py(control), _rk_py_input(d), _rk_py(value),
                    _rk_py(grad[1:end-1]), _rk_py(grad[end])), ", ") * ")")
            end
            # Zero iterations with an empty vector, and an inactive invalid
            # access: the dynamic guard must keep the loop's checks inactive.
            for (x, modes, control) in ((Float64[], [0, 0], 0.25), ([0.5], [2, 3], -1.0))
                length(x) == 1 && name != "guarded" && continue
                d = datum(modes)
                f = dynamic ? z -> native(z[1:end-1], z[end], d) : z -> native(z[1:end-1], d)
                z = [x; control]
                value, grad = native_value_gradient(f, z)
                push!(cases, "(" * join((repr(name), string(dynamic ? "True" : "False"),
                    _rk_py_input(x), _rk_py(control), _rk_py_input(d), _rk_py(value),
                    _rk_py(grad[1:end-1]), _rk_py(grad[end])), ", ") * ")")
            end
        end
        write(joinpath(dir, "cases.py"), "import numpy as np\nCASES = [" * join(cases, ",\n") * "]\n")
        if rk_jax_available()
            driver = joinpath(@__DIR__, "jax_mixed_records.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        else
            @test_skip "RK_JAX_PYTHON names no Python with jax"
        end
    end
end
end
