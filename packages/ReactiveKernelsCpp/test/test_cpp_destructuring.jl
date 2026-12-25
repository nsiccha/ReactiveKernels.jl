module CppDestructuringTests

# `(a, b, …) = value` in generated C++ binds what Julia binds through
# `Base.indexed_iterate`: a tuple's or named tuple's fields, a vector's
# entries, a `BoundsError` when a vector is shorter (`_cpp_destructure_element`).
# A plate cell reads each name as a recipe of its own (`_plate_cell_plan`);
# before 0.2.89 C++ refused those reads with `call to
# ReactiveKernels._KernelDestructureElement{1}() ... has no C++ translation`
# (snag `rk-cpp-entry-of-54850b5f`). Each emitted kernel is compiled and
# compared with the native `prepare` of the same kernel, its errors with Julia's.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError

@traceable design(t, d) = (t + d, 2t, t * d)
@traceable rates(k, v) = (k ./ v, k .+ v)
@traceable parts(t, v) = ([1, 2], v .* t, v .+ t, v, v .- t)
@traceable bounds(t, d) = (lo = t - d, hi = t + d)
@traceable three(t, d) = [t, d, t * d]
@traceable two(t, d) = [t, d]
@traceable longer(t, d) = (t, d, t + d)
@traceable mixed(t, d) = (length([t, d]), t * d, [t, d])
@traceable pair(q) = (q[1], q[2])
@traceable unpacked(v) = begin
    (a, b) = v
    a - 2b
end
@traceable unpacked_one(v) = begin
    (a,) = v
    3a
end

# Plain helpers, read from their lowered code, where `(a, b) = value` is a step
# of `Base.indexed_iterate` per name. Julia 1.11 and later copy the state
# between two steps, which C++ refused until 0.2.162 (snag
# `cpp-source-tuple-869c9f12`, whose helper is `plain_extent`).
function plain_extent(X)
    n, k = size(X)
    return n + 10k
end
function plain_names(t, d)
    a, b, c = design(t, d)
    _, e = bounds(t, d)
    return a * b - c + e
end
function plain_arms(v, d)
    if length(v) > 1
        a, b = v
    else
        b, a = rates(d, 2.0)
    end
    (p, (q, r)) = (a, (b, d))
    return p - 2q + 3r
end

struct Iterable
    a::Float64
    b::Float64
end
Base.iterate(x::Iterable, state = 1) = state > 2 ? nothing : (state == 1 ? x.a : x.b, state + 1)

# Forms both runtimes translate; the exception runtime rejects array-valued
# tuple fields (docs/src/cpp.md), so a tuple of vectors is portable alone.
const BOTH = Pair{Symbol,Any}[]
const PORTABLE = Pair{Symbol,Any}[]
const REFUSED = Pair{Symbol,Any}[]
macro form(list, name, body)
    # Built directly: a quoted `f(...) = $body` would nest the body in a block
    # of its own, which `@kernel` refuses as a statement.
    call = :($name(ts::Vector{Float64}, ds::Vector{Float64}))
    definition = Expr(:macrocall, Symbol("@kernel"), __source__, Expr(:(=), call, body))
    esc(quote
        $definition
        push!($list, $(QuoteNode(name)) => $name)
    end)
end

# A tuple of scalars; `b` is never read.
@form BOTH cell begin
    vals = plate(ts, ds) do t, d
        (a, b, c) = design(t, d)
        c * c + a
    end
    total::Float64 = sum(vals)
end
# The snag's shape: a tuple of vectors, from a call over shared data.
@form PORTABLE vectors begin
    vals = plate(ts, Ref(ds)) do t, v
        (ratio, total) = rates(v .+ t, v .+ 1.0)
        sum(ratio) + sum(total)
    end
    total::Float64 = sum(vals)
end
# A model's shape: an integer vector beside four vectors of floats.
@form PORTABLE five_vectors begin
    vals = plate(ts, Ref(ds)) do t, v
        (index, a, b, c, e) = parts(t, v)
        sum(index) * t + sum(a) + sum(b) - sum(c) + sum(e)
    end
    total::Float64 = sum(vals)
end
@form BOTH named begin
    vals = plate(ts, ds) do t, d
        (lo, hi) = bounds(t, d)
        hi * lo
    end
    total::Float64 = sum(vals)
end
@form BOTH vector_entries begin
    vals = plate(ts, ds) do t, d
        (x, y, z) = three(t, d)
        x * y + z
    end
    total::Float64 = sum(vals)
end
# A vector one entry short throws a BoundsError once a cell runs.
@form BOTH vector_short begin
    vals = plate(ts, ds) do t, d
        (x, y, z) = two(t, d)
        x * y + z
    end
    total::Float64 = sum(vals)
end
# Julia binds every name, so the missing entry throws although nothing reads it.
@form BOTH vector_short_unread begin
    vals = plate(ts, ds) do t, d
        (x, y, z) = two(t, d)
        x * y
    end
    total::Float64 = sum(vals)
end
@form BOTH body_short_unread begin
    (x, y, z) = two(sum(ts), sum(ds))
    total::Float64 = x - y
end
# An extra element is dropped.
@form BOTH extra begin
    vals = plate(ts, ds) do t, d
        (e, f) = longer(t, d)
        e * f
    end
    total::Float64 = sum(vals)
end
@form PORTABLE mixed_elements begin
    vals = plate(ts, ds) do t, d
        (n, p, v) = mixed(t, d)
        n + p + sum(v)
    end
    total::Float64 = sum(vals)
end
@form BOTH first_only begin
    vals = plate(ts, ds) do t, d
        (a,) = design(t, d)
        2a
    end
    total::Float64 = sum(vals)
end
# A call over shared data that throws a BoundsError itself when it is short.
@form BOTH shared begin
    vals = plate(ts, Ref(ds)) do t, q
        (a, b) = pair(q)
        -0.5 * (a * t + b)^2
    end
    total::Float64 = sum(vals)
end
@kernel entry(t, d) = begin
    (a, b, c) = design(t, d)
    out = a * b + c
    return out
end
@form BOTH called begin
    vals = plate(ts, ds) do t, d
        entry(t, d)
    end
    total::Float64 = sum(vals)
end
# Outside a plate: an input vector, a call's vector, and source assignments.
@form BOTH body_input begin
    (x, y) = ts
    (a,) = ds
    total::Float64 = x * y + a
end
@form BOTH body_call begin
    (x, y, z) = three(sum(ts), sum(ds))
    total::Float64 = x - y + z
end
@form BOTH body_source begin
    total::Float64 = unpacked(ts) + unpacked_one(ds)
end

@form BOTH plain_tuple begin
    vals = plate(ts, ds) do t, d
        plain_names(t, d)
    end
    total::Float64 = sum(vals)
end
@form BOTH plain_branches begin
    total::Float64 = plain_arms(ts, sum(ds))
end
@kernel extents(X::Matrix{Float64}) = begin
    total = plain_extent(X)
    return total
end

# `(; a, b) = value` as a statement of its own defines a port per name, read by
# property, from 0.2.119 (todo 15olkdc); before, `@kernel` refused it with
# "kernel ports must be names". In a plate cell and outside one, in another
# order than the fields, one name, a typed name.
@form BOTH properties_cell begin
    vals = plate(ts, ds) do t, d
        (; hi, lo) = bounds(t, d)
        hi * lo
    end
    total::Float64 = sum(vals)
end
@form BOTH properties_body begin
    (; lo, hi) = bounds(sum(ts), sum(ds))
    total::Float64 = hi - 2lo
end
@form BOTH property_one begin
    vals = plate(ts, ds) do t, d
        (; hi) = bounds(t, d)
        3hi
    end
    total::Float64 = sum(vals)
end
@form BOTH properties_typed begin
    (; hi::Float64, lo) = bounds(sum(ts), sum(ds))
    total::Float64 = hi * lo
end
# A name that is no property of the value: Julia's `getproperty` raises.
@kernel property_missing(ts::Vector{Float64}, ds::Vector{Float64}) = begin
    (; lo, width) = bounds(sum(ts), sum(ds))
    total::Float64 = width - lo
end

@form REFUSED iterated_struct begin
    vals = plate(ts, ds) do t, d
        (i, j) = Iterable(t, d)
        i - j
    end
    total::Float64 = sum(vals)
end

# The portable runtime's records for `extents` (`cpp_header`).
struct MatrixIn; data::Ptr{Float64}; rows::Int64; cols::Int64; end
struct IntegerOut; total::Int64; end

const CASES = [(Float64[], Float64[]), ([0.5], [1.0]), ([0.5, 1.0, 2.0], [1.0, 0.0, 3.0]),
               ([1.5, -0.25], [2.0, 0.5])]

status_of(::BoundsError) = 3
status_of(::DimensionMismatch) = 1
status_of(err) = throw(err)

wrapper(name) = """
extern "C" int try_$name(const double* ts, int64_t nts, const double* ds, int64_t nds, double* out) {
  try { *out = $name(ts, nts, ds, nds); return 0; }
  catch (const std::out_of_range&) { return 3; }
  catch (const std::invalid_argument&) { return 1; }
  catch (...) { return 99; }
}
"""

@testset "C++ destructuring" begin
    @testset "refused: $name ($runtime)" for (name, spec) in REFUSED, runtime in (:portable, :exceptions)
        @test_throws CppEmissionError cpp_source(spec; want = :total, name, runtime)
    end
    @test_throws "iterates it, which has no C++ translation" cpp_source(
        iterated_struct; want = :total, name = :iterated_struct)
    # Julia 1.12 and later quote the name.
    @test_throws r"has no field `?width" prepare(property_missing; want = :total)([1.0], [2.0])
    @test_throws "no field `width`" cpp_source(property_missing; want = :total, name = :property_missing)

    # Every plate cell reads each name as its own element recipe.
    body = ReactiveKernels.plate_body(only(r for r in plan(cell).recipes
                                           if r.op isa ReactiveKernels._AuthoredPlateOp))
    @test count(r -> r.op isa ReactiveKernels._KernelDestructureElement, body.recipes) == 3

    # The lowered code of `(a, b) = x` as Julia 1.10 writes it and as 1.11 and
    # later do, with a copy of the state: both read two elements of `x`.
    @testset "lowered steps, whatever Julia runs this" begin
        step(args...) = Expr(:call, GlobalRef(Base, :indexed_iterate), args...)
        part(k, j) = Expr(:call, GlobalRef(Core, :getfield), Core.SSAValue(k), j)
        set(slot, value) = Expr(:(=), slot, value)
        element(i, x) = Expr(:call, ReactiveKernels._KernelDestructureElement{i}(), x)
        read(code) = ReactiveKernels._lowered_destructuring(code, Core.svec())
        x, state, a, b = Core.SlotNumber.(2:5)
        direct = Any[step(x, 1), set(a, part(1, 1)), set(state, part(1, 2)),
                     step(x, 2, state), set(b, part(4, 1)), Core.ReturnNode(b)]
        copied = Any[step(x, 1), set(a, part(1, 1)), set(state, part(1, 2)), state,
                     step(x, 2, Core.SSAValue(4)), set(b, part(5, 1)), Core.ReturnNode(b)]
        for code in (direct, copied)
            @test filter(!isnothing, read(code)) ==
                  [set(a, element(1, x)), set(b, element(2, x)), Core.ReturnNode(b)]
        end
        # `(a, b...) = x` reads the state itself, so its steps stay.
        rest = Any[step(x, 1), set(a, part(1, 1)), set(state, part(1, 2)), state,
                   set(b, Expr(:call, GlobalRef(Base, :rest), x, Core.SSAValue(4))), Core.ReturnNode(b)]
        @test read(rest) === rest
    end

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end
    @testset "values and errors ($runtime)" for (runtime, forms) in ((:portable, [BOTH; PORTABLE]),
                                                                    (:exceptions, BOTH))
        portable = runtime === :portable
        # Each form emits on its own, so one refusal leaves the others checked.
        emitted = Dict{Symbol,String}()
        @testset "emits $name" for (name, spec) in forms
            emitted[name] = cpp_source(spec; want = :total, name, runtime)
            @test occursin(string(name), emitted[name])
        end
        # The cells stay one loop over the rows.
        @test all(name -> occursin("for (int64_t rk_plate_index", get(emitted, name, "")),
                  (:cell, :named, :vector_entries, :vector_short))
        compiled = [(name, spec) for (name, spec) in forms if haskey(emitted, name)]
        sources = [emitted[name] for (name, _) in compiled]
        portable || push!(sources, "#include <stdexcept>", (wrapper(name) for (name, _) in compiled)...)
        mktempdir() do dir
            file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
            write(file, join(sources, "\n"))
            flags = portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O1 -Wall -Werror -fPIC -shared $flags $file -o $library`)
            Libdl.dlopen(library) do handle
                @testset "$name" for (name, spec) in compiled
                    native = prepare(spec; want = :total)
                    f = Libdl.dlsym(handle, portable ? name : Symbol(:try_, name))
                    for (ts, ds) in CASES
                        expected = try native(ts, ds) catch err; err end
                        out = Ref(-99.0)
                        status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                       ts, length(ts), ds, length(ds), out)
                        same = expected isa Exception ? status == status_of(expected) :
                            status == 0 && out[] ≈ expected
                        same || @info "C++ and native differ" runtime name ts ds expected status out[]
                        @test same
                    end
                end
            end
        end
    end
    @testset "the sizes of a matrix" begin
        native = prepare(extents; want = :total)
        mktempdir() do dir
            file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
            write(file, cpp_source(extents; want = :total, name = :extents, runtime = :portable))
            run(`$compiler -std=c++17 -O1 -Wall -Werror -fPIC -shared -fno-exceptions $file -o $library`)
            Libdl.dlopen(library) do handle
                for X in (ones(2, 3), ones(3, 2), zeros(0, 4), zeros(5, 0))
                    out = Ref(IntegerOut(-99))
                    status = GC.@preserve X ccall(Libdl.dlsym(handle, :extents), Cint, (Ptr{Cvoid}, Ptr{Cvoid}),
                                                  Ref(MatrixIn(pointer(X), size(X)...)), out)
                    @test status == 0 && out[].total === native(X)
                end
            end
        end
    end
end

end
