# `a, rest... = x` in a native kernel (`_split_slurping`, src/authoring.jl) gives
# what the same code gives in Julia, and `rest` is a local of the kernel. Julia's
# macro hygiene makes it a global of the module (1.10), which every call on every
# thread writes, refuses it (1.11), or writes a global that has the name (1.12).
module SlurpedNameTests
using ReactiveKernels, Test

const scale_or_entry = 100.0

const FORMS = (;
    assigned = :(begin
        a, slurped_rest... = x
        sum(slurped_rest) - a
    end),
    # Julia exports a function `values`, which refused the assignment.
    exported = :(begin
        a, values... = x
        values .-= a
        sum(values)
    end),
    nested = :(begin
        a, (b::Float64, slurped_rest...) = (x[1], x)
        sum(slurped_rest) - a - b
    end),
    middle = :(begin
        local a, slurped_rest..., b = x
        sum(slurped_rest) + 10 * a + 100 * b
    end),
    within = :(begin
        a, (b, slurped_rest...)... = x
        sum(slurped_rest) + 10 * a + 100 * b
    end),
    # A target after the slurp reads the slurped name.
    in_order = :(begin
        v = zeros(4)
        slurped_rest..., v[length(slurped_rest)] = x
        sum(v .* (1:4)) + sum(slurped_rest)
    end),
    # The second range reads the slurped name, and `break` leaves both loops.
    looped = :(begin
        total = 0.0
        for (a, slurped_rest...) in (x, 2 .* x), r in slurped_rest
            r > 5 && break
            total += r * a
        end
        total
    end),
    # One array for each entry of the outer range: the second pass reads the first's store.
    kept = :(begin
        total = 0.0
        for (a, slurped_rest...) in (x, 2 .* x), j in 1:2
            slurped_rest .*= 2
            total += sum(slurped_rest) * j
        end
        total
    end),
    shadowed = :(begin
        total = 0.0
        for (a, slurped_rest...) in (x, 2 .* x), a in slurped_rest
            total += a
        end
        total
    end),
    # Each inner pass starts with the entry's `a`.
    copied = :(begin
        total = 0.0
        for (a, slurped_rest...) in (x, 2 .* x), j in 1:3
            a += j
            total = 2 * total + a
        end
        total
    end),
    # A loop's name that is also a constant of the module, read after the loop.
    constant = :(begin
        total = 0.0
        for (scale_or_entry, slurped_rest...) in (x, 2 .* x), r in slurped_rest
            total += r * scale_or_entry
        end
        total + scale_or_entry
    end),
    let_bound = :(let (a, slurped_rest...) = x, b = sum(slurped_rest)
        b - a
    end),
    # Julia declares `a` for the loop but not the slurped name, which is the outer one.
    outer = :(begin
        a, slurped_rest = 10.0, zeros(1)
        for (a, slurped_rest...) in (x,)
            slurped_rest[1] += a
        end
        sum(slurped_rest) + a
    end),
    # Julia lowers a source with a generator or a closure itself.
    generated = :(sum(a * sum(slurped_rest) for (a, slurped_rest...) in (x, 2 .* x))),
    closed_over = :(begin
        a, slurped_rest... = x
        sum(map(v -> v * a, slurped_rest))
    end),
    # A property of the name of an exported function, beside the slurp.
    property = :(begin
        (; values, first) = (values = x, first = 2.0)
        sum(values) + first
    end))
# Julia 1.14.0-rc2 refuses the form of `within`, also outside a kernel.
const BODIES = Meta.isexpr(Meta.lower(@__MODULE__, :((a, (b, c...)...) = x)), :error) ?
    Base.structdiff(FORMS, (; within = nothing)) : FORMS

@eval begin
    $([:(@kernel $(Symbol(:slurp_, name))(x::Vector{Float64}) = y = $(copy(body))) for (name, body) in pairs(BODIES)]...)
end
# In a block of a scan's step; a direct statement of the step would name a port.
@kernel slurp_scanned(x::Vector{Float64}, n::Int) = begin
    kept = scan(1:n; init = x) do state, t
        next = begin
            a, slurped_rest... = state
            vcat(slurped_rest, a) .+ t
        end
        (next, sum(next) + next[1])
    end
end

# Every module that has a variable named as the slurped one, but the plain Julia below.
function slurped_globals()
    seen, found = Set{Module}(), String[]
    function visit(m)
        m in seen && return
        push!(seen, m)
        for name in names(m; all = true)
            occursin("slurped_rest", String(name)) && push!(found, string(m, ".", name))
            isdefined(m, name) || continue
            child = getfield(m, name)
            child isa Module && parentmodule(child) === m && visit(child)
        end
    end
    foreach(visit, (@__MODULE__, Main, Base.loaded_modules_array()...))
    found
end

allocated(f::F, x) where {F} = (f(x); f(x); @allocated f(x))
# `prepare_nonallocating` needs MutatingFunctions: `test_nonallocating_authored_forms.jl` loads it.
const PREPARES = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt) === nothing ?
    (prepare,) : (prepare, prepare_nonallocating)

@testset "a slurped name is a local of the kernel" begin
    x = [1.0, 2.0, 4.0]
    @testset "$name" for (name, body) in pairs(BODIES)
        plain = @eval x -> $(copy(body))
        spec = getfield(@__MODULE__, Symbol(:slurp_, name))
        for f in map(prepared -> prepared(spec), PREPARES)
            @test @inferred(f(x)) === plain(x)
            @test f(x) === plain(x)
        end
        @test x == [1.0, 2.0, 4.0]
    end
    # The inner loop's range slurps once, not at each of its passes.
    long = zeros(1000)
    @test allocated(prepare(slurp_looped), long) < 100_000
    expected = let state = x
        map(1:6) do t
            state = [state[2:end]; state[1]] .+ t
            sum(state) + state[1]
        end
    end
    for f in map(prepared -> prepared(slurp_scanned), PREPARES)
        @test f(x, 6) == f(x, 6) == expected
    end
    @test isempty(slurped_globals())
    # Two lowerings of one plan are one expression.
    p = plan(slurp_property; have = (:x,), want = :y)
    @test ReactiveKernels.lower(p) == ReactiveKernels.lower(p)
end
end
