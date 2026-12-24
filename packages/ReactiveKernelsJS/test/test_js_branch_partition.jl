module TestJSBranchPartition

using ReactiveKernels
import ReactiveKernelsJS
using Test

const RK = ReactiveKernels

# A condition on bound data splits a plate into one plate per arm: each arm
# reads the live arguments at its own lanes, and the pointwise vector is put
# back in lane order. The module must exist for every binding, whichever arms
# its lanes take (snag `generated-javasc-2edd8e98`).
@kernel split_guarded(x::Vector{Float64}, y::Vector{Float64}) = begin
    pointwise = plate(x, y) do xi, yi
        cell::Float64 = yi > 0 ? log(xi * yi) : xi - 1.0
        cell
    end
    total::Float64 = sum(pointwise)
end

# A shared scalar, a second live vector and an arm that is split again.
@kernel split_nested(x::Vector{Float64}, z::Vector{Float64}, s::Float64, y::Vector{Int}) = begin
    pointwise = plate(x, z, s, y) do xi, zi, si, yi
        cell::Float64 = yi > 0 ? (yi > 1 ? sqrt(xi) * si : log(xi) + zi) : zi - si
        cell
    end
    total::Float64 = sum(pointwise)
end

# Live arguments that are themselves views, ranges, records and nested vectors.
@kernel split_window(values::Vector{Float64}, y::Vector{Float64}) = begin
    xs = view(values, 2:(length(values) - 1))
    pointwise = plate(xs, y) do xi, yi
        cell::Float64 = yi > 0 ? log(xi) : -xi
        cell
    end
end
@kernel split_range(n::Int, y::Vector{Float64}) = begin
    xs = 1:n
    pointwise = plate(xs, y) do xi, yi
        cell::Float64 = yi > 0 ? log(xi) : -1.0 * xi
        cell
    end
end
@kernel split_records(x::Vector{Float64}, y::Vector{Float64}) = begin
    rs = plate(x) do xi
        r = (; a = xi, b = 2xi)
        r
    end
    pointwise = plate(rs, y) do r, yi
        cell::Float64 = yi > 0 ? log(r.a) : r.b
        cell
    end
end
@kernel split_groups(xs::Vector{Vector{Float64}}, y::Vector{Float64}) = begin
    pointwise = plate(xs, y) do x, yi
        cell::Float64 = yi > 0 ? sum(x) : x[1]
        cell
    end
end

# The arms' element types differ, so their reassembly promotes them.
@kernel split_promoted(x::Vector{Float64}, y::Vector{Float64}) = begin
    pointwise = plate(x, y) do xi, yi
        cell = yi > 0 ? xi : 1
        cell
    end
end

@kernel promoted_vcat(a::Vector{Float64}, b::Vector{Int}, c::Vector{Bool}, i::Int, q::Bool) = begin
    u = vcat(a, b, c, i, q)
    v = vcat(b, c, i, q)
    w = [a; 1]
    z = vcat(2, a, true)
end

@kernel typed_literal(x::Vector{Float64}) = begin
    y = plate(x) do xi
        limit::Float64 = 2
        value::Float64 = xi <= limit ? xi : limit
        value
    end
end

const NODE = ReactiveKernelsJS.default_node() !== nothing

agree(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-14)
agree(a::AbstractVector, b::AbstractVector) = length(a) == length(b) && all(map(agree, a, b))

function check(native, source, cases)
    NODE || return (@test_skip "no node on the PATH")
    for (args, outcome) in zip(cases, RK.js_run(source, :f, cases))
        expected = try
            native(args...)
        catch err
            err
        end
        if expected isa Exception
            @test outcome.error == string(nameof(typeof(expected)))
        else
            @test outcome.error === nothing
            # A whole plate whose cell is a `Float64` or an `Int` is a vector of
            # the union in Julia; JavaScript has one number type.
            union = expected isa AbstractVector && !isconcretetype(eltype(expected))
            @test union || typeof(outcome.value) === typeof(expected)
            @test agree(outcome.value, expected)
        end
    end
end

is_split(k) = any(op -> op isa RK._LaneGather, k.callables)

@testset "JavaScript plates split by bound conditions" begin
    @testset "every binding emits: $y, branch_arms = $arms" for
            arms in (:taken, :all),
            y in ([1.0, -2.0, 3.0], [1.0, 2.0], [-1.0, -2.0], [1.0, -2.0], [2.0], [-2.0], Float64[])
        n = length(y)
        # One entry broadcasts, a wrong length is refused, and a value the
        # taken arm cannot take throws there.
        xs = [(collect(1.0:n),), ([4.0],), (fill(-1.0, n),), (collect(1.0:n+2),), (Float64[],)]
        for want in (:total, :pointwise)
            native = prepare(split_guarded; want, bound = (; y), branch_arms = arms)
            check(native, RK.js_source(native; name = :f), xs)
        end
        for (spec, cases) in (
            (split_window, [([9.0; x; 9.0],) for (x,) in xs]),
            (split_range, [(m,) for m in 0:4]),
            (split_records, xs),
            (split_groups, [([collect(1.0:i) for i in 1:n],), ([[3.0, 4.0]],), ([Float64[] for _ in 1:n],)]),
            (split_promoted, xs),
        )
            native = prepare(spec; want = :pointwise, bound = (; y), branch_arms = arms)
            check(native, RK.js_source(native; name = :f), cases)
        end
    end

    @testset "nested arms, a shared scalar and two live vectors: $y" for
            y in ([1, 0, 2, 0], [2, 1, 1], [2, 0], [0, 0], [1], Int[])
        n = length(y)
        ones_to(n) = collect(1.0:n)
        cases = [(ones_to(n), 10 .* ones_to(n), 0.5), ([4.0], ones_to(n), -1.0), (ones_to(n), [4.0], 2.0)]
        for arms in (:taken, :all), want in (:total, :pointwise)
            native = prepare(split_nested; want, bound = (; y), branch_arms = arms)
            check(native, RK.js_source(native; name = :f), cases)
        end
    end

    @testset "the plate is split, and its mismatch reads as Julia's" begin
        native = prepare(split_guarded; want = :total, bound = (; y = [1.0, -2.0]))
        @test is_split(native)
        if NODE
            outcome = only(RK.js_run(RK.js_source(native; name = :f), :f, [([1.0, 2.0, 3.0],)]))
            err = try native([1.0, 2.0, 3.0]) catch e; e end
            @test err isa DimensionMismatch
            @test outcome.error == "DimensionMismatch"
            @test outcome.message == err.msg
        end
    end

    @testset "the data stay data" begin
        # The lanes, their count and the gathered columns are module constants;
        # the function is the same text for every length and lane pattern.
        body(source) = replace(source, r"(?m)^const _rk_bound_.*\n\n?" => "")
        alternating(n) = [isodd(i) ? 1.0 : -1.0 for i in 1:n]
        for (arms, ys) in ((:taken, alternating.((2, 5, 60))),
                           (:all, (alternating.((2, 5, 60))..., Float64[], [1.0, 2.0], [-1.0, -2.0, -3.0])))
            bodies = [body(RK.js_source(prepare(split_guarded; want = :pointwise, bound = (; y), branch_arms = arms)))
                      for y in ys]
            @test all(==(first(bodies)), bodies)
        end
    end

    @testset "concatenation promotes its parts" begin
        want = (; u = :u, v = :v, w = :w, z = :z)
        types = (; a = Vector{Float64}, b = Vector{Int}, c = Vector{Bool}, i = Int, q = Bool)
        source = RK.js_source(promoted_vcat; want, types, name = :f)
        cases = [([1.5], [2, 3], [true, false], 4, true), (Float64[], Int[], Bool[], 0, false)]
        if NODE
            native = prepare(promoted_vcat; want)
            for (args, outcome) in zip(cases, RK.js_run(source, :f, cases))
                @test isequal(outcome.value, native(args...))
            end
        end
    end

    @testset "an integer literal declared as Float64" begin
        native = prepare(typed_literal; want = :y)
        check(native, RK.js_source(native; name = :f), [([1.0, 2.0, 3.0],), (Float64[],)])
    end
end

end # module
