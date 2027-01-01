# The package writes some calls of Julia's functions in another way, such as `sum(f, x)` as
# `sum(f.(x))`, or knows what they give, such as the `first` of a tuple. Here each of these stands
# against Julia itself, over many kinds of operands: a kernel has the value, the type and the slope
# that Julia gives for the same text, or it is refused. A new shortcut belongs in `FORMS`.
module AsJulia
using ReactiveKernels, ReactiveKernelsDerivatives, Test
isdefined(@__MODULE__, :difference) || include("differences.jl")

module Cells
using ReactiveKernels, LinearAlgebra
using LogExpFunctions: logsumexp
const V, M = Vector{Float64}, Matrix{Float64}
const v, u, j, b = [0.5, 0.1], UInt8[200, 100], Int32[typemax(Int32), 1], [true, true]
const A, C = [0.5 -0.1; 2.0 0.3], UInt8[200 1; 100 2]
const i, H, B = Int8[90, 40], Int8[100 50; 27 3], [true false; true true]
# A number that tells two results apart, by their type and by their value.
for (k, T) in enumerate((Bool, Int, UInt, UInt8, Int32, Float64, Pair, NamedTuple, Tuple, Vector, Matrix, AbstractArray, Type, Any))
    @eval kind(::$T) = $(float(k))
end
told(x::Number) = 1.0 * x
told(x::AbstractVector{<:Number}) = sum(x .* (1:length(x))) + 100.0 * length(x) + told(eltype(x))
told(x::AbstractMatrix{<:Number}) = told(vec(x)) + 1000.0 * size(x, 1)
told(x::Union{Tuple,NamedTuple}) = isempty(x) ? 0.0 : kind(first(x)) + told(first(x)) + 2.0 * told(last(x)) + 100.0 * length(x)
told(x::Pair) = kind(x.first) + told(x.first) + 3.0 * told(x.second)
told(x::Symbol) = x === :a ? 1.0 : 2.0
told(::Type{T}) where {T<:Number} = kind(zero(T))
told(x) = 0.5
half_of(x) = x / 2
of_both(x) = first(x) * last(x)
const K, N, E = (0.5, UInt8(200)), (; a = UInt8(200), b = 0.1), (UInt8(200), UInt8(100))
const Two = Tuple{Float64,Float64}
end

const TUPLES = [:((q[1], q[2], q[1])), :((q[1], q[2])), :((v[1], v[2])), :((u[1], q[1])), :((q[1], u[1], u[2])), :((u[1], u[2], v[1])), :((u[1], u[2])), :((j[1], j[2])), :((b[1], b[2])),
    :((q[1],)), :((u[1],)), :((b[1],)), :(()), :((q, v)), :((v, v)), :((u, q)), :(((q[1], v[1]), q[2]))]
const NAMED = [:((; a = q[1], b = v[1])), :((; a = u[1], b = u[2])), :((; a = q[1])), :((; a = q, b = v)), :((;))]
const PAIRS = [:(q[1] => v[1]), :(u[1] => u[2]), :(q => v), :(v[1] => q[2])]
const STEPS = [:(zip(v, q)), :(zip(q, v)), :(zip(q)), :(zip(q, u, v)), :(zip(u, q)), :(zip(j, q)), :(zip(q, 1:5)), :(zip(q[1:1], v)), :(zip(q[1:0], v)), :(zip(v, u)),
    :(enumerate(q)), :(enumerate(u)), :(enumerate(q[1:0])), :(zip(enumerate(q), v)), :(zip(v, enumerate(q)))]
const NUMBERS = [:(q[1]), :(v[1]), :(u[1]), :(j[1]), :(b[1])]
const VECTORS = [:q, :v, :u, :j, :b, :(q[1:0]), :(v[1:0]), :(u[1:0]), :(q[1:1]), :(u[1:1])]
const MATRICES = [:(A .* q[1]), :A, :C, :(A[1:0, :] .* q[1]), :(A[:, 1:0] .* q[1]), :(C[1:0, :]), :(C[:, 1:0])]
const TOGETHER, ARRAYS = [TUPLES; NAMED; PAIRS], [VECTORS; MATRICES]

# Products by the kinds of their factors: a number, a vector, a row, a matrix, a transposed one. The
# gradient flows through the factor `at`. The others hold small whole numbers, whose products wrap
# around, or `Float64`s.
const FACTORS = Dict('n' => (:(q[1]), :(i[1]), :(v[1])), 'v' => (:q, :i, :v), 'r' => (:(q'), :(i'), :(v')), 'm' => (:(A .* q[1]), :H, :A), 't' => (:((A .* q[1])'), :(H'), :(A')))
product(kinds::String, at, whole) = Expr(:call, :*, (FACTORS[k][j == at ? 1 : whole ? 2 : 3] for (j, k) in enumerate(kinds))...)
product(::Symbol, at, whole) = "a product, the gradient through factor $at, $(whole ? "whole" : "Float64") data"
# The two factors of an operand such as `(C, u)`, and two names for the line that prints the row.
both(p) = Meta.isexpr(p, :tuple) ? p.args : (p, :c)
const TWO = vec([join(kinds) for kinds in Iterators.product("nvrmt", "nvrmt")])
const THREE = vec([join(kinds) for kinds in Iterators.product("nvrmt", "nvrmt", "nvrmt")])
# `M` is a matrix or a transposed one.
const FOUR = [join(kinds) for form in ("nnMv", "nnrv", "nMMv", "nrMv", "nrMM", "Mvnn", "rvnn", "rMnn", "MMnn", "MMvn", "rMvn", "rMMn", "MMMv", "rMMM", "rMMv", "MMMM", "nnMM", "nnnv", "vrvn", "mnvn")
    for kinds in Iterators.product((k == 'M' ? "mt" : k for k in form)...)]
const DOTS = [:(dot($x, $M, $y)) for M in (:(A .* q[1]), :((A .* q[1])'), :H, :(H')) for x in (:q, :i) for y in (:q, :i)]

every(names...) = [p -> :($f($p)) for f in names]
const FORMS = [
    # `prod`, `extrema` and `only` have no shortcut.
    "one operand" => ([TOGETHER; NUMBERS; ARRAYS], every(:length, :first, :last, :values, :sum, :prod, :maximum, :minimum, :extrema, :only, :isempty, :identity, :typeof, :eltype, :zero, :*, :+, :-)),
    "a function first" => ([TOGETHER; NUMBERS; ARRAYS], [p -> :($f($g, $p)) for f in (:sum, :maximum, :minimum) for g in (:abs2, :abs, :identity, :cos, :half_of)]),
    # `p::T` converts nothing, and throws where `p` is no `T`.
    "a type asserted" => ([TOGETHER; NUMBERS; ARRAYS], [p -> Expr(:(::), p, T) for T in (:Float64, :Real, :V, :(Vector{Float64}), :(AbstractArray{<:Real}), :Two, :(Tuple{Any,Any}), :NamedTuple, :(Pair{Float64,Float64}), :Pair)]),
    # `y[i]::T = v` asks the entry that stands there, and writes `v` as it is.
    "a write with a type" => ([:(zeros(2)), :(ones(Float32, 2)), :(zeros(Int, 2)), :(fill(0x01, 2)), :(copy(q)), :(copy(u))],
        [p -> :(begin; y = $p; y[1]::$T = $x; y[1] * q[1]; end) for T in (:Float64, :Int, :Real, :Float32) for x in (2, 2.0)]),
    # In the first pass `s` is what the loop starts from.
    "a type asserted in a pass" => ([0, 0.0, 0.0f0, 0x00, true, :(q[2])],
        [p -> :(begin; s = $p; for i in 1:3; s = i > 0 ? s::$T + q[1] : q[1] + s; end; s; end) for T in (:Float64, :AbstractFloat, :Real, :Any)]),
    "a moving write with a type" => ([:(zeros(2)), :(copy(q))], [p -> :(begin; y = $p; y[1]::$T = q[2]; y[1] * q[1]; end) for T in (:Float64, :Real)]),
    "over steps" => (STEPS, [p -> :(sum($f, $p)) for f in (:first, :last, :of_both, :told)]),
    "a part" => ([TOGETHER; NUMBERS; VECTORS], [p -> :(first($p, 1)), p -> :(first($p, 2)), p -> :(last($p, 2)), p -> :($p[1]), p -> :($p[2]), p -> :($p[end]), p -> :(getfield($p, 1)),
        p -> :(begin; x, y = $p; told(x) + 2 * told(y); end), p -> :(let; x::Two = $p; x; end)]),
    "a name" => ([NAMED; PAIRS; TUPLES[1:3]], [p -> :($p.a), p -> :($p[:a]), p -> :(begin; (; a) = $p; a; end), p -> :(isdefined($p, :a)), p -> :(getfield($p, :a)), p -> :(haskey($p, :a)),
        p -> :(pairs($p)), p -> :(first(pairs($p))), p -> :(last(pairs($p))), p -> :(values(pairs($p))), p -> :(isempty(pairs($p))),
        p -> :(length(pairs($p))), p -> :(pairs($p)[:a]), p -> :(begin; x, y = pairs($p); told(x) + 2 * told(y); end), p -> :(sum(pairs($p))), p -> :(eltype(pairs($p)))]),
    "numbers" => (NUMBERS, [p -> :($p^2), p -> :($p^-1), p -> :($p^0), p -> :($p * $p * $p), p -> :($p + $p + $p), p -> :(0 < $p < 0.45), p -> :(!($p > 0.45)), p -> :(-$p - $p), p -> :($p / $p)]),
    "arrays" => (ARRAYS, [p -> :(length(zeros(length($p)))), p -> :(eachindex(zeros(length($p)))), p -> :(size($p)), p -> :(size(similar($p))), p -> :(eltype(similar($p, 3))), p -> :($p .^ 2), p -> :($p .^ 0),
        p -> :($p + $p), p -> :($p - $p), p -> :($p * 2), p -> :(2 * $p), p -> :($p * 0x02), p -> :($p / 2), p -> :($p .+ 1.0), p -> :($p .+ $p .+ $p), p -> :(sum($p .* 0x02)), p -> :(sum(abs2.($p))),
        p -> :(logsumexp($p)), p -> :(sum($p')), p -> :($p' * $p), p -> :(dot($p, $p)), p -> :(cumsum($p)), p -> :(hcat($p, $p)), p -> :(vcat($p, $p))]),
    "over an axis" => (MATRICES, [[p -> :($f($p; dims = $d)) for f in (:sum, :maximum, :minimum, :cumsum, :logsumexp) for d in (1, 2)];
        [p -> :($f($g, $p; dims = $d)) for f in (:sum, :maximum, :minimum) for g in (:abs2, :abs, :cos) for d in (1, 2)]]),
    "loops" => (VECTORS, [p -> :(begin; s = 0.0; for x in $p; s += 2x; end; s; end), p -> :(begin; s = 0.0; for (k, x) in enumerate($p); s += k * x; end; s; end),
        p -> :(begin; s = 0.0; for (x, y) in zip($p, v); s += x * y; end; s; end), p -> :(begin; s = 0.0; for k in eachindex($p); s += k * $p[k]; end; s; end),
        p -> :(begin; s = 0x00; for x in $p; s += x; end; s; end)]),
    "products of two" => (TWO, [p -> product(p, at, whole) for at in 1:2 for whole in (true, false)]),
    "products of three" => (THREE, [p -> product(p, at, whole) for at in 1:3 for whole in (true, false)]),
    "products of four" => (FOUR, [p -> product(p, at, whole) for at in 1:4 for whole in (true, false)]),
    # Times a vector, which leaves a number: `told` asks a row for its size, and that is refused where Julia's code is not read.
    "a number, a row and a matrix" => ([product(kinds, at, true) for kinds in ("nrm", "nrt", "rmn", "rtn") for at in 1:3], [p -> :($p * v)]),
    "dot of three" => (DOTS, [identity]),
    # Whole numbers that never meet, so no order can wrap around.
    "a factor between whole ones" => ([:H, :B, :i], [p -> :($p' * (A .* q[1]) * $p), p -> :($p' * Diagonal(q) * $p), p -> :(dot($p, Diagonal(q), $p)), p -> :(dot($p, A .* q[1], $p))]),
    "products of a type" => ([:(C, u), :(H, i), :(hcat(j, j), j)], [p -> :(dot(q, $(both(p)...))), p -> :(q' * $(both(p)[1]) * $(both(p)[2])), p -> :(q[1] * $(both(p)[1]) * $(both(p)[2])), p -> :($(both(p)[1]) * $(both(p)[2]) * q[1]),
        p -> :(sum(q[1] * $(both(p)[1]) * $(both(p)[2]))), p -> :($(both(p)[2]) * $(both(p)[2])' * (A .* q[1])), p -> :($(both(p)[2])' * $(both(p)[1]) * q)]),
    # `let`, as the names of several cells would be the same ones.
    "a declared type" => (NUMBERS, [p -> :(let; n::Float64 = 0; n = $p; n * n; end), p -> :(let; (n::Float64, m) = (0, 1); n = $p; n * n + m; end), p -> :(let; n = $p; m = n; n::Float64 = 1; m * m; end),
        p -> :(let; if b[1]; n = $p; else; n::Float64 = 1; end; n * n; end), p -> :(let; if q[1] > 1; n::Float64 = 1; else; n = $p; end; n * n; end), p -> :(let; local n::Float64 = 1; let n = $p; n * n; end; end)]),
    "of the module" => ([:(K[1]), :(K[2]), :(K[end]), :(first(K)), :(last(K)), :(length(K)), :(sum(K)), :(N.a), :(N[:a]), :(N[2]), :(first(N)), :(values(N)), :(keys(N)), :K, :N, :(first(K, 1)), :(sum(N)), :(E[1]), :(E[end]), :(sum(E)), :(maximum(E)), :(first(E, 1)), :(length(E)), :E,
        :(0x64 + 0x64), :(7 / 2), :(0x02 * 0xc8), :(-0x01), :(2^3), :(2^-1), :(div(7, 2)), :(Float32(0.1)), :(1 + 0.5), :(0xc8 * 2), :(typemax(Int32) + Int32(1)), :(sum((0xc8, 0xc8))), :(*(0xc8)), :(+(0xc8, 0x64, 0x01))], [identity, p -> :(begin; x = $p; x; end)]),
]
# Where Julia throws, a gradient may give a value for these: `sum(f, x)` and `sum(x')` over no
# entries. The kernel itself throws there.
known_to_throw(form) = Meta.isexpr(form, :call) && form.args[1] === :sum && (length(form.args) > 2 || Meta.isexpr(form.args[2], Symbol("'")))
# `pairs(p)` is not taken apart, so a row in which it is refuses every tuple.
takes_pairs_apart(form) = occursin("= pairs(p)", string(form))

const GIVEN = Any[:(q::V), :(v::V), :(u::Vector{UInt8}), :(j::Vector{Int32}), :(b::Vector{Bool}), :(A::M), :(C::Matrix{UInt8}), :(i::Vector{Int8}), :(H::Matrix{Int8}), :(B::Matrix{Bool})]
const Q, DATA = [0.4, 0.7], (Cells.v, Cells.u, Cells.j, Cells.b, Cells.A, Cells.C, Cells.i, Cells.H, Cells.B)
cell(form) = :(begin; r = $form; told(r) * q[1] + kind(r); end)
in_julia(form, q) = Core.eval(Cells, :(let q = $q; $(cell(form)); end))
gives(f, args...) = try f(args...) catch e; e isa InterruptException && rethrow(); e end
"The gradient of the sum of these cells, each times a weight of its own."
function gradient_of(forms)
    terms = [:(w[$k] * $(cell(form))) for (k, form) in enumerate(forms)]
    body = foldl((x, y) -> :($x + $y), terms)
    name = gensym(:cells)
    kernel = Core.eval(Cells, :(@kernel $name($(GIVEN...), w::V) = begin; lp::Float64 = $body; end))
    Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp)
end

"""
Compare the cells `forms` with Julia, and give how many have Julia's value, are refused, or give a
value where Julia throws.
"""
function compare(forms)
    right, refused, over = String[], String[], String[]
    taken = Any[]
    for form in forms
        g = gives(gradient_of, [form])
        true_value = gives(in_julia, form, Q)
        if g isa Exception
            # Refused with a message, or Julia throws too.
            g isa GradientError || true_value isa Exception || @test (form, g) === "a value or a refusal"
            push!(refused, string(form))
        elseif true_value isa Exception
            ours = gives((args...) -> Base.invokelatest(prepare(g), args...), Q, DATA..., [1.0])
            ours isa Exception ? push!(right, string(form)) : known_to_throw(form) ? push!(over, string(form)) : @test (form, first(ours)) === true_value
        else
            push!(taken, (form, true_value))
        end
    end
    # An infinite value would leave nothing of the others in its sum. It has no slope to compare.
    finite(cell) = isfinite(last(cell))
    for cells in Any[collect(Iterators.partition(filter(finite, taken), 20)); [[cell] for cell in taken if !finite(cell)]]
        g = prepare(gradient_of(first.(cells)))
        for (k, (form, true_value)) in enumerate(cells)
            value, slope = Base.invokelatest(g, Q, DATA..., [i == k ? 1.0 : 0.0 for i in eachindex(cells)])
            true_slope = isfinite(true_value) ? difference(q -> in_julia(form, q), Any[Q], 1) : slope
            same = (value == true_value || isapprox(value, true_value; rtol = 1e-13)) && close_to(slope, true_slope; tolerance = 1e-7)
            same ? push!(right, string(form)) : println("  not as Julia: ", form, ": ", (value, slope), " for ", (true_value, true_slope))
            @test same
        end
    end
    right, refused, over
end
@testset "as Julia: $name" for (name, (operands, forms)) in FORMS
    for form in forms
        right, refused, over = compare([form(p) for p in operands])
        println("  ", rpad(string(form(:p)), 40), lpad(length(right), 3), " as Julia, ", lpad(length(refused), 3), " refused", isempty(over) ? "" : ", $(length(over)) where Julia throws")
        flush(stdout)
        # Any other row in which every cell is refused shows nothing.
        @test !isempty(right) || !isempty(over) || takes_pairs_apart(form(:p))
    end
end
end
