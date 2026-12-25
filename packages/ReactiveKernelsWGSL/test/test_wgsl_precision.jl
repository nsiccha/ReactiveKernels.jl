using ReactiveKernels, ReactiveKernels.Procedures, ReactiveKernelsWGSL, Test

isdefined(@__MODULE__, :rk_wgsl_available) || include("wgsl_chrome.jl")

# Where a kernel loses digits in the shader's 32 bits: `wgsl_precision`.
wp_phi(x) = x == 0 ? one(x) : -expm1(-x) / x
@kernel wp_curve(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = ka / (v * (ka - ke)) .* (exp.(-ke .* times) .- exp.(-ka .* times))
    top = maximum(curve)
end
@kernel wp_steady(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = [ka / v * t * exp(-min(ka, ke) * t) * wp_phi(abs(ka - ke) * t) for t in times]
end
@kernel wp_two(cl::Float64, v1::Float64, q::Float64, v2::Float64, base::Float64, times::Vector{Float64}) = begin
    k10 = cl / v1
    k12 = q / v1
    k21 = q / v2
    total = k10 + k12 + k21
    fast = (total + sqrt(total * total - 4 * k10 * k21)) / 2
    slow = total - fast
    curve = [exp(-slow * t) for t in times]
    change = base + curve[2] - base
end
function wp_grow(x, n)
    size, k = 1.0, 0
    while k < n
        size *= x
        k += 1
    end
    size
end
@kernel wp_loops(rate::Float64, times::Vector{Float64}, n::Int) = begin
    grown = wp_grow(1 + rate, n)
    area = sum((exp(-rate * times[k]) + exp(-rate * times[k+1])) / 2 * (times[k+1] - times[k]) for k in 1:length(times)-1)
    waves = [sin(t) + cos(rate * t) for t in times]
    steps = floor(Int, times[end] / rate)
end
@kernel wp_same(x::Vector{Float64}, y::Float64) = begin
    z = x .+ y
end
# A `plate` in an arm of a branch and in a loop.
@kernel wp_lazy(x::Vector{Float64}, a::Float64) = begin
    asked = a > 0 ? sum(plate(x) do v
        w = v * a
        w + 1.0
    end) : 0.0
    counted = let s = 0.0
        for k in 1:3
            s += sum(plate(x, a) do v, b
                v * b + k
            end)
        end
        s
    end
end
wp_record(p, x) = (; total = p.scale * sum(x), logs = (log(p.scale), log1p.(x)))
wp_method(name, f, inputs, output) = Procedure(name; inputs, outputs = (:r,), types = (; r = output),
    body = [Call(:r, FunctionCallee(name, f), Tuple(first.(inputs)))])
wp_result(report, name) = only(r for r in report.results if r.name == name)
wp_steps(report, name) = [report.steps[s.step].code for s in wp_result(report, name).lost]

const WP_TIMES = collect(0.0:2.0:24.0)
@testset "wgsl_precision: a plate that its statement does not always run" begin
    report = wgsl_precision(wp_lazy, [([1.0, 2.0], 2.0), ([1.0, 2.0], -2.0)]; want = (:asked, :counted))
    @test isempty(report.failures) && all(r -> r.relative < 1e-6, report.results)
end
@testset "wgsl_precision: the guide's two kernels" begin
    near = [(1.0, 1.0 - d, 10.0, WP_TIMES) for d in (0.9, 1e-2, 1e-4, 1e-5, 0.0)]
    # Equal rates have no curve in the first form, in 64 bits neither.
    report = wgsl_precision(wp_curve, near[1:4]; want = (:curve, :top))
    curve = wp_result(report, "curve")
    @test curve.relative > 1e-3 && curve.relative_at.item == 4
    @test "ka - ke" in wp_steps(report, "curve") && "exp(-ke * times[…]) - exp(-ka * times[…])" in wp_steps(report, "curve")
    lost = report.steps[only(s.step for s in curve.lost if report.steps[s.step].code == "ka - ke")]
    @test lost.value === :curve && lost.relative > 1e-3 && lost.before < 1e-7 && lost.relative_item == 4
    @test occursin("loses digits at `ka - ke` (in `curve`)", sprint(show, MIME"text/plain"(), report))
    @test wp_result(wgsl_precision(wp_curve, near[1]; want = :curve), "curve").relative < 1e-6
    @test wp_result(wgsl_precision(wp_steady, near), "curve").relative < 5e-6
end

@testset "wgsl_precision: values of a kernel, failures, other ways" begin
    report = wgsl_precision(wp_two, (3.0, 30.0, 0.002, 60.0, 400.0, WP_TIMES); want = (:slow, :change))
    @test first(wp_steps(report, "slow")) == "total - fast"
    @test first(wp_steps(report, "change")) == "(base + curve[…]) - base"
    # `0.9 - 3x` is just above 0 in 64 bits and below it in 32.
    root = wp_method(:root, x -> sqrt(0.9 - x * 3), [:x => Float64], Float64)
    report = wgsl_precision(root, [(0.1,), (0.3,), (0.5,)])
    @test [(f.item, f.number != 0) for f in report.failures] == [(2, true), (3, true)]
    @test occursin("the way parts from that of 64 bits at `sqrt(0.9 - x * 3)`", report.failures[1].reason)
    @test occursin("fails in 64 bits too", report.failures[2].reason)
    @test !any(r -> r.relative < 1e-5, report.results) && occursin("r: item 2 has none", sprint(show, MIME"text/plain"(), report))
    @test_throws DomainError wgsl_precision(root, (0.5,))
    # Beside an odd multiple of pi / 4 the two may count another number of quarter turns.
    wave = wp_method(:wave, (a, b, x) -> (a - b) * sin(x), [:a => Float64, :b => Float64, :x => Float64], Float64)
    for pairs in (false, true), k in 1:2:59
        a, b = pairs ? (1.1, 1.1 - 1e-11) : (1.0, 0.9999)
        @test first(wp_steps(wgsl_precision(wave, (a, b, k * pi / 4); pairs), "r")) == "a - b"
    end
    chosen = wgsl_precision(wp_method(:chosen, x -> x * 3 > 0.9 ? 1.0 : 2.0, [:x => Float64], Float64), [(0.3,)])
    @test wp_result(chosen, "r").relative > 0.4 && wp_steps(chosen, "r") == ["0.9 < x * 3"]
    # An input that is a result too stands in two places.
    same = wgsl_precision(wp_same, ([0.1, 0.2, 0.3], 1000.1); want = (:z, :x))
    @test [r.name for r in same.results] == ["z", "x"] && all(r -> 0 < r.relative < 1e-7, same.results)
    @test_throws "no item to check" wgsl_precision(wp_steady, [])
    @test_throws "the same types" wgsl_precision(root, [(0.1,), (1,)])
    @test_throws "the kernel takes 4 inputs" wgsl_precision(wp_steady, (1.0,))
    @test_throws "no item succeeds in 64 bits" wgsl_precision(root, [(0.5,), (0.6,)])
    # The question before the failing step has the same answer in pairs.
    beyond = wp_method(:beyond, (x, y) -> isequal(x, y) ? 0 : trunc(Int, x * 1e12), [:x => Float64, :y => Float64], Int)
    reason = only(wgsl_precision(beyond, (0.1, 0.7); pairs = true).failures).reason
    @test occursin("succeeds in 64 bits", reason) && !occursin("isequal", reason) && !occursin("x == y", reason)
    # A device takes both numbers for 0, and an angle of 0 / 0 has no turns to agree on.
    ratio = wgsl_precision(wp_method(:ratio, (a, b) -> sin(a / b), [:a => Float32, :b => Float32], Float32), (1.0f-40, 2.0f-40))
    @test wp_result(ratio, "r").relative == Inf && first(wp_steps(ratio, "r")) == "a / b"
end

@testset "wgsl_precision: digits of a draw" begin
    waiting = wp_method(:waiting, (key, i) -> -log(1 - random_uniform(key, i)), [:key => Int, :i => Int], Float64)
    late = sort(1:20_000; by = i -> -random_uniform(7, i))[1:3]
    report = wgsl_precision(waiting, [(7, i) for i in late])
    @test wp_result(report, "r").relative > 1e-5 && startswith(first(wp_steps(report, "r")), "1 - ")
    @test wp_result(wgsl_precision(waiting, [(7, i) for i in late]; pairs = true), "r").relative < 1e-7
    @test_throws "whole numbers of a shader end at 2147483647" wgsl_precision(waiting, (5_000_000_000, 1))
end

# A driver may join the steps that take whole turns off an angle, and an NVIDIA
# card's did: `sin(39.0)` was off by 7e-5.
@testset "wgsl_source: an angle's turns are taken off in steps" begin
    source = wgsl_source(wp_method(:wave, sin, [:x => Float64], Float64), 1.0)
    @test count("kept(kept(", replace(source.shader, "((" => "(")) == 1 && occursin("fn kept(x: f32)", source.shader)
end

@testset "wgsl_precision: as far off as the shader" begin
    times = collect(range(0.0, 30.0; length = 9))
    joined(xs) = first(xs) isa Number ? collect(Float64, xs) : first(xs) isa AbstractArray ? reduce(vcat, xs) :
        first(xs) isa Tuple ? Tuple(joined([x[k] for x in xs]) for k in eachindex(first(xs))) : NamedTuple{keys(first(xs))}(joined(map(Tuple, xs)))
    kernel(spec, want, inputs...) = Procedure(:kernel; inputs = [n => typeof(x) for (n, x) in inputs], outputs = want,
        body = [Call(length(want) == 1 ? only(want) : want, KernelCallee(spec; want), Tuple(first.(inputs)))])
    given = (:ka => 1.0, :ke => 0.1, :v => 10.0, :times => times)
    cases = [
        kernel(wp_curve, (:curve, :top), given...) => [(1.0, 1.0 - 0.4^k, 10.0, times) for k in 1:9],
        kernel(wp_steady, (:curve,), given...) => [(1.0, 1.0 - 0.4^k, 10.0, times) for k in 1:12],
        kernel(wp_two, (:slow, :curve, :change), :cl => 1.0, :v1 => 1.0, :q => 1.0, :v2 => 1.0, :base => 1.0, :times => times) =>
            [(3.0, 30.0, 0.5^k, 60.0, 400.0, times) for k in 1:9],
        kernel(wp_loops, (:grown, :area, :waves, :steps), :rate => 0.1, :times => times, :n => 3) => [(0.013k, times .+ k / 7, 10k) for k in 1:9],
        wp_method(:record, wp_record, [:p => @NamedTuple{scale::Float64}, :x => Vector{Float64}],
            @NamedTuple{total::Float64, logs::Tuple{Float64,Vector{Float64}}}) => [((; scale = 0.3k), [0.1k, 1.7, 2.3]) for k in 1:9],
        wp_method(:grow, wp_grow, [:x => Float64, :n => Int], Float64) => [(1 + 0.0001k, 1000k) for k in 1:5],
    ]
    if rk_wgsl_available(wgsl_source(last(cases)[1], 1.0, 3))
        for (p, items) in cases
            got = rk_wgsl_evaluate(wgsl_source(p, first(items)...), NamedTuple{Tuple(p.inputs)}(Tuple(joined([x[k] for x in items]) for k in eachindex(p.inputs))), length(items))
            @test all(iszero, got["failures"])
            native = [Procedures.interpret(p, x...) for x in items]
            for r in wgsl_precision(p, items).results
                path = split(r.name, '.')
                part(x, k) = getfield(x, something(tryparse(Int, k), Symbol(k)))
                want = reduce(vcat, [vec(collect(Float64, foldl(part, length(p.outputs) == 1 ? path[2:end] : path; init = x))) for x in native])
                # JavaScript counts the entries of a tuple from 0.
                have = got[join(map(k -> tryparse(Int, k) === nothing ? k : string(parse(Int, k) - 1), path), ".")]
                off = maximum(abs(a - b) / max(abs(b), 1e-30) for (a, b) in zip(have, want) if a != b; init = 0.0)
                # Below a few roundings the two may differ by chance.
                #=print=#
                @test max(off, 3e-7) <= 3 * max(r.relative, 3e-7) && max(r.relative, 3e-7) <= 3 * max(off, 3e-7)
            end
        end
    end
end
