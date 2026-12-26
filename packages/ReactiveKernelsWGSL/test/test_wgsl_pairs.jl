using ReactiveKernels, ReactiveKernels.Procedures, ReactiveKernelsWGSL, Test

isdefined(@__MODULE__, :rk_wgsl_available) || include("wgsl_chrome.jl")

# A shader that computes with pairs of 32-bit numbers: `wgsl_source(…; pairs = true)`.
# Its results have 32 bits, so a shader that also gets the 64-bit value of a function
# gives the relative distance from it.
wq_far(have, want) = want == 0 ? have : (have - want) / abs(want)
wq_part(x) = x / (1 + x)
const WQ_FUNCTIONS = (
    arithmetic = ((x, y) -> x + y * y, (x, y) -> x - y * x, (x, y) -> x * y, (x, y) -> x / y, (x, y) -> sqrt(x), (x, y) -> x^7,
        (x, y) -> hypot(x, y), (x, y) -> max(x, y) - min(-x, y), (x, y) -> floor(100x) + ceil(10y) + trunc(-7x) + round(3y)),
    powers = ((x, y) -> exp(-x), (x, y) -> exp(2x), (x, y) -> exp2(y), (x, y) -> exp10(-y), (x, y) -> expm1(-y / 50), (x, y) -> expm1(x),
        (x, y) -> log(x), (x, y) -> log1p(y / 100), (x, y) -> log10(x), (x, y) -> x^y, (x, y) -> cbrt(x)),
    angles = ((x, y) -> sin(y), (x, y) -> cos(y / 3), (x, y) -> tan(y / 3), (x, y) -> sinpi(y / 7), (x, y) -> atan(y), (x, y) -> atan(-y, x),
        (x, y) -> asin(wq_part(y)), (x, y) -> acos(wq_part(y)), (x, y) -> sinh(y), (x, y) -> tanh(y), (x, y) -> asinh(x), (x, y) -> acosh(1 + x), (x, y) -> atanh(wq_part(y))))
wq_distances(::Val{name}, x, y, want) where {name} = map((f, w) -> wq_far(f(x, y), w), getfield(WQ_FUNCTIONS, name), want)
wq_method(name, f, inputs, output; outputs = (:r,)) = Procedure(name; inputs, outputs, types = (; r = output),
    body = [Call(:r, FunctionCallee(name, f), Tuple(first.(inputs)))])

@testset "wgsl_source in pairs: 13 digits of each function" begin
    n = 200
    xs, ys = [30 * abs(sin(1.7k)) + 0.01 for k in 1:n], [3 * abs(sin(2.3k + 1)) + 0.05 for k in 1:n]
    for name in keys(WQ_FUNCTIONS)
        functions = getfield(WQ_FUNCTIONS, name)
        T = NTuple{length(functions),Float64}
        far = let name = Val(name)
            (x, y, want) -> wq_distances(name, x, y, want)
        end
        source = wgsl_source(wq_method(:far, far, [:x => Float64, :y => Float64, :want => T], T), 1.0, 1.0, map(_ -> 1.0, functions); pairs = true)
        @test !occursin("f64", source.shader) && occursin("fn pair_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32>", source.shader)
        rk_wgsl_available(source) || continue
        want = map(f -> [Float64(f(big(x), big(y))) for (x, y) in zip(xs, ys)], functions)
        got = rk_wgsl_evaluate(source, (; x = xs, y = ys, want), n)
        @test all(iszero, got["failures"])
        for k in eachindex(functions)
            @test maximum(abs, got["r.$(k - 1)"]) < 2e-13
        end
    end
end

# What is no ordinary number, and what a number is asked.
wq_edges(x, n) = (exp(x), log(abs(x)), x + 1, 2x, x / 3, sqrt(abs(x)), max(x, 0.0), Float64(isnan(x)), Float64(isinf(x)), Float64(isfinite(x)),
    copysign(2.0, x), Float64(x == x), Float64(x < 0), floor(x), atan(x), abs(x), Float64(n) / 3, Float64(isequal(x, -0.0)))
# The ends of the range, where a part of a pair may be too small or a step too large.
wq_ends(x) = (exp(x), expm1(x), exp2(x), log(abs(x)), log1p(abs(x)), sqrt(abs(x)), atan(x), atan(x, -1.0), tanh(x), sinh(x), cosh(x), asinh(x), cbrt(x),
    abs(x)^0.3, (-abs(x))^3.0, 1.0001^x, x^3, 1 / x, x / 3, x * x, x - 1, hypot(x, 1.0), round(x), floor(x), ceil(x), trunc(x))
@testset "wgsl_source in pairs: large and small numbers" begin
    x = [3e-38, 1e-37, 1e-36, 1.3e-35, 2.3e-34, 3e-33, 1e-31, 1e-30, 1e-25, 1e-20, 5e-20, 2.0^-64, 1e-10, 1e-7, 2.4e-4, 0.5, 0.7, 1 - 1e-9, 1.0, 1 + 1e-9, 1.4, 1.5, 2.5, 3.5, 40.5, 87.0, 87.3, 87.4, 88.6, 88.72,
        88.73, 103.0, 8388607.5, 8388608.5, 16777217.0, 2147483647.0, 4294967297.5, 1e15, 2.0^64, 2e19, 1e30, 1e38, 3.3e38]
    append!(x, -x)
    push!(x, NaN)
    source = wgsl_source(wq_method(:ends, wq_ends, [:x => Float64], NTuple{26,Float64}), 1.0; pairs = true)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x), length(x))
        @test all(iszero, got["failures"])
        for k in 1:26
            # A device takes a result below 1.2e-38 for 0.
            want = [abs(w) < floatmin(Float32) ? 0.0f0 : w for w in Float32[wq_ends(y)[k] for y in x]]
            # The parts that it loses are as large, and one number of 32 bits is then left.
            near(y, a, b) = isequal(a, b) || isapprox(a, b; rtol = abs(y) < 1e-30 ? 5e-7 : 1.3e-7, atol = 5e-38)
            wrong = [(k, y, a, b) for (y, a, b) in zip(x, Float32.(got["r.$(k - 1)"]), want) if !near(y, a, b)]
            @test isempty(wrong)
        end
    end
end

# What one number of 32 bits cannot tell: each result is the rest beside such a number.
wq_rests(x, y, n) = (ifelse(x > 0, 0.1, 0.3) - 0.1, copysign(0.1, x) - 0.1, atan(1e38 * abs(x) * 1e38) - pi / 2, x - Float32(x), Float64(isequal(-x, y)),
    1 / abs(-(x - x)), Float64((n & 255) << (n & 3)), Float64((-n) >> (n & 3)), Float64(n) - 2147480000.0)
wq_whole(x) = (Float64(trunc(Int, x)) - 2147480000.0, Float64(trunc(Int, -x)) + 2147480000.0, Float64(trunc(UInt32, x)) - 16777000.0)
# Julia adds these in 32 bits, and a shader with more digits would count otherwise.
function wq_narrow(x, scale, n)
    t, k = 0.0f0, 0
    while t <= scale * 0.5f0
        t += 0.1f0
        k += 1
    end
    record = x > 0.5 ? (Float32(x), 0.25f0) : (scale, 0.1f0)
    (Float64(k), Float64(t) - 0.1, Float64(Float32(n)) - n, Float64(scale * 0.1f0) - 0.1, Float64(sum(record)) - x, Float64((x > 0.5 ? 0.1f0 : scale) + 0.7f0) - 0.8)
end
wq_small(x) = (exp(x), log(x), sin(x), atan(x), x^1.5f0, cbrt(x), tanh(x) / 3)
@testset "wgsl_source in pairs: choices, whole numbers, Float32" begin
    cases = [
        wq_method(:rests, wq_rests, [:x => Float64, :y => Float64, :n => Int], NTuple{9,Float64}) =>
            (; x = [0.7, -0.7, 0.1, 123.456], y = [-0.7, 0.7, 0.2, -123.456], n = [1, 2, 7, 2147483647]),
        wq_method(:whole, wq_whole, [:x => Float64], NTuple{3,Float64}) => (; x = [2.9999999999, 16777217.0, 2147483582.5, 2147483584.0, 2147483646.9, 2147483647.0]),
        wq_method(:narrow, wq_narrow, [:x => Float64, :scale => Float32, :n => Int], NTuple{6,Float64}) =>
            (; x = [0.3, 0.7, 1.1], scale = Float32[1, 96, 1.1], n = [16777217, 3, -33554435]),
        wq_method(:small, wq_small, [:x => Float32], NTuple{7,Float32}) => (; x = Float32[0.1, 1.3, 7, 33.3, 80, 88]),
    ]
    for (p, inputs) in cases
        source = wgsl_source(p, map(first, Tuple(inputs))...; pairs = true)
        rk_wgsl_available(source) || continue
        n = length(first(inputs))
        got = rk_wgsl_evaluate(source, inputs, n)
        @test all(iszero, got["failures"])
        want = [Procedures.interpret(p, map(x -> x[i], Tuple(inputs))...) for i in 1:n]
        # A `Float32` that a page gives as an ordinary number has 32 bits all the same.
        @test [(i, k) for i in 1:n for k in eachindex(want[i]) if !(got["r.$(k - 1)"][i] == want[i][k] || isapprox(got["r.$(k - 1)"][i], want[i][k]; rtol = 1.3e-7))] == []
    end
end

@testset "wgsl_source in pairs: a shared Float32 is one number" begin
    shader(T) = wgsl_source(wq_method(:scaled, (x, y) -> x * y, [:x => T, :y => Float64], Float64), one(T), 1.0; shared = (:x,), pairs = true).shader
    @test occursin("in_x_low", shader(Float64)) && !occursin("in_x_low", shader(Float32))
    # Nor is what comes of such numbers alone.
    narrow = wgsl_source(wq_method(:narrow, (x, y) -> (x * x + 0.1f0) * y, [:x => Float32, :y => Float32], Float32), 1.0f0, 1.0f0; shared = (:x,), pairs = true).shader
    @test !occursin("pair_", narrow) && !occursin("vec2<f32>", narrow)
    # Nor does a function work out its own constants each time.
    functions = wgsl_source(wq_method(:functions, x -> (exp(x), expm1(x), log(x), log1p(x), cbrt(x), sin(x), atan(x), x^0.3, tanh(x), asinh(x), acosh(x)), [:x => Float64], NTuple{11,Float64}), 1.0; pairs = true).shader
    @test count("loop {", functions) == count("loop {", shader(Float64))
    # Nothing in the arithmetic loops or branches.
    @test !any(occursin(string(word, " ("), split(shader(Float64), "fn item(")[1]) for word in ("loop", "if", "switch"))
end

# The functions of pairs are Julia functions too, so this needs no browser.
@testset "wgsl_precision in pairs: the digits of each function" begin
    pairs = ReactiveKernelsWGSL
    number = pairs.Pair32
    exact(x) = big(x.high) + big(x.low)
    off(x, y) = Float64(abs(exact(x) - y) / abs(y))
    for k in 1:500
        a, b = [ldexp(sin(1.3k + j), 7k * (j + 1) % 61 - 30) for j in (0, 1)]
        x, y = number(a), number(b)
        @test max(off(pairs.pair_add(x, y), exact(x) + exact(y)), off(pairs.pair_multiply(x, y), exact(x) * exact(y)),
            off(pairs.pair_divide(x, y), exact(x) / exact(y)), off(pairs.pair_root(pairs.pair_size(x), sqrt(abs(x.high))), sqrt(abs(exact(x))))) < 2.0^-44
    end
    for n in Int32[0, 1, -1, 65535, -65536, 16777217, 2147483582, 2147483583, 2147483584, typemax(Int32), typemin(Int32), typemin(Int32) + 1]
        @test pairs.pair_to_whole(pairs.pair_of_whole(n)) === n
    end
    @test [pairs.pair_to_unsigned(number(x)) for x in (2.9999999999, 16777217.0, 4294967295.0, 0.0)] == [2, 16777217, 4294967295, 0]
    @test pairs.pair_size(number(-0.0)) === number(0.0) && exact(pairs.pair_size(number(-0.1))) == -exact(number(-0.1))
    for name in keys(WQ_FUNCTIONS)
        functions = getfield(WQ_FUNCTIONS, name)
        T = NTuple{length(functions),Float64}
        far = let name = Val(name)
            (x, y, want) -> wq_distances(name, x, y, want)
        end
        items = [(x, y, map(f -> Float64(f(big(x), big(y))), functions)) for (x, y) in ((30 * abs(sin(1.7k)) + 0.01, 3 * abs(sin(2.3k + 1)) + 0.05) for k in 1:50)]
        report = wgsl_precision(wq_method(:far, far, [:x => Float64, :y => Float64, :want => T], T), items; pairs = true)
        @test isempty(report.failures) && maximum(r -> r.absolute, report.results) < 2e-13
    end
end

# A literal that one way chooses still has all its digits, and so has a sum in a loop.
function wq_kept(x, n)
    step = x > 0 ? 0.1 : 0.2
    sum, k = 0.0, 0
    while k < n
        sum += step
        k += 1
    end
    (; far = sum - 0.1 * n, whole = floor(Int, sum * 3.0000001), third = step * 3 - 0.3)
end
@testset "wgsl_source in pairs: other numbers, loops, whole numbers" begin
    x, n = [Inf, -Inf, 0.0, -0.0, 1.5, -200.0, 1e30, NaN], [1, -1, 123456789, -123456789, typemax(Int32), typemin(Int32), 0, 7]
    for pairs in (false, true)
        source = wgsl_source(wq_method(:edges, wq_edges, [:x => Float64, :n => Int], NTuple{18,Float64}), 1.0, 3; pairs)
        rk_wgsl_available(source) || continue
        got = rk_wgsl_evaluate(source, (; x, n), length(x))
        @test all(iszero, got["failures"])
        # In 32 bits a driver may ignore NaN; the last question had a wrong answer there.
        for k in (pairs ? (1:18) : (18:18))
            want = Float32[wq_edges(x[i], n[i])[k] for i in eachindex(x)]
            @test all(isequal(a, b) || isapprox(a, b; rtol = 3e-7) for (a, b) in zip(Float32.(got["r.$(k - 1)"]), want))
        end
    end
    output = @NamedTuple{far::Float64, whole::Int, third::Float64}
    source = wgsl_source(wq_method(:kept, wq_kept, [:x => Float64, :n => Int], output), 1.0, 1000; pairs = true)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x = [1.0, 2.0], n = [10, 1000]), 2)
        @test all(iszero, got["failures"])
        @test maximum(abs, got["r.far"]) < 1e-10 && maximum(abs, got["r.third"]) < 1e-14
        @test got["r.whole"] == [3, 300]
    end
end

# Two rates that nearly meet: the curve of the guide's first kernel, a result that is
# read back for the area, and an input that all items share.
@kernel wq_curve(ka::Float64, ke::Float64, v::Float64, times::Vector{Float64}) = begin
    curve = ka / (v * (ka - ke)) .* (exp.(-ke .* times) .- exp.(-ka .* times))
    area = sum((curve[k] + curve[k+1]) / 2 * (times[k+1] - times[k]) for k in 1:length(times)-1)
end
@testset "wgsl_source in pairs: a kernel whose rates nearly meet" begin
    times, want = collect(range(0.0, 30.0; length = 9)), (:curve, :area)
    single, double = map(pairs -> wgsl_source(wq_curve, 1.0, 0.1, 10.0, times; want, shared = (:v, :times), pairs), (false, true))
    @test !occursin("pair", single.shader) && !occursin("_low", string(single.layout))
    if rk_wgsl_available(double)
        ka, ke = fill(1.1, 6), [1.1 - 0.1^k for k in 1:6]
        # Rates that are equal to six digits leave 64 bits ten.
        kernel = prepare(wq_curve; want)
        native = [kernel(a, e, 0.7, times) for (a, e) in zip(ka, ke)]
        far(got, name, part) = maximum(abs.(got[name] .- part) ./ max.(abs.(part), 1e-30))
        curve, area = map(k -> reduce(vcat, x[k] for x in native), (1, 2))
        inputs = (; ka, ke, v = 0.7, times)
        got = rk_wgsl_evaluate(double, inputs, 6)
        @test far(got, "curve", curve) < 1e-7 && far(got, "area", area) < 1e-7
        @test far(rk_wgsl_evaluate(single, inputs, 6), "curve", curve) > 1e-3
        # The curve is not a result here: it stands in the item's storage.
        stored = wgsl_source(wq_curve, 1.0, 0.1, 10.0, times; want = :area, shared = (:v, :times), pairs = true)
        @test occursin("storage_f32[", stored.shader)
        @test far(rk_wgsl_evaluate(stored, inputs, 6), "area", area) < 1e-7
        # Numbers that come with 32 bits have no more.
        text = rk_wgsl_script(double, """
            const runner = await prepare(device), ka = Float32Array.of($(join(ka, ","))), ke = Float32Array.of($(join(ke, ",")));
            const run = async (ka, ke) => (await runner.run({ items: 6, inputs: { ka, ke, v: 0.7, times: $(rk_wgsl_literal(times)) } })).curve;
            const a = await run(ka, ke), b = await run(Float64Array.from(ka), Float64Array.from(ke));
            return String(a.every((x, k) => x === b[k]));""")
        @test text == "true"
        # Inputs that stay on the device keep their digits there, also when the others
        # change their size and with it the place of every second number.
        text = rk_wgsl_script(double, """
            const kept = await prepare(device), fresh = await prepare(device), same = [];
            const ka = [$(join(ka, ","))], ke = [$(join(ke, ","))], v = 0.7, times = $(rk_wgsl_literal(times));
            kept.keep({ ka, v });
            for (const [n, m] of [[9, 6], [9, 6], [5, 6], [9, 6], [9, 3]]) {
              const t = times.slice(0, n), given = { items: m, sizes: { curve: [n] } };
              const a = await kept.run({ ...given, inputs: m === 6 ? { ke, times: t } : { ka: ka.slice(0, m), ke: ke.slice(0, m), times: t } });
              const b = await fresh.run({ ...given, inputs: { ka: ka.slice(0, m), ke: ke.slice(0, m), v, times: t } });
              same.push(a.curve.length === n * m && a.curve.every((x, k) => x === b.curve[k]) && a.area.every((x, k) => x === b.area[k]));
            }
            return String(same);""")
        @test text == "true,true,true,true,true"
    end
end

# Random draws, lists of vectors and records have all the digits too: `rest` is what is
# left beside the values of 64 bits.
@kernel wq_cells(key::Int, rows::Vector{Vector{Float64}}, cells::Vector{@NamedTuple{low::Float64, n::Int}}, known::Vector{Float64}) = begin
    normals = random_normals(random_fold(key, 3), 0, 4)
    uniforms = random_uniforms(key, 0, 4)
    made::Vector{@NamedTuple{part::Float64, whole::Float64}} = [(part = c.low / 3, whole = c.low * c.n) for c in cells]
    lists::Vector{Vector{Float64}} = [[x / 7 for x in row] for row in rows]
    joined::Vector{Float64} = reduce(vcat, lists)
    ordered = sort(joined)
    values = [k <= 4 ? normals[k] : k <= 8 ? uniforms[k-4] : k <= 10 ? made[k-8].part - made[k-8].whole : ordered[k-10] for k in 1:13]
    rest = values .- known
end
@testset "wgsl_source in pairs: draws, lists, records" begin
    rows = [[[0.1, 0.7, 0.3], [0.2]], [[1.1], [0.9, 2.3, 0.4, 0.05]]]
    cells = [[(low = 0.1, n = 3), (low = 1.7, n = 5)], [(low = 0.3, n = 1), (low = 12.1, n = 2)]]
    known = [prepare(wq_cells; have = (:key, :rows, :cells), want = :values)(k, rows[k], cells[k]) for k in 1:2]
    source = wgsl_source(wq_cells, 1, rows[1], cells[1], known[1]; want = :rest, pairs = true)
    if rk_wgsl_available(source)
        records = (; low = [c.low for x in cells for c in x], n = [c.n for x in cells for c in x])
        got = rk_wgsl_evaluate(source, (; key = [1, 2], rows, cells = records, known = reduce(vcat, known)), 2; sizes = "{ rest: [13] }")
        @test all(iszero, got["failures"]) && maximum(abs, got["rest"]) < 1e-13
    end
    items = [(k, rows[k], cells[k], known[k]) for k in 1:2]
    exact, single = [wgsl_precision(wq_cells, items; want = :rest, pairs) for pairs in (true, false)]
    @test isempty(exact.failures) && only(exact.results).absolute < 1e-13
    @test isempty(single.failures) && 1e-9 < only(single.results).absolute < 1e-5
end

@testset "wgsl_precision in pairs: as far off as the shader" begin
    times, want = collect(range(0.0, 30.0; length = 9)), (:curve, :area)
    items = [(1.1, 1.1 - 0.1^k, 0.7, times) for k in 1:10]
    report = wgsl_precision(wq_curve, items[1:6]; want, pairs = true)
    @test all(r -> 0 < r.relative < 1e-7 && isempty(r.lost), report.results)
    # Rates that are equal to ten digits leave four of the pairs' fourteen.
    report = wgsl_precision(wq_curve, items; want, pairs = true)
    curve = first(report.results)
    @test 1e-6 < curve.relative < 1e-4 && curve.relative_at.item == 10
    @test report.steps[first(curve.lost).step].code in ("ka - ke", "exp(-ke * times[…]) - exp(-ka * times[…])")
    source = wgsl_source(wq_curve, items[1]...; want, shared = (:v, :times), pairs = true)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; ka = first.(items), ke = getindex.(items, 2), v = 0.7, times), 10)["curve"]
        kernel = prepare(wq_curve; want = :curve)
        native = reduce(vcat, kernel(x...) for x in items)
        off = maximum(abs(a - b) / max(abs(b), 1e-30) for (a, b) in zip(got, native) if a != b)
        @test off <= 3 * curve.relative && curve.relative <= 3 * off
    end
end
