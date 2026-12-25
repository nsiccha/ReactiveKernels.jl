module ProcedureKernelsPrintedTests

# Methods made of kernels as one C++ function each, through `KernelSpec`: what a
# compiled function returns for every input, against `interpret`. Cut methods
# are entered as their driver enters them. The methods with mapped kernels also
# run in JAX as one kernel, and one is differentiated natively and in JAX.

using ReactiveKernels, ReactiveKernelsCpp
using ReactiveKernels: cpp_entry
using ReactiveKernels.Procedures
using DifferentiationInterface: AutoEnzyme
import Enzyme
using Test

include("jax_python.jl")

const V, M, F = Vector{Float64}, Matrix{Float64}, Float64
k(spec; options...) = KernelCallee(spec; options...)

@kernel moved(x::V, g::V, h::F) = begin
    y = x .+ h .* g
end
@kernel size_of(x::V) = begin
    s = sum(abs2, x)
end
@kernel below(s::F, limit::F) = begin
    ok = s < limit
end
@kernel pack(x::V, s::F) = begin
    pair = (2 .* x, s + 1)
end
@kernel use(pair::Tuple{V,F}, h::F) = begin
    z = pair[1] .* (pair[2] * h)
end
@kernel quadratic(q::V, precision::V) = begin
    scaled = precision .* q
    value = -sum(q .* scaled) / 2
    gradient = -scaled
end
@kernel weighted(x::F, weight::F) = begin
    product = x * weight
end

const SLOPE = External(:slope; inputs = (V,), outputs = (V,))
const RESCALE = External(:rescale; inputs = (V, F), outputs = (F,))
const GIVEN = (; slope = x -> -x, rescale = (x, h) -> h * x[1] / 2)

# One open call in a loop, and one in a branch of it.
const TWO_CALLS = Procedure(:two_calls; inputs = [:x => V, :h => F, :limit => F, :n => Int], outputs = (:x, :h), types = (; ok = Bool),
    body = [Repeat(:n, [Call(:g, SLOPE, :x), Call(:x, k(moved), (:x, :g, :h)), Call(:s, k(size_of), :x),
        Call(:ok, k(below), (:s, :limit)), If(:ok, [Call(:h, RESCALE, (:x, :h))], Step[])])])
# A call in the test of a `while`.
const ASKING = Procedure(:asking; inputs = [:x => V, :h => F, :limit => F], outputs = (:x, :s), types = (; ok = Bool),
    body = [Call(:s, k(size_of), :x), While([Call(:g, SLOPE, :x), Call(:s, k(size_of), :g), Call(:small, k(below), (:limit, :s)), Assign(:ok, :small)],
        :ok, [Call(:x, k(moved), (:x, :g, :h))])])
# A tuple that is made before the call and read after it.
const KEEPS_TUPLE = Procedure(:keeps_tuple; inputs = [:x => V, :h => F, :n => Int], outputs = (:x, :s),
    body = [Call(:s, k(size_of), :x), Repeat(:n, [Call(:s, k(size_of), :x), Call(:pair, k(pack), (:x, :s)),
        Call(:g, SLOPE, :x), Call(:y, k(use), (:pair, :h)), Call(:x, k(moved), (:y, :g, :h))])])
# A mapped kernel with an input that is the same for all, one whose results
# replace what it maps, and a map over a map.
const GRADIENT = k(quadratic; want = (:value, :gradient))
const COLUMNS = Procedure(:columns; inputs = [:q => M, :precision => V, :n => Int], outputs = (:values, :q),
    body = [Call((:values, :g), Mapped(GRADIENT; mapped = (true, false)), (:q, :precision)),
        Repeat(:n, [Call((:values, :q), Mapped(GRADIENT; mapped = (true, false)), (:q, :precision))])])
const TWO_MAPPED = Procedure(:two_mapped; inputs = [:x => M, :g => M, :h => V], outputs = (:x, :s),
    body = [Call(:x, Mapped(k(moved); mapped = (true, true, true)), (:x, :g, :h)), Call(:s, Mapped(k(size_of); mapped = (true,)), :x)])
const MAPPED_TWICE = Procedure(:mapped_twice; inputs = [:x => M, :weights => V], outputs = (:x, :first),
    body = [Call(:x, Mapped(Mapped(k(weighted); mapped = (true, true)); mapped = (true, false)), (:x, :weights)),
        Literal(:one, 1), ReadSlice(:first, :x, :one; dimension = 2)])

# Several passes add to one entry, one column and one row.
@kernel passes(bin::Vector{Int}) = begin
    n = length(bin)
end
const BINNED = Procedure(:binned; inputs = [:sums => V, :columns => M, :rows => M, :bin => Vector{Int}, :values => M],
    outputs = (:sums, :columns, :rows),
    body = [Call(:n, k(passes), :bin), Repeat(:n, [ReadSlice(:j, :bin, :i; dimension = 1), ReadSlice(:v, :values, :i; dimension = 2),
        Call(:s, k(size_of), :v), ReplaceSlice(:sums, :sums, :j, :s; dimension = 1, add = true),
        ReplaceSlice(:columns, :columns, :j, :v; dimension = 2, add = true), ReplaceSlice(:rows, :rows, :j, :v; dimension = 1, add = true)]; index = :i)])
# Columns that several passes replace: the rounds `run_together` runs them in.
@kernel halfway(m::V, v::V) = begin
    next = (m .+ v) ./ 2
end
const MOVED = Procedure(:moved; inputs = [:means => M, :bin => Vector{Int}, :values => M, :n => Int], outputs = :means,
    body = [Repeat(:n, [ReadSlice(:j, :bin, :i; dimension = 1), ReadSlice(:m, :means, :j; dimension = 2),
        ReadSlice(:v, :values, :i; dimension = 2), Call(:m, k(halfway), (:m, :v)),
        ReplaceSlice(:means, :means, :j, :m; dimension = 2)]; index = :i)])
# Kernels written as comprehensions, one with a helper function, and an array
# with three axes between them.
@traceable near(a, b) = a == b ? 1.0 : 0.25
@kernel squares(x::V) = begin
    table = [x[i] * near(i, j) + x[j] for i in 1:length(x), j in 1:length(x)]
    pages = [table[i, j] * e for i in 1:length(x), j in 1:length(x), e in 1:2]
end
@kernel folded(table::M, page::M, pages::Array{F,3}) = begin
    y = [sum(table[i, :]) + page[i, 1] - pages[i, 1, 2] for i in 1:size(table, 1)]
end
const LISTED = Procedure(:listed; inputs = [:x => V, :n => Int], outputs = (:x, :n),
    body = [Repeat(:n, [Call((:table, :pages), k(squares; want = (:table, :pages)), :x), ReadSlice(:page, :pages, :e; dimension = 3),
        ReplaceSlice(:pages, :pages, :e, :table; dimension = 1, add = true), Call(:x, k(folded), (:table, :page, :pages))]; index = :e)])
const TO_LIST = [([0.5, -0.25], n) for n in (2, 0)]
# A column that is read, and used after another column is replaced: it is a copy.
const SHIFTED = Procedure(:shifted; inputs = [:x => M, :from => Int, :to => Int], outputs = (:x, :s),
    body = [ReadSlice(:column, :x, :from; dimension = 2), ReadSlice(:other, :x, :to; dimension = 2),
        ReplaceSlice(:x, :x, :from, :other; dimension = 2, add = true), Call(:s, k(size_of), :column)])
const TO_MOVE = [([1.0 2 3; 4 5 6], [2, 2, 1, 2], [1.0 2 3 4; 5 6 7 8], n) for n in (4, 0)]
const TO_BIN = ([0.5, 0.0, 1.0], ones(2, 3), zeros(3, 2), [1, 3, 1, 1], [1.0 2 3 4; 5 6 7 8])

# Kernels whose statement is a sum over an index, which Julia compiles itself:
# with a start value, over two indices, and over two with a condition. Each
# method returns `x` as well: the C++ entry of one number takes its arguments
# one by one, and the program below passes records.
@kernel scaled_sum(x::V, w::F, start::F) = begin
    total = sum(w * x[i]^2 for i in eachindex(x); init = start)
end
@kernel pair_sum(x::V) = begin
    total = sum(x[i] * i * x[j] for i in eachindex(x), j in eachindex(x); init = 0.0)
end
@kernel ordered_sum(x::V) = begin
    total = sum(x[i] * x[j] for i in eachindex(x), j in eachindex(x) if i < j; init = 0.0)
end
const REDUCED = Procedure(:reduced; inputs = [:x => V, :w => F, :start => F, :n => Int], outputs = (:start, :x),
    body = [Repeat(:n, [Call(:start, k(scaled_sum), (:x, :w, :start))])])
const PAIRS = Procedure(:pairs; inputs = [:x => V], outputs = (:total, :x), body = [Call(:total, k(pair_sum), :x)])
const ORDERED = Procedure(:ordered; inputs = [:x => V], outputs = (:total, :x), body = [Call(:total, k(ordered_sum), :x)])

# A map around a method with a loop, whose number of passes is mapped.
@kernel plus(total::F, entry::F) = begin
    sum_so_far = total + entry
end
@kernel two_sums(a::V, b::V) = begin
    total = sum(a) + sum(b)
end
const UPTO = Procedure(:upto; inputs = [:x => V, :n => Int], outputs = :total,
    body = [Literal(:total, 0.0), Repeat(:n, [ReadSlice(:entry, :x, :k; dimension = 1), Call(:total, k(plus), (:total, :entry))]; index = :k)])
# The same with a loop over all entries and a branch: JAX takes no reverse-mode
# derivative of a loop whose number of passes is data.
@kernel entries(x::V) = begin
    many = length(x)
end
@kernel within(k::Int, n::Int) = begin
    ok = k <= n
end
const BOUNDED = Procedure(:bounded; inputs = [:x => V, :n => Int], outputs = :total, types = (; ok = Bool),
    body = [Literal(:total, 0.0), Call(:many, k(entries), :x), Repeat(:many, [Call(:ok, k(within), (:k, :n)),
        If(:ok, [ReadSlice(:entry, :x, :k; dimension = 1), Call(:total, k(plus), (:total, :entry))], Step[])]; index = :k)])
const SUMMED = Procedure(:summed; inputs = [:x => M, :g => M, :h => V, :counts => Vector{Int}], outputs = :total,
    body = [Call(:y, Mapped(k(moved); mapped = (true, true, true)), (:x, :g, :h)), Call(:s, Mapped(k(size_of); mapped = (true,)), :y),
        Literal(:one, 1), ReadSlice(:first, :y, :one; dimension = 2),
        Call(:totals, Mapped(k(KernelSpec(BOUNDED)); mapped = (false, true)), (:first, :counts)), Call(:total, k(two_sums), (:s, :totals))])
const COUNTED = Procedure(:counted; inputs = [:x => V, :counts => Vector{Int}], outputs = (:totals, :x),
    body = [Call(:totals, Mapped(k(KernelSpec(UPTO)); mapped = (false, true)), (:x, :counts))])
const SUMMED_SLOPE = ad_value_and_gradient_kernel(KernelSpec(SUMMED), AutoEnzyme(); active = :x, want = :result)
@kernel summed_slope(x::M, g::M, h::V, counts::Vector{Int}) = begin
    (total, slope) = SUMMED_SLOPE(x, g, h, counts)
end

# --- running C++ ----------------------------------------------------------------

c_type(::Type{Int}) = "int64_t"
c_type(::Type{Float64}) = "double"
initial(x::Number, arrays) = repr(x)
initial(x::Tuple, arrays) = string("{", join((initial(y, arrays) for y in x), ", "), "}")
function initial(x::AbstractArray, arrays)
    push!(arrays, "const $(c_type(eltype(x))) a$(length(arrays) + 1)[] = {$(join(isempty(x) ? ["0"] : repr.(vec(x)), ", "))};")
    string("{a", length(arrays), ", ", join(size(x), ", "), "}")
end
# Room for a result, and the lines that print it: its sizes, then its entries.
function received(path, x::AbstractArray, lines, prints)
    name = string("out", length(lines) + 1)
    push!(lines, "double $name[64]; $path = {$name, 64};")
    sizes = x isa AbstractMatrix ? ["$path.rows", "$path.cols"] : ["$path.length"]
    foreach(s -> push!(prints, "std::printf(\" %d\", (int)$s);"), sizes)
    push!(prints, "for (int i = 0; i < $(join("(int)" .* sizes, " * ")); ++i) std::printf(\" %.17g\", $name[i]);")
end
received(path, x::Number, lines, prints) = push!(prints, "std::printf(\" %.17g\", (double)$path);")
received(path, x::Tuple, lines, prints) = foreach(i -> received("$path.item_$i", x[i], lines, prints), eachindex(x))
flat(x::Number) = [Float64(x)]
flat(x::AbstractArray) = Float64[size(x)...; vec(x)]
flat(x::Union{Tuple,NamedTuple}) = reduce(vcat, map(flat, values(x)))

# The status and the results of one compiled function per procedure, for each of its inputs.
function cpp_runs(cases)
    sources, main = String[], IOBuffer()
    for (name, p, inputs, expected) in cases
        push!(sources, string(cpp_entry(KernelSpec(p); want = :result, name).source))
        for (given, e) in zip(inputs, expected)
            arrays, lines, prints = String[], String[], String[]
            values_in = initial(given, arrays)
            e isa NamedTuple ? foreach(n -> received("r.rk_result.rk_$n", e[n], lines, prints), keys(e)) :
                e === nothing || received("r.rk_result", e, lines, prints)
            println(main, "  { ", join(arrays, " "), "\n    $(name)_inputs in = $values_in; $(name)_outputs r = {}; ",
                join(lines, " "), "\n    std::printf(\"%d\", (int)$name(&in, &r)); ", join(prints, " "), " std::printf(\"\\n\"); }")
        end
    end
    mktempdir() do dir
        file = joinpath(dir, "unit.cpp")
        write(file, "#include <cstdio>\n", join(sources, "\n"), "\nint main() {\n", String(take!(main)), "}\n")
        run(`c++ -std=c++17 -O1 -fno-exceptions $file -o $(joinpath(dir, "unit"))`)
        [parse.(Float64, split(line)) for line in eachline(`$(joinpath(dir, "unit"))`)]
    end
end

# Every entry of a cut method while its driver runs it, and what it returned.
function entries_of(c, inputs)
    entries, returned = Tuple[], Any[]
    for arguments in inputs
        result = run_cut(c, GIVEN, arguments...) do given...
            push!(entries, given)
            push!(returned, interpret(c.procedure, given...))
            last(returned)
        end
        @test flat(result) ≈ flat(interpret(c === CUT_ASKING ? ASKING : c === CUT_TUPLE ? KEEPS_TUPLE : TWO_CALLS, arguments...; externals = GIVEN))
    end
    entries, returned
end
const CUT_TWO, CUT_ASKING, CUT_TUPLE = cut_at(TWO_CALLS, :slope, :rescale), cut_at(ASKING, :slope), cut_at(KEEPS_TUPLE, :slope)

# JAX gives a matrix row by row, and the fields of a record by name.
rows(x::Number) = [Float64(x)]
rows(x::AbstractMatrix) = Float64.(vec(permutedims(x)))
rows(x::AbstractVector{<:Number}) = Float64.(x)
rows(x::NamedTuple) = rows(Dict(String(n) => v for (n, v) in pairs(x)))
rows(x::AbstractDict) = reduce(vcat, [rows(last(entry)) for entry in sort!(collect(x); by = string ∘ first)])
rows(x) = reduce(vcat, map(rows, collect(x)))

@testset "methods made of kernels as printed code" begin   # one set, so that both parts always run
@testset "methods made of kernels in C++" begin
    x = [1.0, -0.5]
    cases = Any[]
    for (name, c, inputs) in ((:two_calls, CUT_TWO, [(x, 0.1, 5.0, 3), (x, 0.4, 1.0, 4), (x, 0.1, 5.0, 0)]),
            (:asking, CUT_ASKING, [(x, 0.5, 0.01), (x, 0.5, 10.0)]), (:keeps_tuple, CUT_TUPLE, [(x, 0.1, 3), (x, 0.1, 0)]))
        entries, returned = entries_of(c, inputs)
        push!(cases, (name, c.procedure, entries, returned))
        push!(cases, (Symbol(name, :_in_place), update_in_place(c.procedure), entries, returned))
    end
    q, precision = [1.0 2 -1; 3 4 0.5], [1.0, 0.5]
    for (p, inputs) in ((COLUMNS, [(q, precision, 0), (q, precision, 3), (q[:, 1:1], precision, 1)]),
            (TWO_MAPPED, [(q, -q, [0.1, 0.2, 0.3])]), (MAPPED_TWICE, [(q, precision)]), (SUMMED, [(q, -q, [0.1, 0.2, 0.3], [1, 2, 0, 2])]), (COUNTED, [([1.0, 2.0, 3.0], [1, 3, 2])]),
            (BINNED, [TO_BIN]), (SHIFTED, [(q, 1, 3)]), (LISTED, TO_LIST), (run_together(MOVED), TO_MOVE),
            (REDUCED, [([1.0, 2.0, 3.0], 0.5, 4.0, 2), (Float64[], 0.5, 4.0, 1)]), (PAIRS, [([1.0, 2.0, 3.0],)]),
            (ORDERED, [([1.0, 2.0, 3.0],), (Float64[],)]))
        expected = [interpret(p, given...) for given in inputs]
        @test all(((given, e),) -> prepare(KernelSpec(p); type_stability = :error)(given...) == e, zip(inputs, expected))
        push!(cases, (p.name, p, inputs, expected))
    end
    @test [interpret(run_together(MOVED), given...) for given in TO_MOVE] == [interpret(MOVED, given...) for given in TO_MOVE]
    # No slice, and slices of different numbers: refused by both.
    none, uneven = (zeros(2, 0), precision, 1), (q, -q, [0.1, 0.2])
    @test_throws MAPPED_EMPTY.message prepare(KernelSpec(COLUMNS))(none...)
    @test_throws MAPPED_LENGTHS.message prepare(KernelSpec(TWO_MAPPED))(uneven...)
    push!(cases, (:columns_none, COLUMNS, [none], [nothing]), (:two_mapped_uneven, TWO_MAPPED, [uneven], [nothing]))

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed to run the methods"
    else
        rows = Iterators.Stateful(cpp_runs(cases))
        @testset "$name" for (name, _, inputs, expected) in cases
            for e in expected
                row = popfirst!(rows)
                e === nothing ? (@test row[1] != 0) : (@test row[1] == 0 && row[2:end] ≈ flat(e))
            end
        end
        @test isempty(rows)
    end
end

@testset "methods with mapped kernels as one kernel in JAX, and a derivative" begin
    q, precision, h, counts = [1.0 2 -1; 3 4 0.5], [1.0, 0.5], [0.1, 0.2, 0.3], [1, 2, 0, 2]
    y = q .- q .* h'
    @test interpret(COUNTED, [1.0, 2.0, 3.0], [1, 3, 2]).totals == [1.0, 6.0, 3.0]
    total, slope = sum(abs2, y) + sum(sum(y[1:n, 1]; init = 0.0) for n in counts), 2 .* y .+ [3.0 0 0; 2 0 0]
    @test all(prepare(summed_slope; want = (:total, :slope))(q, -q, h, counts) .≈ (total, slope))
    if rk_jax_available()
        @testset "$(p.name)" for (p, given) in ((COLUMNS, (q, precision, 2)), (TWO_MAPPED, (q, -q, h)), (MAPPED_TWICE, (q, precision)),
                (COUNTED, ([1.0, 2.0, 3.0], [1, 3, 2])), (BINNED, TO_BIN), (SHIFTED, (q, 1, 3)), (LISTED, first(TO_LIST)),
                (REDUCED, ([1.0, 2.0, 3.0], 0.5, 4.0, 2)), (PAIRS, ([1.0, 2.0, 3.0],)), (ORDERED, ([1.0, 2.0, 3.0],)))
            @test rows(rk_jax_evaluate(jax_source(KernelSpec(p)), "kernel", given).value) ≈ rows(interpret(p, given...))
        end
        got = rk_jax_evaluate(jax_source(summed_slope; want = (:total, :slope)), "kernel", (q, -q, h, counts)).value
        @test rows(got) ≈ rows((total, slope))
    else
        @test_skip "RK_JAX_PYTHON is not set"
    end
end
end

end
