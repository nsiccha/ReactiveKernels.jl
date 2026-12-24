module CppPushTests

# `push!` onto a vector the same body made (`src/cpp_growth.jl`). Each emitted
# kernel is compiled and compared with the native `prepare` of the same kernel,
# its errors with Julia's. A vector that a second name could reach is refused:
# the C++ handle would keep the old length. Static Enzyme gradients run when
# `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin (with clang++-21 and
# opt-21).

using ReactiveKernels, Test, Libdl, Enzyme
using ReactiveKernels: cpp_source, CppEmissionError

const BOTH = Pair{Symbol,Any}[]      # both runtimes
const PORTABLE = Pair{Symbol,Any}[]  # the exception runtime refuses a second name of an array
const REFUSED = Pair{Symbol,Any}[]
macro form(list, name, body)
    esc(quote
        @kernel $name(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
            result = begin
                $body
            end
        end
        push!($list, $(QuoteNode(name)) => $name)
    end)
end

@traceable function grown(v)
    out = Float64[]
    for x in v
        push!(out, x)
    end
    out
end
@traceable function positive(v)
    out = eltype(v)[]
    for x in v
        x > 0 && push!(out, x)
    end
    return out
end
@traceable ended(v, a) = begin
    out = copy(v)
    push!(out, a)
end
@traceable function returned(v, a)
    out = [a]
    isempty(v) && return push!(out, 2a)
    push!(out, v[1])
    out
end
@traceable same(v) = v

@form BOTH each grown(x)
@form BOTH filtered positive(x)
@form BOTH filtered_integers 1.0 .* positive(k .- 1)
@form BOTH last_value ended(x, 3.0)
@form PORTABLE returned_value vcat(returned(x, 4.0), returned(x[1:0], 5.0))
@form BOTH unless begin
    out = Float64[]
    for v in x
        v < 0 || push!(out, sqrt(v))
    end
    out
end
@form BOTH two_vectors begin
    low = Float64[]
    high = [100.0]
    for v in x
        if v < 0.5
            push!(low, v)
        else
            push!(high, v, 2.0 * v)
        end
    end
    vcat(low, high)
end
@form BOTH from_zeros begin
    out = zeros(n)
    for i in 1:3n
        push!(out, 1.0 * i)
    end
    out
end
@form BOTH from_comprehension begin
    out = [2.0 * v for v in x]
    for i in k
        push!(out, i)
    end
    out
end
@form BOTH from_broadcast begin
    out = x .+ 1.0
    push!(out, sum(out))
    push!(out, sum(out))
    out
end
# The entry is read before the vector moves.
@form BOTH running begin
    out = Float64[]
    for v in x
        push!(out, isempty(out) ? v : out[end] + v)
    end
    out
end
@form BOTH written begin
    out = Float64[]
    for (i, v) in enumerate(x)
        push!(out, v)
        out[1] = out[1] + i
        i > 2 && (out[i - 1] += out[i])
    end
    out
end
@form BOTH until_long begin
    out = Float64[]
    while length(out) < n + 5
        push!(out, length(out))
    end
    out
end
@form BOTH own_name begin
    out = Float64[]
    for v in x
        out = push!(out, v)
    end
    out
end
# A loop over the positions runs over those there were when it started.
@form BOTH positions begin
    out = copy(x)
    for i in eachindex(out)
        push!(out, 10.0 * out[i])
    end
    out
end
@form BOTH restarted begin
    out = Float64[]
    total = 0.0
    for v in x
        push!(out, v)
        if length(out) == 4
            total += sum(out)
            out = Float64[]
        end
    end
    push!(out, total)
    out
end
# Each pass frees its temporaries and keeps the block the vector moved to.
@form BOTH temporaries begin
    out = Float64[]
    for i in eachindex(x)
        head = x[1:i] .* 2.0
        push!(out, sum(head))
    end
    out
end
@form PORTABLE fresh_each_pass begin
    total = zeros(3)
    for j in 1:3
        out = Float64[]
        for i in eachindex(x)
            i % j == 0 && push!(out, x[i])
        end
        kept = out
        total[j] = sum(kept) + length(kept)
    end
    total
end
@form BOTH nested_loops begin
    out = Float64[]
    for i in eachindex(x)
        for j in 1:i
            part = x[j:i] .+ 1.0
            j % 2 == 1 && push!(out, sum(part))
        end
    end
    out
end
# Once the last `push!` has run, the vector is an ordinary array.
@form PORTABLE named_afterwards begin
    out = Float64[]
    for v in x
        push!(out, v)
    end
    other = out
    isempty(other) || (other[1] = 7.0)
    vcat(out, same(other))
end
@form BOTH computed_from begin
    out = Float64[]
    for v in x
        push!(out, v)
        scaled = out .* 2.0
        length(out) == 3 && push!(out, sum(scaled))
    end
    out
end
# An entry read at the position just appended, so no check can move before the loop.
@form BOTH read_back begin
    out = Float64[]
    total = 0.0
    for i in 1:length(x)
        push!(out, x[i])
        total += out[i] * out[end]
    end
    push!(out, total)
    out
end
@form BOTH copied_between begin
    out = [x[i] for i in 1:length(x)]
    push!(out, 1.0)
    kept = copy(out)
    push!(out, 2.0)
    isempty(x) || (out[1] = 9.0)
    vcat(kept, out)
end
@traceable doubled(v) = v .* 2.0
@traceable counted(v) = [1.0 * i for i in 1:length(v)]
@form BOTH from_calls begin
    out = doubled(x)
    other = counted(x)
    push!(out, 1.0)
    twice = doubled(out)
    push!(out, sum(twice))
    push!(other, 3.0)
    vcat(out, other)
end
@form BOTH own_blocks begin
    first_part = begin
        out = Float64[]
        for v in x
            push!(out, v)
        end
        out
    end
    second_part = let
        total = [0.5]
        push!(total, sum(first_part))
        total
    end
    vcat(first_part, second_part)
end
@form BOTH in_arms begin
    if n > 2
        out = Float64[]
        for v in x
            push!(out, v)
        end
    else
        out = [1.0]
        push!(out, 2.0)
    end
    out
end
# C++ leaves the order of operands open; Julia reads them from left to right.
@form BOTH operand_order begin
    out = copy(x)
    before = length(out) + (push!(out, 1.0); 10)
    after = (push!(out, 1.0); 10) + length(out)
    vcat([1.0 * before, 1.0 * after], [1.0 * length(out), (push!(out, 1.0); 5.0), 1.0 * length(out)])
end
@form BOTH ternary_statement begin
    out = Float64[]
    for v in x
        v > 0 ? push!(out, v) : nothing
    end
    out
end
@form PORTABLE chosen_value begin
    out = Float64[]
    n > 2 ? push!(out, 1.0) : out
end
@form BOTH flags begin
    out = Bool[]
    for v in x
        push!(out, v > 0.5)
    end
    x[out]
end
@form BOTH inexact begin
    out = Int64[]
    for v in x
        push!(out, v)
    end
    1.0 .* out
end
@form BOTH out_of_bounds begin
    out = Float64[]
    for i in k
        push!(out, x[i])
    end
    out
end

# A kernel refuses a statement that writes into an input; a function whose name
# does not say that it writes is found by the translation.
@traceable written_in_input_grown(x) = push!(x, 1.0)
@form REFUSED input_grown written_in_input_grown(x)
@traceable function written_in_renamed_input(x)
    out = x
    push!(out, 1.0)
    out
end
@form REFUSED renamed_input written_in_renamed_input(x)
@form REFUSED other_name begin
    a = zeros(n)
    out = a
    push!(out, 1.0)
    vcat(a, out)
end
@form REFUSED named_before begin
    out = Float64[]
    other = out
    push!(out, 1.0)
    other
end
@form REFUSED named_in_loop begin
    out = Float64[]
    other = Float64[]
    for v in x
        push!(out, v)
        other = out
    end
    other
end
@form REFUSED named_by_call begin
    out = Float64[]
    other = same(out)
    push!(out, 1.0)
    other
end
@form REFUSED in_tuple begin
    out = Float64[]
    pair = (out, 1.0)
    push!(out, 1.0)
    pair[1]
end
@form REFUSED named_by_let begin
    out = Float64[]
    let other = out
        push!(out, 1.0)
        [sum(other)]
    end
end
@form REFUSED named_in_expression begin
    out = Float64[]
    [1.0 * length(other = out)] |> sum
    push!(out, 1.0)
    other
end
@form REFUSED two_names_at_once begin
    other = (out = Float64[])
    push!(out, 1.0)
    other
end
@form REFUSED chosen begin
    out = Float64[]
    other = n > 1 ? out : zeros(2)
    push!(out, 1.0)
    other
end
@form REFUSED viewed begin
    out = zeros(3)
    head = view(out, 1:2)
    push!(out, 1.0)
    out[1] = 2.0
    [sum(head)]
end
@form REFUSED captured begin
    out = zeros(1)
    count = () -> length(out)
    push!(out, 1.0)
    [1.0 * count()]
end
@form REFUSED pushed_in_function begin
    out = Float64[]
    add = v -> push!(out, v)
    add(1.0)
    out
end
@traceable add_to(v, a) = push!(v, a)
@form REFUSED pushed_argument begin
    out = Float64[]
    add_to(out, 1.0)
    out
end
@form REFUSED loop_over_itself begin
    out = copy(x)
    for v in out
        v > 100 && push!(out, v)
    end
    out
end
@form REFUSED enumerated_itself begin
    out = copy(x)
    for (i, v) in enumerate(out)
        i > 100 && push!(out, v)
    end
    out
end
@form REFUSED inside_expression begin
    out = Float64[]
    total = length(push!(out, 1.0))
    [1.0 * total]
end
@form REFUSED vector_of_vectors begin
    rows = Vector{Float64}[]
    push!(rows, x)
    rows[1]
end
@form REFUSED appended begin
    out = Float64[]
    append!(out, x)
    out
end

# Growth, reads while the vector grows and temporaries freed in the same loop.
@kernel growth_loss(x::Vector{Float64}, n::Int64) = begin
    result = begin
        kept = positive(x)
        running = Float64[]
        for i in eachindex(x)
            push!(running, isempty(running) ? x[i] : running[end] * 0.5 + sum(abs2, x[1:i]))
        end
        total = 0.0
        for j in 1:n
            part = Float64[]
            for i in eachindex(x)
                i % j == 0 && push!(part, x[i] * j)
            end
            total += sum(part)^2
        end
        sum(abs2, kept) + sum(sin.(running)) + total
    end
end

const X = [-1.25, 0.25, 0.75, 2.0, 1.0, -0.5]
const CASES = [(X, 3, [3, 1, 1]), (X, 3, [2, 1]), (X, 3, Int64[]), (X, 3, [4, 7]), (X, 3, [0]),
               ([1.0, 2.0], 1, [2, 1]), ([2.0, -3.0, 4.0, 5.0, 6.0], 2, [5]), (Float64[], 0, Int64[]),
               (Float64[], 0, [1])]

status_of(::BoundsError) = 3
status_of(::InexactError) = 7
status_of(err) = throw(err)

const CHECKED = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::out_of_range&) { return 3; }
  catch (const std::domain_error&) { return 7; }
  catch (...) { return 99; }
}
"""
checked(name) = """
extern "C" int checked_$name(const double* x, int64_t nx, int64_t n, const int64_t* k, int64_t nk,
                             double* out, int64_t capacity, int64_t* length) {
  return rk_checked([&] { *length = $name(x, nx, n, k, nk, out, capacity); });
}
"""

function compiled(f, sources; flags = String[])
    compiler = Sys.which("c++")
    mktempdir() do dir
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(name -> Libdl.dlsym(handle, name))
        finally
            Libdl.dlclose(handle)
        end
    end
end

function entry(fn, x, n, k)
    out, len = fill(-99.0, 256), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   x, length(x), n, k, length(k), out, 256, len)
    status, status == 0 ? out[1:len[]] : nothing
end

@testset "C++ push!" begin
    @testset "refused: $name ($runtime)" for (name, spec) in REFUSED, runtime in (:portable, :exceptions)
        @test_throws CppEmissionError cpp_source(spec; want = :result, name, runtime)
    end
    @test_throws "`other` may share the storage of `out`, which `push!` still lengthens; assign it a copy" cpp_source(
        named_before; want = :result, name = :named_before)
    @test_throws "`push!` lengthens `out`, so it must hold a new vector of its own" cpp_source(
        other_name; want = :result, name = :other_name, runtime = :portable)
    @test_throws "`push!` is translated as a statement of its own" cpp_source(
        pushed_argument; want = :result, name = :pushed_argument)

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end

    @testset "values and errors ($runtime)" for (runtime, forms) in ((:portable, [BOTH; PORTABLE]), (:exceptions, BOTH))
        portable = runtime === :portable
        sources = [cpp_source(spec; want = :result, name, runtime) for (name, spec) in forms]
        portable || push!(sources, CHECKED, (checked(name) for (name, _) in forms)...)
        compiled(sources; flags = portable ? ["-fno-exceptions", "-Wall", "-Werror"] : String[]) do symbol
            @testset "$name" for (name, spec) in forms
                native, fn = prepare(spec; want = :result), symbol(portable ? name : Symbol(:checked_, name))
                for (x, n, k) in CASES
                    expected = try native(copy(x), n, k) catch err; err end
                    status, value = entry(fn, x, n, k)
                    same = expected isa Exception ? status == status_of(expected) : status == 0 && isequal(value, expected)
                    same || @info "C++ and native differ" runtime name x n k expected status value
                    @test same
                end
            end
        end
    end

    # Each move doubles the block, so appending `n` entries allocates about
    # log2(n) times and writes a bounded number of entries for each.
    @testset "growth costs linear time" begin
        counting = """
        extern "C" int64_t counted(int64_t n, int64_t* moves) {
          rk_cpp::context ctx{0, nullptr, nullptr}; rk_cpp::array<double> a{nullptr, 0}; int64_t copied = 0;
          for (int64_t i = 0; i < n; ++i) {
            const double* before = a.data; rk_cpp::push(ctx, a, 1.0);
            if (a.data != before) { ++*moves; copied += a.n - 1; }
          }
          rk_cpp::release(ctx); return ctx.error ? -1 : copied;
        }
        """
        compiled([cpp_source(each; want = :result, name = :each, runtime = :portable), counting]) do symbol
            for n in (1, 4, 5, 1000, 1 << 20)
                moves = Ref(Int64(0))
                copied = ccall(symbol(:counted), Int64, (Int64, Ref{Int64}), n, moves)
                @test 0 <= copied <= 2n
                @test moves[] <= 1 + ceil(Int, log2(n))
            end
        end
    end

    @testset "static Enzyme gradients" begin
        plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
        clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
        opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
        if !isfile(plugin) || clang === nothing || opt === nothing
            @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        else
            mktempdir() do dir
                unit, primal, reverse, library =
                    (joinpath(dir, f) for f in ("unit.cpp", "unit.ll", "unit.bc", "unit." * Libdl.dlext))
                write(unit, cpp_source(growth_loss; want = :result, name = :growth_loss, runtime = :portable, gradient = :x))
                run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $unit -o $primal`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end $primal -o $reverse`)
                run(`$clang -O2 -shared -fPIC $reverse -o $library`)
                handle = Libdl.dlopen(library)
                try
                    native = prepare(growth_loss; want = :result)
                    for (x, n) in ((X, 3), ([1.0, 2.0], 1), ([0.1 * i - 2.0 for i in 1:70], 4), (Float64[], 2))
                        expected = zero(x)
                        Enzyme.autodiff(Reverse, Const(native), Active, Duplicated(copy(x), expected), Const(n))
                        value, slopes = Ref(NaN), fill(NaN, length(x))
                        status = ccall(Libdl.dlsym(handle, :growth_loss_gradient), Cint,
                                       (Ptr{Float64}, Int64, Int64, Ref{Float64}, Ptr{Float64}),
                                       x, length(x), n, value, slopes)
                        @test status == 0 && value[] ≈ native(x, n)
                        @test slopes ≈ expected
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
