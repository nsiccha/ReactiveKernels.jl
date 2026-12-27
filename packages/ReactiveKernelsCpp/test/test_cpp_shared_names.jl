module CppSharedNamesTests
# Ordinary Julia helpers that write an array and return it, and tuples that hold
# arrays, in both C++ runtimes (snag `export-the-ordin-f7d06329`). After
# `v = fill_plus_one!(out, x)` both names hold one array in Julia, so a write
# through either is read through both. The portable runtime's arrays are handles.
# In the exception runtime `v` is a C++ reference (`src/cpp_aliases.jl`), and a
# program whose sharing is not known while translating is refused; none may read
# an old value or freed storage. Every program runs under the sanitizers the
# compiler has and is compared with the Julia function itself.
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError, cpp_library, cpp_library_tools
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

const V = Vector{Float64}
const SHARED = Pair{Symbol,Any}[]     # both runtimes translate it
const PORTABLE = Pair{Symbol,Any}[]   # the exception runtime refuses it
macro program(list, f)
    name = Symbol(:shared_, f)
    esc(quote
        @kernel $name(x::V) = begin
            result = $f(x)
        end
        push!($list, $(QuoteNode(f)) => $name)
    end)
end

# --- helpers that return what they were given ---
@traceable function fill_plus_one!(out, x)
    for k in eachindex(x)
        out[k] = x[k] + 1
    end
    out
end
@traceable function first_plus_one!(out, x)
    out[1] = x[1] + 1
    out
end
@traceable same(a) = a
@traceable copied(a) = copy(a)
@traceable function by_sign!(out, x)
    if x[1] > 5
        out[1] = 1.0
        return out
    elseif x[1] > 0
        out[1] = 2.0
        return out
    end
    out[1] = 3.0
    return out
end
@traceable function or_throws!(out, x)
    x[1] == 9.0 ? throw(ArgumentError("nine")) : out
end
@traceable function nested!(out, x)
    v = fill_plus_one!(out, x)
    v[1] += 10
    v
end

@traceable function aliased(x)
    out = similar(x, length(x))
    v = first_plus_one!(out, x)
    out[1] = out[1] + x[1]
    out[1] + v[1]
end
@traceable function written_through_the_second(x)
    out = zeros(length(x))
    v = fill_plus_one!(out, x)
    v[1] = v[1] * 3
    out[1] + 100 * v[1]
end
@traceable function returned_on_every_path(x)
    out = zeros(length(x))
    v = by_sign!(out, x)
    v[1] *= 7
    out[1]
end
@traceable function through_three_calls(x)
    out = zeros(length(x))
    v = same(by_sign!(same(out), x))
    v[1] *= 7
    out[1]
end
@traceable function nested_helpers(x)
    out = zeros(length(x))
    v = nested!(out, x)
    out[1] *= 2
    v[1]
end
@traceable function or_throws(x)
    out = zeros(length(x))
    v = or_throws!(out, x)
    v[1] = 4.0
    out[1]
end
@traceable function copy_keeps_the_old(x)
    out = zeros(length(x))
    v = copied(out)
    out[1] = 4.0
    v[1] + 10 * out[1]
end
@traceable function plain_second_name(x)
    out = copy(x)
    v = out
    v[1] = 50.0
    out[1] + v[1]
end
@traceable function chained(x)
    a = b = zeros(length(x))
    a[1] = 1.0
    b[1] + 10 * a[1]
end
@traceable function returned_to_its_own_name(x)
    out = copy(x)
    for i in 1:3
        out = first_plus_one!(out, out)
    end
    out[1]
end
@traceable function second_name_in_a_loop(x)
    out = copy(x)
    for i in 1:3
        v = first_plus_one!(out, x)
        v[1] += out[1]
    end
    out[1]
end
@traceable function both_ways(x)
    out = copy(x)
    v = same(out)
    first_plus_one!(v, out)
    first_plus_one!(out, v)
    v[1] + out[1]
end
@traceable function value_of_a_block(x)
    a = zeros(length(x))
    c = begin
        a[1] = 1.0
        a
    end
    c[1] += 5.0
    a[1]
end
@traceable function either_arm_the_same(x)
    a = zeros(length(x))
    v = x[1] > 0 ? a : a
    v[1] = 4.0
    first_plus_one!(x[1] > 0 ? a : v, x)
    a[1]
end
@traceable function given_a_new_array(x)
    v = first_plus_one!(zeros(length(x)), x)
    v[1] += 1
    v[1]
end
@traceable function identity_test(x)
    out = zeros(length(x))
    v = same(out)
    (v === out ? 1.0 : 2.0) + (copied(out) === out ? 10.0 : 20.0)
end
@traceable function view_through_a_name(x)
    out = copy(x)
    w = view(out, 1:1)
    g = view(out, [1, 1])
    v = same(out)
    s = sum(g)
    v[1] = 8.0
    w[1] + sum(g) + 100 * s
end
@traceable function matrix(x)
    A = zeros(2, length(x))
    B = same(A)
    B[2, 1] = x[1]
    sum(A) + A[2, 1]
end
for f in (:aliased, :written_through_the_second, :returned_on_every_path, :through_three_calls, :nested_helpers,
          :or_throws, :copy_keeps_the_old, :plain_second_name, :chained, :returned_to_its_own_name,
          :second_name_in_a_loop, :both_ways, :value_of_a_block, :either_arm_the_same, :given_a_new_array,
          :identity_test, :view_through_a_name, :matrix)
    @eval @program SHARED $f
end

# --- tuples that hold arrays ---
@traceable function first_count_plus_one(x)
    y = similar(x, length(x))
    for k in eachindex(x)
        y[k] = x[k] + 1
    end
    (x[1], length(x), y)
end
@traceable first_of(t) = t[1]
@traceable function write_second!(t)
    t[2][1] = 9.0
    t
end
@traceable function tuple_by_sign(x)
    y = x .* 2
    x[1] > 0 && return (1.0, y)
    (2.0, y .+ 1)
end
@traceable function tuple_read(x)
    t = first_count_plus_one(x)
    t[1] + 10 * t[2] + 100 * sum(t[3])
end
@traceable function tuple_unpacked(x)
    t = first_count_plus_one(x)
    a, n, y = t
    y[1] += 1
    t[3][1] + 10 * y[1] + a + n
end
@traceable function tuple_written(x)
    t = first_count_plus_one(x)
    t[3][1] = 7.0
    z = t[3]
    z[end] += 1.0
    sum(t[3])
end
@traceable function tuple_two_names(x)
    t = (1.0, copy(x))
    u = write_second!(t)
    u[2][1] += 1
    t[2][1]
end
@traceable function tuple_field_returned(x)
    t = (copy(x), 2.0)
    v = first_of(t)
    v[1] = 6.0
    t[1][1]
end
@traceable tuple_on_each_path(x) = (t = tuple_by_sign(x); t[1] + sum(t[2]))
@traceable function tuple_of_an_input(x)
    t = (x, 2.0)
    sum(t[1]) * t[2]
end
@traceable function tuple_with_its_sum(x)
    y = x .+ 1
    t = (y, sum(y))
    sum(t[1]) + 10 * t[2]
end
# An element that comes later may write one that came before.
@traceable function tuple_element_writes(x)
    y = x .+ 1
    t = (y, (y[1] = 20.0; 1.0))
    t[1][1]
end
@traceable function tuple_nested(x)
    y = x .+ 1
    t = ((y, 1.0), x)
    t[1][1][1] + sum(t[2])
end
@traceable function tuple_named(x)
    y = x .+ 1
    t = (; y, n = length(x))
    sum(t.y) + t.n
end
@traceable function tuple_twice_the_same(x)
    y = x .+ 1
    t = (y, y)
    t[1][1] + t[2][end]
end
@traceable function tuple_in_a_loop(x)
    s = 0.0
    for i in 1:3
        t = (i, x .* i)
        s += t[1] * sum(t[2])
    end
    s
end
@traceable function tuple_conditional(x)
    t = x[1] > 0 ? (1.0, x .+ 1) : (2.0, x .* 2)
    t[1] + sum(t[2])
end
@traceable function tuple_matrix(x)
    A = zeros(2, length(x))
    A[1, 1] = x[1]
    t = (A, 1.0)
    size(t[1], 1) + sum(t[1])
end
for f in (:tuple_read, :tuple_unpacked, :tuple_written, :tuple_two_names, :tuple_field_returned, :tuple_on_each_path,
          :tuple_of_an_input, :tuple_with_its_sum, :tuple_element_writes, :tuple_nested, :tuple_named,
          :tuple_twice_the_same, :tuple_in_a_loop, :tuple_conditional, :tuple_matrix)
    @eval @program SHARED $f
end

# --- sharing that the exception runtime does not establish ---
@traceable function given_or_new(out, x)
    x[1] > 0 && return out
    zeros(length(x))
end
@traceable function perhaps_shared(x)
    out = zeros(length(x))
    v = given_or_new(out, x)
    v[1] = 4.0
    out[1]
end
@traceable function first_name_assigned(x)
    out = zeros(length(x))
    v = same(out)
    out = ones(length(x))
    v[1] + 10 * out[1]
end
@traceable function second_name_assigned(x)
    out = zeros(length(x))
    v = same(out)
    v = ones(length(x))
    v[1] + 10 * out[1]
end
@traceable function shared_in_an_arm(x)
    out = zeros(length(x))
    if x[1] > 0
        v = out
    else
        v = ones(length(x))
    end
    v[1] = 9.0
    out[1]
end
@traceable function chosen_by_a_conditional(x)
    a, b = zeros(1), ones(1)
    c = same(x[1] > 0 ? a : b)
    c[1] = 3.0
    a[1]
end
@traceable function tuple_read_after_a_write(x)
    y = x .+ 1
    t = (view(y, 1:1), 1.0)
    y[1] = 50.0
    t[1][1]
end
@traceable function tuple_write_beside_a_name(x)
    y = x .+ 1
    t = (y, 1.0)
    t[1][1] = 50.0
    y[1]
end
@traceable function tuple_write_one_of_two(x)
    y = x .+ 1
    t = (y, y)
    t[1][1] = 50.0
    t[2][1]
end
# An array is read after what looks like its end: a later statement reads a name that
# an arm assigned, a tuple's holder keeps it, or an inner scope hides its other name.
@traceable function read_after_its_arm(x)
    t = if x[1] > 0
        y = x .+ 1
        (y, 1.0)
    else
        y = x .* 2
        (y, 2.0)
    end
    sum(y) + t[2] + 10 * t[1][1]
end
@traceable function write_second!(t)
    t[2][1] = 9.0
    t
end
@traceable function tuple_returned_and_kept(x)
    t = (1.0, copy(x))
    u = (write_second!(t), 2.0)
    sum(t[2]) + u[2]
end
@traceable function new_array_named_and_packed(x)
    v = fill_plus_one!(zeros(length(x)), x)
    t = (fill_plus_one!(v, x), 1.0)
    sum(v) + t[2]
end
@traceable function tuple_of_an_arm_written(x)
    if x[1] > 0
        t = (1.0, copy(x))
        t[2][1] = 50.0
        r = t[2][1]
    else
        r = 0.0
    end
    r
end
@traceable function given_by_a_let(x)
    out = zeros(length(x))
    v = let k = 1
        out[k] = 5.0
        out
    end
    v[1] = 7.0
    out[1]
end
for f in (:read_after_its_arm, :tuple_returned_and_kept, :new_array_named_and_packed, :tuple_of_an_arm_written,
          :given_by_a_let)
    @eval @program SHARED $f
end
@traceable function name_hidden_by_a_loop(x)
    out = copy(x)
    v = same(out)
    for v in 1:2
        out = x .* 2
    end
    v[1]
end
@traceable function name_hidden_by_a_let(x)
    out = copy(x)
    v = same(out)
    let v = 3.0
        out = x .* v
    end
    v[1]
end
@traceable function name_hidden_by_a_local(x)
    out = copy(x)
    v = same(out)
    for i in 1:2
        local v = 1.0 * i
        out = x .* v
    end
    v[1]
end
@traceable function name_hidden_by_a_comprehension(x)
    out = copy(x)
    v = same(out)
    c = [(out = x .* v; out[1]) for v in 2:3]
    v[1] + c[1]
end
@traceable function name_hidden_by_a_sum(x)
    out = copy(x)
    v = same(out)
    c = sum((out = x .* v; out[1]) for v in 2:3)
    v[1] + c
end
@traceable function tuple_written_then_rebound(x)
    y = x .+ 1
    t = (y, (y[1] = 9.0; y = x .* 3; 1.0))
    t[1][1] + y[1]
end
@traceable function second_name_beside_its_tuple(x)
    y = x .+ 1
    v = same(y)
    t = (y, (y = x .* 3; 1.0))
    t[1][1] + 10 * v[1]
end
@traceable firsts(t, b) = t[1][1] + b
@traceable function tuple_rebound_beside_its_call(x)
    s = (x .+ 1, 2.0)
    r = firsts(s, (s = (x .* 3, 1.0); 1.0))
    r + 10 * s[1][1]
end
const REFUSALS = (perhaps_shared = "from one arm of a conditional", first_name_assigned = "while `v` holds its first one",
    second_name_assigned = "while `out` holds its first one", shared_in_an_arm = "only with a name that is new there",
    chosen_by_a_conditional = "from one arm of a conditional", tuple_read_after_a_write = "which misses the write",
    tuple_write_beside_a_name = "writing an array of a tuple", tuple_write_one_of_two = "writing an array of a tuple",
    name_hidden_by_a_loop = "while the outer `v` holds its first one", name_hidden_by_a_let = "while the outer `v` holds",
    name_hidden_by_a_local = "while the outer `v` holds its first one",
    name_hidden_by_a_comprehension = "while the outer `v` holds", name_hidden_by_a_sum = "while the outer `v` holds",
    tuple_written_then_rebound = "a later operand both writes entries of that array",
    second_name_beside_its_tuple = "while `v` holds its first one",
    tuple_rebound_beside_its_call = "a tuple that holds an array, and then assigns `s`")
for f in keys(REFUSALS)
    @eval @program PORTABLE $f
end
# `t` holds the first array of `y`, also where a later element gives `y` a new one.
@traceable function rebound_beside_its_tuple(x)
    y = x .+ 1
    t = (y, (y = x .* 3; 1.0))
    t[1][1] + 10 * y[1]
end
@traceable function rebound_in_a_loop(x)
    y = x .+ 1
    r = 0.0
    for k in 1:3
        t = (y, (y = x .* k; 1.0 * k))
        r += t[1][1] * t[2]
    end
    r + y[1]
end
for f in (:rebound_beside_its_tuple, :rebound_in_a_loop)
    @eval @program SHARED $f
end

const INPUTS = [[2.0, 3.0], [-1.0, 4.0, 8.0, 0.25], [9.0]]

@testset "C++ of helpers that return their argument, and of tuples of arrays" begin
    @test aliased([2.0, 3.0]) == 10.0
    @test first_count_plus_one([2.0, 3.0]) == (2.0, 2, [3.0, 4.0])
    for (name, spec) in PORTABLE
        @test_throws REFUSALS[name] cpp_source(spec; want = :result, runtime = :exceptions)
    end
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for the compiled checks"
        return
    end
    @testset "$runtime" for (runtime, programs) in ((:exceptions, SHARED), (:portable, [SHARED; PORTABLE]))
        found = cpp_outcomes(programs, [(; x) for x in INPUTS]; runtime)
        @testset "$name" for (name, _) in programs
            @test isequal(found[name], [native_outcome(getglobal(@__MODULE__, name), (copy(x),)) for x in INPUTS])
        end
    end
end

# The ordinary reverse of an array written through both names and read from a
# tuple: `x[1]` counts twice, and entry `k` of the sum has weight `k`.
@traceable function weighted(x)
    out = similar(x, length(x))
    v = fill_plus_one!(out, x)
    v[1] = v[1] + x[1]
    t = (x[1], out)
    s = t[1]
    for k in length(x):-1:1
        s += k * t[2][k] * t[2][k]
    end
    s
end
weighted_gradient(x) = [2.0 * k * (x[k] + 1 + (k == 1 ? x[1] : 0.0)) * (k == 1 ? 2 : 1) + (k == 1) for k in eachindex(x)]
@kernel weighted_loss(x::V) = begin
    result = weighted(x)
end
@testset "ordinary reverse through a shared name, a tuple and a stepped loop: $runtime" for runtime in (:portable, :exceptions)
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        continue
    end
    call = runtime === :portable ? "double out = 0; return weighted_loss(x, n, &out) ? 1e300 : out;" :
        "return weighted_loss(x, n);"
    source = cpp_source(weighted_loss; want = :result, name = :weighted_loss, runtime) * """
        extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
        static double loss(const double* x, int64_t n) { $call }
        extern "C" double primal(const double* x, int64_t n) { return loss(x, n); }
        extern "C" void reverse(const double* x, double* dx, int64_t n) {
          __enzyme_autodiff((void*)loss, enzyme_dup, x, dx, enzyme_const, n);
        }
        """
    mktempdir() do dir
        handle = Libdl.dlopen(cpp_library(source; dir, exceptions = runtime === :exceptions))
        try
            for x in INPUTS
                dx = zero(x)
                @test ccall(Libdl.dlsym(handle, :primal), Cdouble, (Ptr{Cdouble}, Int64), x, length(x)) == weighted(x)
                ccall(Libdl.dlsym(handle, :reverse), Cvoid, (Ptr{Cdouble}, Ptr{Cdouble}, Int64), x, dx, length(x))
                @test dx ≈ weighted_gradient(x)
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
