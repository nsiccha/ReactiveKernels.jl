module CppTupleEntryTests
# A tuple that `runtime = :exceptions` returns: `void name(const name_inputs*,
# name_outputs*)`, with the records of the portable entry (snag
# `export-the-ordin-f7d06329`). A driver written in C++ calls it, since only C++
# can catch what it throws. It checks the values against Julia's, the size query,
# a capacity that is too small, buffers that overlap, and that an entry that
# throws has written nothing.
using ReactiveKernels, ReactiveKernelsCpp, Test
using ReactiveKernels: cpp_source, cpp_header, CppEmissionError
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

const V = Vector{Float64}
@traceable function first_count_plus_one(x)
    y = similar(x, length(x))
    for k in eachindex(x)
        y[k] = x[k] + 1
    end
    (x[1], length(x), y)
end
@traceable function every_kind(x, n, flag)
    A = zeros(2, length(x))
    for j in eachindex(x)
        A[1, j] = x[j]
        A[2, j] = n
    end
    (x[1], (label = n, keep = flag, inner = (x .> 0, x .+ 1)), A, 1:n, n:-1:1)
end
@traceable two_of_one(x, n) = (y = x .+ n; (y, y))
@traceable function or_throws(x, n)
    n < 0 && throw(DomainError(n, "negative"))
    (x .+ n, n)
end
@kernel tuples(x::V, n::Int64, flag::Bool) = begin
    mixed = first_count_plus_one(x)
    kinds = every_kind(x, n, flag)
    numbers = (sum(x), n)
    named = (; total = sum(x), doubled = 2 .* x)
    given = (x, n)
    twice = two_of_one(x, n)
    thrown = or_throws(x, n)
    rows = (n, [x, x])
end
const WANTS = (:mixed, :kinds, :numbers, :named, :given, :twice, :thrown)
emitted(want, runtime) = cpp_source(tuples; want, name = want, runtime)
# The records alone, without the prototype and what only one runtime includes.
records(source) = [m.match for m in eachmatch(r"typedef struct \w+_(?:in|out)puts\w* \{.*?\} \w+;"s, cpp_header(source))]

const DRIVER = raw"""
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(c) do { if (!(c)) { std::printf("failed at line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)
template<class E, class F> bool throws(F f) { try { f(); } catch (const E&) { return true; } catch (...) {} return false; }
using V = std::vector<double>;
int main() {
  for (V x : {V{2, 3}, V{-1, 4, 8, .25}, V{9}}) {
    const V before = x;
    const int64_t n = static_cast<int64_t>(x.size());
    mixed_inputs in{{x.data(), n}};
    mixed_outputs out{};
    auto& t = out.rk_mixed;
    // null data with a capacity of 0 asks for the length
    mixed(&in, &out);
    CHECK(t.item_1 == x[0] && t.item_2 == n && t.item_3.length == n && t.item_3.data == nullptr);
    // too small, and no buffer: nothing is written
    V y(x.size(), -100.);
    t = {-1.25, -101, {y.data(), n - 1, -3}};
    CHECK(throws<std::length_error>([&] { mixed(&in, &out); }));
    CHECK(t.item_1 == -1.25 && t.item_2 == -101 && t.item_3.length == -3 && t.item_3.capacity == n - 1);
    CHECK(y == V(x.size(), -100.));
    t.item_3 = {nullptr, n, -3};
    CHECK(throws<std::length_error>([&] { mixed(&in, &out); }) && t.item_2 == -101);
    // the result
    t.item_3 = {y.data(), n, -3};
    mixed(&in, &out);
    CHECK(t.item_1 == x[0] && t.item_2 == n && t.item_3.length == n && x == before);
    for (int64_t k = 0; k < n; ++k) CHECK(y[k] == x[k] + 1);
    std::printf("%.17g %lld", t.item_1, static_cast<long long>(t.item_2));
    for (double v : y) std::printf(" %.17g", v);
    std::printf("\n");
    // the input's own buffer may take the result
    t.item_3 = {x.data(), n, 0};
    mixed(&in, &out);
    CHECK(x == y && t.item_1 == before[0]);
    x = before;
    // the record is neither an input nor a buffer, and pointers are checked
    mixed_inputs overlapping{{reinterpret_cast<const double*>(&out), 1}}, negative{{x.data(), -1}},
      missing{{nullptr, 1}}, empty{{nullptr, 0}};
    CHECK(throws<std::invalid_argument>([&] { mixed(&overlapping, &out); }));
    t.item_3 = {reinterpret_cast<double*>(&out), 100, 7};
    CHECK(throws<std::invalid_argument>([&] { mixed(&in, &out); }) && t.item_3.length == 7);
    CHECK(throws<std::invalid_argument>([&] { mixed(nullptr, &out); }));
    CHECK(throws<std::invalid_argument>([&] { mixed(&in, nullptr); }));
    CHECK(throws<std::invalid_argument>([&] { mixed(&negative, &out); }));
    CHECK(throws<std::invalid_argument>([&] { mixed(&missing, &out); }));
    t.item_3 = {nullptr, 0, 7};
    CHECK(throws<std::out_of_range>([&] { mixed(&empty, &out); }) && t.item_3.length == 7);   // Julia's BoundsError

    // fields, nested tuples, a matrix, Bool entries and ranges
    kinds_inputs kin{{x.data(), n}, 3, true};
    kinds_outputs kout{};
    auto& k = kout.rk_kinds;
    kinds(&kin, &kout);
    CHECK(k.item_1 == x[0] && k.item_2.rk_label == 3 && k.item_2.rk_keep);
    CHECK(k.item_2.rk_inner.item_1.length == n && k.item_2.rk_inner.item_2.length == n);
    CHECK(k.item_3.rows == 2 && k.item_3.cols == n && k.item_4.rk_first == 1 && k.item_4.rk_last == 3 && k.item_5.length == 3);
    V A(2 * x.size()), z(x.size());
    bool positive[4];
    int64_t down[3];
    k.item_3.data = A.data(); k.item_3.capacity = 2 * n;
    k.item_2.rk_inner.item_1.data = positive; k.item_2.rk_inner.item_1.capacity = 4;
    k.item_2.rk_inner.item_2.data = z.data(); k.item_2.rk_inner.item_2.capacity = n;
    k.item_5.data = down; k.item_5.capacity = 3;
    kinds(&kin, &kout);
    for (int64_t j = 0; j < n; ++j) CHECK(A[2 * j] == x[j] && A[2 * j + 1] == 3 && z[j] == x[j] + 1 && positive[j] == (x[j] > 0));
    CHECK(down[0] == 3 && down[1] == 2 && down[2] == 1);

    // one array in two places: two buffers, which may not overlap
    V both(2 * x.size(), -1.);
    twice_inputs tin{{x.data(), n}, 1};
    twice_outputs tout{};
    auto& w = tout.rk_twice;
    w.item_1.data = both.data(); w.item_2.data = both.data() + (n - 1); w.item_1.capacity = w.item_2.capacity = n;
    CHECK(throws<std::invalid_argument>([&] { twice(&tin, &tout); }) && both == V(2 * x.size(), -1.));
    w.item_2.data = both.data() + n;
    twice(&tin, &tout);
    for (int64_t j = 0; j < n; ++j) CHECK(both[j] == x[j] + 1 && both[n + j] == both[j]);

    given_inputs gin{{x.data(), n}, 4};
    given_outputs gout{};
    gout.rk_given.item_1.data = z.data(); gout.rk_given.item_1.capacity = n;
    given(&gin, &gout);
    CHECK(z == x && gout.rk_given.item_2 == 4);
    thrown_inputs xin{{x.data(), n}, -1};
    thrown_outputs xout{};
    xout.rk_thrown.item_2 = 77;
    CHECK(throws<std::domain_error>([&] { thrown(&xin, &xout); }) && xout.rk_thrown.item_2 == 77);
    numbers_inputs nin{{x.data(), n}, 4};
    numbers_outputs nout{};
    numbers(&nin, &nout);
    named_inputs din{{x.data(), n}};
    named_outputs dout{};
    dout.rk_named.rk_doubled.data = z.data(); dout.rk_named.rk_doubled.capacity = n;
    named(&din, &dout);
    CHECK(nout.rk_numbers.item_2 == 4 && dout.rk_named.rk_total == nout.rk_numbers.item_1 && z[0] == 2 * x[0]);
  }
}
"""

@testset "C++ exception runtime: a tuple returns through records" begin
    @test first_count_plus_one([2.0, 3.0]) == (2.0, 2, [3.0, 4.0])
    sources = [emitted(want, :exceptions) for want in WANTS]
    for (want, source) in zip(WANTS, sources)
        @test length(records(source)) >= 2
        @test records(source) == records(emitted(want, :portable))
        @test occursin("void $want(const $(want)_inputs* rk_inputs, $(want)_outputs* rk_outputs);", cpp_header(source))
    end
    # Several WANTs are several results, not one tuple, and no `std::vector` holds arrays.
    @test_throws "currently returns one WANT" cpp_source(tuples; want = (:mixed, :numbers), runtime = :exceptions)
    @test_throws "reference-preserving portable storage" emitted(:rows, :exceptions)
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for the compiled checks"
        return
    end
    mktempdir() do dir
        file, program = joinpath(dir, "tuples.cpp"), joinpath(dir, "tuples")
        write(file, join(sources, "\n") * DRIVER)
        run(`$(Sys.which("c++")) -std=c++17 -O1 -Wall -Werror $(cpp_sanitizers()) $file -o $program`)
        lines = readlines(ignorestatus(`$program`))
        expected = [first_count_plus_one(x) for x in ([2.0, 3.0], [-1.0, 4.0, 8.0, 0.25], [9.0])]
        @test lines == [join((replace(string(v), r"\.0$" => "") for v in (a, n, y...)), " ") for (a, n, y) in expected]
        # The header alone is C.
        if Sys.which("cc") !== nothing
            write(joinpath(dir, "kinds.h"), cpp_header(sources[2]))
            write(joinpath(dir, "kinds.c"), "#include \"kinds.h\"\nint main(void) { kinds_outputs o = {0}; return (int)o.rk_kinds.item_4.rk_first; }\n")
            @test success(`cc -std=c11 -Wall -Wextra -Werror -c $(joinpath(dir, "kinds.c")) -o $(joinpath(dir, "kinds.o"))`)
        end
    end
end

end
