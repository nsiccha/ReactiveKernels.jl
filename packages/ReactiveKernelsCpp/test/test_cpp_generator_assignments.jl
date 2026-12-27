module CppGeneratorAssignmentTests
# Generators and comprehensions whose body assigns a name of the function around
# them, or their own variable, in both C++ runtimes. Julia's closure shares a name
# of the function, so each step reads what the step before it assigned, and the code
# after the loop reads what the last step did. The portable runtime frees each step's arrays, but not that one (snag
# `cpp-portable-gen-e23740d6`). Each program here agrees with native Julia or is
# refused with a `CppEmissionError` that names the case. They run under the address
# and undefined-behaviour sanitizers where the compiler has them, so a read of a
# freed array fails.
using ReactiveKernels, ReactiveKernelsCpp, Test
using ReactiveKernels: cpp_source, CppEmissionError, @traceable

@traceable shifted(v, t) = v .+ t

const ALIAS = "alias"
const TUPLE = "tuples containing arrays"
const NESTED = "nested arrays"
const BORROWED = "holds a borrowed array and is assigned an owned one"
const IDENTITY = "needs their Julia object identity"
const WRITTEN = "its body both writes entries of that array and assigns its name another array"
const INPUT = "writing a borrowed input is not permitted"
const VIEW = "holds a copy of that view's entries, which misses the write"
const PUSHED = "a vector a nested function captures is not lengthened"
# Each program with the message that each runtime refuses it with, or `nothing`
# where it translates. `b` is the vector `x .+ 1`.
const CASES = [
    # A sum over a generator.                                                       exceptions  portable
    (:sum_new,         :(sum((b = x .* t; b[1] + t) for t in 1:3) + b[1]),          nothing,    nothing),
    (:sum_copy,        :(sum((b = copy(b); b[1] + t) for t in 1:3) + b[1]),         nothing,    nothing),
    (:sum_scaled,      :(sum((b = b .* 2.0; b[1] + t) for t in 1:3) + b[1]),        nothing,    nothing),
    (:sum_updated,     :(sum((b += x; b[1] + t) for t in 1:3) + b[1]),              nothing,    nothing),
    (:sum_once,        :(sum((b = b .* 2.0; b[1]) for t in 1:1) + b[1]),            nothing,    nothing),
    (:sum_empty,       :(sum((b = b .* 2.0; b[1]) for t in 1:0; init = 0.0) + b[1]), nothing,   nothing),
    (:sum_filter,      :(sum(b[1] + t for t in 1:4 if (b = b .+ 1.0; isodd(t))) + b[1]), nothing, nothing),
    (:sum_filtered,    :(sum((b = b .* 2.0; b[1]) for t in 1:4 if isodd(t)) + b[1]), nothing,   nothing),
    (:sum_two,         :(sum((b = b .+ u; b[1] * t) for t in 1:3, u in 1:2) + b[1]), nothing,   nothing),
    (:sum_in_arm,      :(sum((if isodd(t); b = b .+ t; end; b[1]) for t in 1:4) + b[1]), nothing, nothing),
    (:sum_called,      :(sum((b = shifted(b, t); b[1]) for t in 1:3) + b[1]),       nothing,    nothing),
    (:sum_let,         :(sum(let u = 2.0t; b = b .+ u; b[1] end for t in 1:3) + b[1]), nothing, nothing),
    (:sum_written,     :(sum((b = b .+ t; b[1] += 1.0; b[1]) for t in 1:3) + b[1]), nothing,    nothing),
    (:sum_grown,       :(sum((r = b[t]; b = vcat(b, x); r) for t in 1:5) + b[1]),   nothing,    nothing),
    (:sum_matrix,      :(m = x .* x'; sum((m = m .+ t; m[1, 2]) for t in 1:3) + m[2, 1]), nothing, nothing),
    (:sum_dict,        :(d = Dict{Int,Float64}(); sum((d[t] = t * x[1]; d[t]) for t in 1:20) + d[3]), nothing, nothing),
    (:sum_tuple,       :(s = (b, 0.0); sum((s = (s[1] .+ t, s[2] + t); s[1][1]) for t in 1:3) + s[1][1] + s[2]), TUPLE, nothing),
    (:sum_previous,    :(p = b; sum((p = b; b = b .+ t; b[1] - t * p[1]) for t in 1:3) + p[1] + b[1]), ALIAS, nothing),
    (:sum_argument,    :(sum((x = x .* 2.0; x[1] + t) for t in 1:3) + x[1]),        BORROWED,   nothing),
    # A comprehension.
    (:list_copy,       :(sum([(b = copy(b); b[1] + t) for t in 1:3]) + b[1]),       nothing,    nothing),
    (:list_scaled,     :(sum(Float64[(b = b .* 2.0; b[1]) for t in 1:3]) + b[1]),   nothing,    nothing),
    (:list_two,        :(sum([(b = b .+ u; b[1] * t) for t in 1:3, u in 1:2]) + b[1]), nothing, nothing),
    (:list_three,      :(sum([(b = b .+ u; b[1] * t + v) for t in 1:3, u in 1:2, v in 1:2]) + b[1]), nothing, nothing),
    (:list_filtered,   :(sum([(b = b .+ t; b[1]) for t in 1:4 if t > 1]) + b[1]),   nothing,    nothing),
    (:list_arrays,     :(c = [(b = b .+ t; b .* 2.0) for t in 1:3]; sum(c[1]) + sum(c[3]) + b[1]), NESTED, nothing),
    (:list_shared,     :(c = [(b = b .+ t) for t in 1:3]; sum(c[1]) + sum(c[3]) + b[1]), NESTED, nothing),
    # Loops inside one another.
    (:sum_of_sums,     :(sum(sum((b = b .+ u; b[1]) for u in 1:2) * t for t in 1:3) + b[1]), nothing, nothing),
    (:list_of_sums,    :(sum([sum((b = b .+ u; b[1]) for u in 1:2) * t for t in 1:3]) + b[1]), nothing, nothing),
    (:sum_in_loop,     :(s = 0.0; for t in 1:3; s += sum((b = b .+ u; b[1]) for u in 1:2); end; s + b[1]), nothing, nothing),
    (:loop_in_sum,     :(sum((for u in 1:2; b = b .+ u; end; b[1]) for t in 1:3) + b[1]), nothing, nothing),
    (:sum_in_dotted,   :(sum(x .+ sum((b = b .+ t; b[1]) for t in 1:2)) + b[1]),    nothing,    nothing),
    (:sum_in_store,    :(y = copy(x); y[1:2] .= x[1:2] .+ sum((b = b .+ t; b[1]) for t in 1:2); sum(y) + b[1]), nothing, nothing),
    # The sequence is the value that its name held before the first step.
    (:over_itself,     :(sum((b = b .* 2.0; v + b[1]) for v in b) + b[1]),          nothing,    nothing),
    (:over_inner,      :(sum((b = b .* 2.0; v * u) for v in b, u in 1:3) + b[1]),   nothing,    nothing),
    (:over_grown,      :(sum((b = vcat(b, x); v * u) for v in b, u in 1:3) + b[1]), nothing,    nothing),
    (:over_range,      :(r = 1:2; sum((r = 5:9; 1.0 * v * u) for v in r, u in 1:2) + length(r)), nothing, nothing),
    (:over_alias,      :(c = b; sum((b = b .* 2.0; v * u) for v in c, u in 1:3) + b[1] + c[1]), ALIAS, nothing),
    (:over_written,    :(sum((b[2] += 1.0; b = b .* 2.0; v) for v in b) + b[1]),    WRITTEN,    nothing),
    (:list_itself,     :(sum([(b = b .* 2.0; v + b[1]) for v in b]) + b[1]),        nothing,    nothing),
    (:list_inner,      :(sum([(b = b .* 2.0; v * u) for v in b, u in 1:3]) + b[1]), nothing,    nothing),
    (:list_grown,      :(sum([(b = vcat(b, x); v * u) for v in b, u in 1:3]) + b[1]), nothing,  nothing),
    (:list_range,      :(r = 1:2; sum([(r = 5:9; 1.0 * v) for v in r]) + length(r)), nothing,   nothing),
    (:list_view,       :(w = view(x, 1:1); sum([(w = view(x, 2:2); v * u) for v in w, u in 1:3]) + w[1]), nothing, nothing),
    (:list_matrix,     :(m = x .* x'; sum([(m = m .* 2.0; v) for v in m]) + m[1]),  nothing,    nothing),
    # Whether `c` is `x` differs from one step to the next, or does not.
    (:same_sum,        :(c = x; sum((r = c === x ? 1.0 : 0.0; c = copy(x); r) for t in 1:3)), IDENTITY, IDENTITY),
    (:same_filter,     :(c = x; sum((c = copy(x); 1.0) for t in 1:3 if c === x)),   IDENTITY,   IDENTITY),
    (:same_list,       :(c = x; sum([(r = c === x ? 1.0 : 0.0; c = copy(x); r) for t in 1:3])), IDENTITY, IDENTITY),
    (:same_kept,       :(c = x; sum((c === x ? 1.0 : 0.0) for t in 1:3)),           nothing,    nothing),
    # A step may leave `b` holding the input `x`: no later statement writes `b`, in the
    # loop or after it, as a call does not change its inputs (`CONTRIBUTING.md`).
    (:input_sum,       :(sum((b[1] += t; b = x; b[1]) for t in 1:3)),               INPUT,      VIEW),
    (:input_two,       :(sum((b[1] += t; b = x; b[1]) for t in 1:3, u in 1:2)),     INPUT,      VIEW),
    (:input_filter,    :(sum((b[1] += t; b[1]) for t in 1:3 if (b = x; true))),     INPUT,      VIEW),
    (:input_list,      :(sum([(b[1] += t; b = x; b[1]) for t in 1:3])),             INPUT,      VIEW),
    (:input_filtered,  :(sum([(b[1] += t; b = x; b[1]) for t in 1:3 if t > 0])),    INPUT,      INPUT),
    (:input_nested,    :(sum((b[1] += t; sum((b = x; b[1]) for u in 1:2)) for t in 1:3)), INPUT, VIEW),
    (:input_in_loop,   :(s = 0.0; for t in 1:3; b[1] += t; s += sum((b = x; b[1]) for u in 1:2); end; s), INPUT, VIEW),
    (:input_after,     :(s = sum((b = x; b[1]) for t in 1:3); b[1] = 9.0; s + b[1] + x[1]), INPUT, VIEW),
    (:input_after_list, :(s = sum([(b = x; b[1]) for t in 1:3]); b[1] = 9.0; s + b[1] + x[1]), INPUT, VIEW),
    (:input_tuple,     :(s = sum(Tuple((b[1] += q; b = x; b[1]) for q in (1.0, 2.0))); s + b[1]), INPUT, INPUT),
    (:input_after_tuple, :(s = sum(Tuple((b = x; b[1] * q) for q in (1.0, 2.0))); b[1] = 9.0; s + b[1] + x[1]), INPUT, INPUT),
    (:input_read,      :(sum((r = b[1]; b = x; r) for t in 1:3) + b[1]),            nothing,    VIEW),
    (:input_read_list, :(sum([(r = b[1]; b = x; r) for t in 1:3]) + b[1]),          nothing,    VIEW),
    # A body that assigns its own variable, which is each step's own.
    (:own_array,       :(bs = [x .* 2.0, x .* 3.0]; sum((b = b .* 2.0; b[1]) for b in bs) + bs[1][1]), NESTED, nothing),
    (:own_array_list,  :(bs = [x .* 2.0, x .* 3.0]; sum([(b = b .* 2.0; b[1]) for b in bs]) + bs[1][1]), NESTED, nothing),
    (:own_number,      :(sum((v = v * 2.0; v) for v in x) + x[1]),                  nothing,    nothing),
    (:own_number_list, :(sum([(v = v * 2.0; v) for v in x]) + x[1]),                nothing,    nothing),
    (:own_index,       :(sum((i = 3 - i; x[i] * i) for i in 1:2)),                  nothing,    nothing),
    (:own_index_list,  :(sum([(i = 3 - i; x[i] * i) for i in 1:2])),                nothing,    nothing),
    (:own_two,         :(sum((i = i + j; 1.0 * i * j) for i in 1:3, j in 1:2)),     nothing,    nothing),
    (:own_two_list,    :(sum([(j = i + j; 1.0 * i * j) for i in 1:3, j in 1:2])),   nothing,    nothing),
    (:own_filter,      :(sum((v = v * 2.0; v) for v in x if (v = v + 1.0; v > 2.0))), nothing,  nothing),
    (:own_filter_list, :(sum([(v = v * 2.0; v) for v in x if (v = v + 1.0; v > 2.0)])), nothing, nothing),
    (:own_pair,        :(sum([(a = a * 2.0; a + c) for (a, c) in zip(x, b)])),      nothing,    nothing),
    (:own_tuple,       :(sum(Tuple((q = q * 2.0; q * x[1]) for q in (1.0, 2.0)))),  nothing,    nothing),
    (:own_shadow,      :(sum((b = b * 2.0; b) for b in b) + b[1]),                  nothing,    nothing),
    (:own_shadow_list, :(sum([(b = b * 2.0; b) for b in b]) + b[1]),                nothing,    nothing),
    (:own_stored,      :(bs = [x .* 2.0, x .* 3.0]; s = sum((b[1] = 5.0; b = b .* 2.0; b[1]) for b in bs); s + bs[1][1]), NESTED, INPUT),
    (:own_pushed,      :(bs = [x .* 2.0, x .* 3.0]; s = sum((push!(b, 1.0); 1.0 * length(b)) for b in bs); s + length(bs[1])), NESTED, PUSHED),
    # With nested clauses each element has every clause's variable of its own, and a
    # filter shares those of the clauses before its own.
    (:own_inner,       :(sum([(u = u + 1; v * u) for v in x for u in 1:2])),        nothing,    nothing),
    (:own_outer,       :(sum([(v = v + 1.0; v * u) for v in x for u in 1:2])),      nothing,    nothing),
    (:own_middle,      :(sum([(u = u + w; v * u) for v in x for u in 1:2 for w in 1:2])), nothing, nothing),
    (:outer_filter,    :(sum([v * u for v in x for u in 1:2 if (v = v + 1.0; true)])), nothing, nothing),
    (:outer_both,      :(sum([(v = v + 1.0; v * u) for v in x for u in 1:2 if (v = v + 10.0; true)])), nothing, nothing),
    (:own_range,       :(sum([v * u for v in x for u in (v = v + 1.0; 1:2)])),      nothing,    nothing),
    # The variable of a `for` loop, which a generator in its body assigns.
    (:loop_sum,        :(s = 0.0; for v in x; s += sum((v = v + 1.0; v * u) for u in 1:2) + v; end; s), nothing, nothing),
    (:loop_list,       :(s = 0.0; for v in x; s += sum([(v = v + 1.0; v * u) for u in 1:2]) + v; end; s), nothing, nothing),
    (:loop_filter,     :(s = 0.0; for v in x; s += sum(v * u for u in 1:2 if (v = v + 1.0; true)) + v; end; s), nothing, nothing),
    (:loop_two,        :(s = 0.0; for v in x, u in 1:2; s += sum((v = v + 1.0; v * t) for t in 1:2) * u; end; s), nothing, nothing),
    (:loop_range,      :(s = 0.0; for v in x; for u in (v = v + 1.0; 1:2); s += v * u; end; end; s), nothing, nothing),
    (:loop_index,      :(s = 0.0; for i in 1:2; s += sum((i = 3 - i; x[i]) for u in 1:3) + i; end; s), nothing, nothing),
    (:loop_array,      :(bs = [x .* 2.0, x .* 3.0]; s = 0.0; for b in bs; s += sum((b = b .* 2.0; b[1]) for u in 1:2) + b[1]; end; s), NESTED, nothing),
]
for (name, body, _, _) in CASES
    f = Symbol(:run_, name)
    @eval @traceable function $f(x)
        b = x .+ 1
        $body
    end
    @eval @kernel $name(x::Vector{Float64}) = begin
        y = $f(x)
    end
end
# Nothing here assigns a name of the function around it.
@traceable run_unassigned(x) = sum(sum(x .* t) * v for v in x, t in 1:3) + sum([(c = x .* v; c[1]) for v in x])
@kernel unassigned(x::Vector{Float64}) = begin
    y = run_unassigned(x)
end
kernel(name) = getglobal(CppGeneratorAssignmentTests, name)
native(name, x) = getglobal(CppGeneratorAssignmentTests, Symbol(:run_, name))(copy(x))
const INPUTS = ([2.0, 3.0], [-0.5, 4.0, 0.25])

# The sanitizers' flags where the compiler can build and run a program with them.
function sanitizers(compiler, dir)
    flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    probe = joinpath(dir, "probe")
    write(probe * ".cpp", "int main() { return 0; }\n")
    ok = success(pipeline(`$compiler $flags $probe.cpp -o $probe`; stderr = devnull)) &&
        success(pipeline(`$probe`; stderr = devnull))
    ok ? flags : String[]
end

@testset "C++ generators that assign an outer name: $runtime" for (column, runtime) in ((3, :exceptions), (4, :portable))
    translated = [case[1] for case in CASES if case[column] === nothing]
    @testset "$(case[1]) is refused" for case in filter(case -> case[column] !== nothing, CASES)
        error = try
            cpp_source(kernel(case[1]); want = :y, runtime)
            nothing
        catch e
            e
        end
        @test error isa CppEmissionError
        @test occursin(case[column], sprint(showerror, error))
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to run the emitted functions"
        continue
    end
    sources = [cpp_source(kernel(name); want = :y, name, runtime) for name in translated]
    # Each program runs in a process of its own, as a sanitizer ends one.
    calls = ["if (program == $i) " * (runtime === :portable ?
        "{ double out = 0; int status = $name(x, n, &out); std::printf(\"%d %.17g\\n\", status, out); }" :
        "std::printf(\"0 %.17g\\n\", $name(x, n));") for (i, name) in enumerate(translated)]
    program = """
    $(join(sources, "\n"))
    #include <cstdio>
    #include <cstdlib>
    int main(int, char** args) {
      const int program = std::atoi(args[1]);
      const double inputs[][3] = {$(join(("{" * join(x, ", ") * "}" for x in INPUTS), ", "))};
      const int64_t sizes[] = {$(join(length.(INPUTS), ", "))};
      for (int i = 0; i < $(length(INPUTS)); ++i) {
        const double* x = inputs[i];
        const int64_t n = sizes[i];
        $(join(calls, "\n    "))
      }
    }
    """
    mktempdir() do dir
        file, binary = joinpath(dir, "generators.cpp"), joinpath(dir, "generators")
        write(file, program)
        run(`$compiler -std=c++17 $(sanitizers(compiler, dir)) $file -o $binary`)
        @testset "$name" for (i, name) in enumerate(translated)
            out = IOBuffer()
            @test success(pipeline(ignorestatus(`$binary $i`); stdout = out, stderr = devnull))
            results = split.(split(String(take!(out)), '\n'; keepempty = false))
            @test [(status, parse(Float64, value)) for (status, value) in results] ==
                  [("0", native(name, x)) for x in INPUTS]
        end
    end
end

@testset "C++ generators that assign no outer name keep nothing" begin
    portable = cpp_source(unassigned; want = :y, runtime = :portable)
    @test occursin(r"release_to\(rk_context, rk_loop_mark\w*\);", portable)
    @test occursin("const auto& rk_sequence", portable)
    @test !occursin("rk_cpp::copy(rk_", cpp_source(unassigned; want = :y, runtime = :exceptions))
end

end
