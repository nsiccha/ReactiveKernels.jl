module CppOperandOrderTests
# Operands that a later operand of the same expression changes, in both C++
# runtimes (`src/cpp_operand_order.jl`). Julia evaluates the operands in order,
# and an array operand stays the array it was, with the writes made into it. Each
# program here agrees with native Julia or is refused with a `CppEmissionError`
# that names the case (snag `cpp-source-reads-c1dc1205`). They run under the
# address and undefined-behaviour sanitizers where the compiler has them, so a
# read of an array that an assignment freed fails.
using ReactiveKernels, ReactiveKernelsCpp, Test
using ReactiveKernels: cpp_source, CppEmissionError, @traceable
using LinearAlgebra: dot

@traceable first_plus(a, b) = a[1] + b
@traceable first_argument(a, b) = a
@traceable function set_first!(a, b)
    a[1] = b
    a
end
@traceable function set_position!(p)
    p[1] = 2
    5.0
end
@traceable first_field(t) = t[1][1] + t[2]
@traceable scalar_places(a; k = 0.0, l = 0.0) = a + 10k + 100l
@traceable array_places(a, b = 0.0; k = 0.0, l = [0.0]) = a[1] + 10b + 100k + 1000l[1]
@kernel object(v, s) = begin
    total = v[1] + s
    first_entry = v[1]
end

const ALIAS = "alias"
const TUPLE = "tuples containing arrays"
const WRITTEN = "a later operand both writes entries of that array and assigns its name another array"
const TARGET = "an expression writes into `a`, and one of its operands assigns `a` another array"
# Each program with the message that each runtime refuses it with, or `nothing`
# where it translates. `a` and `b` are the vectors `[4, 4, 4]` and `[1, 1, 1]`.
const CASES = [
    # The operands of a call.                                                       exceptions  portable
    (:call,            :(first_plus(a, begin a = ones(n); 1.0 end)),                nothing,    nothing),
    (:read_after,      :(first_plus(a, (a = ones(n); 1.0)) + 100 * a[1]),           nothing,    nothing),
    (:several,         :(first_plus(a, first_plus(a, (a = ones(n); a[1])))),        nothing,    nothing),
    (:in_an_arm,       :(first_plus(a, (x[1] > 1 ? (a = ones(n); 1.0) : 2.0))),     nothing,    nothing),
    (:in_a_loop,       :(first_plus(a, begin for i in 1:2; a = a .+ 1.0; end; 1.0 end)), nothing, nothing),
    (:returned,        :(sum(first_argument(a, (a = ones(n); 1.0))) + a[1]),        nothing,    nothing),
    (:view_operand,    :(first_plus(view(a, 1:2), (a = ones(n); 1.0))),             nothing,    nothing),
    (:range_operand,   :(r = 1:3; first_plus(r, (r = 5:7; 1.0))),                   nothing,    nothing),
    (:assigned_operand, :(first_plus(a, begin b[1] = (a = ones(n); 3.0); end) + b[1]), nothing, nothing),
    (:field_operand,   :(s = (p = a, q = 1.0); first_plus(s.p, (s = (p = b, q = 2.0); 1.0))), TUPLE, nothing),
    (:object_operand,  :(o = object(a, (a = ones(n); 2.0)); o.total),               nothing,    nothing),
    (:let_of_its_own,  :(first_plus(a, let a = ones(n); a[1] = 3.0; a[1] end)),     nothing,    nothing),
    # A write into the array, before or after its name is assigned.
    (:written_entry,   :(first_plus(a, (a[1] = 7.0; 1.0))),                         nothing,    nothing),
    (:write_assign,    :(first_plus(a, (a[1] = 7.0; a = ones(n); 1.0))),            WRITTEN,    nothing),
    (:assign_write,    :(first_plus(a, (a = ones(n); a[1] = 7.0; 1.0))),            WRITTEN,    nothing),
    (:callee_write,    :(c = set_first!(a, (a = ones(n); 7.0)); c[1] + 10 * a[1]),  "borrowed", nothing),
    (:write_in_an_arm, :(c = first_argument(a, (x[1] > 9 ? (a = ones(n); 1.0) : 2.0)); a[1] = 9.0; c[1]), WRITTEN, nothing),
    (:pushed,          :(v = [4.0]; push!(v, (v = [1.0]; 2.0)); v[1]),              "push!",    "push!"),
    # Operands that a loop or product reads later.
    (:dotted,          :(sum(a .* 2.0 .- (a = ones(n); 1.0))),                      nothing,    nothing),
    (:dotted_arrays,   :(sum(exp.(a .- 4.0) .* 2.0 .+ (a = ones(n); a))),           ALIAS,      nothing),
    (:dotted_ref,      :(sum(getindex.(Ref(a), (a = ones(n); [1, 2])))),            nothing,    nothing),
    (:dotted_write,    :(sum(a .* 2.0 .+ (x[1] > 9 ? (a = ones(n); 1.0) : 2.0) .+ (a[1] = 5.0; 1.0))), WRITTEN, nothing),
    (:dotted_view,     :(sum(view(a, [1, 2]) .* 2.0 .+ (a[1] = 5.0; 1.0))),         nothing,    nothing),
    (:dotted_store,    :(b .= a .+ (a = ones(n); 1.0); sum(b)),                     nothing,    nothing),
    (:dotted_update,   :(c = a; a .+= (a = ones(n); 1.0); sum(a) + 10 * sum(c)),    ALIAS,      nothing),
    (:dotted_target,   :(a .+= (a = ones(n); 1.0); sum(a)),                         TARGET,     nothing),
    (:transposed,      :(a' * (a = ones(n); a)),                                    ALIAS,      nothing),
    (:column_view,     :(m = fill(4.0, 3, 3); dot(view(m, :, 1), (m = ones(3, 3); x))), nothing, nothing),
    (:zipped,          :(s = 0.0; for (p, q) in zip(a, (a = ones(n); [2.0, 2.0])); s += p * q; end; s), nothing, nothing),
    (:concatenated,    :(sum([a; (a = ones(n); a)]) + sum([b (b = a; b)])),         ALIAS,      nothing),
    # The elements of a tuple.
    (:tuple_element,   :(first_field((a, (a = ones(n); 1.0)))),                     TUPLE,      nothing),
    (:named_tuple,     :(t = (p = a, q = (a = ones(n); 1.0)); t.p[1] + t.q),        TUPLE,      nothing),
    (:range_tuple,     :(r = 1:3; t = (r, (r = 5:7; 1.0)); t[1][1] + t[2]),         nothing,    nothing),
    # An index that assigns the name of its array, or of an index before it.
    (:indexed,         :(a[(a = ones(n); 1)]),                                      nothing,    nothing),
    (:indexed_matrix,  :(m = zeros(2, 2); m[(m = ones(2, 2); 1), 1]),               nothing,    nothing),
    (:indexed_tuple,   :(t = (4.0, 5.0); t[(t = (1.0, 2.0); 1)]),                   nothing,    nothing),
    (:indexed_call,    :(k = 3; fill(1.0 * k, 3)[(k = 2; 1)]),                      nothing,    nothing),
    (:indexed_end,     :(a[(a = [5.0]; end)]),                                      "reads `end`", "reads `end`"),
    (:positions,       :(m = zeros(2, 2); m[1, 1] = 3.0; p = [1]; sum(m[p, (p = [2]; 1)])), nothing, nothing),
    # `a[i] = x`: Julia evaluates `x`, then `a`, then `i`.
    (:store,           :(i = 1; a[i] = (i = 2; 9.0); a[1] + 10 * a[2]),             nothing,    nothing),
    (:store_matrix,    :(m = zeros(2, 2); i = 1; m[i, 1] = (i = 2; 9.0); m[1, 1] + 10 * m[2, 1]), nothing, nothing),
    (:store_position,  :(p = [1, 2]; a[p[1]] = (p[1] = 2; 9.0); a[1] + 10 * a[2]),  nothing,    nothing),
    (:store_called,    :(p = [1, 2]; a[p[1]] = set_position!(p); a[1] + 10 * a[2]), nothing,    nothing),
    (:store_index,     :(s = 5.0; a[(s = 7.0; 1)] = s; a[1]),                       nothing,    nothing),
    (:store_slice,     :(b[(a = ones(n); 1:3)] = a; b[1]),                          nothing,    nothing),
    (:store_target,    :(c = a; a[(a = ones(n); 1)] = 7.0; a[1] + 10 * c[1]),       ALIAS,      nothing),
    (:dotted_slice,    :(c = a; a[1:2] .= (a = ones(n); 7.0); a[1] + 10 * c[1]),    ALIAS,      nothing),
    # Keywords run after the positional arguments, those before the `;` first.
    # Julia reads a positional argument that is a name after all of them.
    (:keywords,        :(k = 1.0; scalar_places(0.0, k = (k = k + 1.0; k); l = (k = 3k; k))), nothing, nothing),
    (:keyword_name,    :(k = 1.0; scalar_places(k; k = (k = 2.0; k), l = (k = 3.0; k))),   nothing,    nothing),
    (:keyword_array,   :(array_places(a, (a = ones(n); 2.0); k = 0.5)),             nothing,    nothing),
    (:keyword_call,    :(array_places(identity(a), 1.0; k = (a = ones(n); 0.5))),   nothing,    nothing),
    (:keyword_order,   :(array_places(b, 1.0; l = a, k = (a = ones(n); 0.5))),      nothing,    nothing),
    (:keyword_view,    :(array_places(view(a, [1, 2]); k = (a[1] = 9.0; 0.5))),     nothing,    nothing),
]
for (name, body, _, _) in CASES
    f = Symbol(:run_, name)
    @eval @traceable function $f(x)
        n = length(x)
        a = fill(4.0, n)
        b = ones(n)
        $body
    end
    @eval @kernel $name(x::Vector{Float64}) = begin
        y = $f(x)
    end
end
# Nothing here assigns an earlier operand's array.
@traceable function run_unrelated(x)
    a = fill(4.0, length(x))
    b = ones(length(x))
    first_plus(a, (b = x .* 2.0; b[1])) + (sum(a) + (a = ones(length(x)); 1.0)) + first_field((a[1:1], (a = b; 1.0)))
end
@kernel unrelated(x::Vector{Float64}) = begin
    y = run_unrelated(x)
end
@traceable function run_new_slice(x)
    p = [1, 2]
    a = zeros(3)
    a[p[1]:p[2]] = view(x, 1:2) .* 2.0
    a[1]
end
@kernel new_slice(x::Vector{Float64}) = begin
    y = run_new_slice(x)
end
kernel(name) = getglobal(CppOperandOrderTests, name)
# Whether the emitted functions copy an array: the runtime ahead of them names no `rk_` local.
copies(name, runtime) = occursin("rk_cpp::copy(rk_", cpp_source(kernel(name); want = :y, runtime))
native(name, x) = getglobal(CppOperandOrderTests, Symbol(:run_, name))(copy(x))
const INPUTS = ([2.0, 3.0, 5.0], [-0.5, 4.0, 0.25])

# The sanitizers' flags where the compiler can build and run a program with them.
function sanitizers(compiler, dir)
    flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    probe = joinpath(dir, "probe")
    write(probe * ".cpp", "int main() { return 0; }\n")
    ok = success(pipeline(`$compiler $flags $probe.cpp -o $probe`; stderr = devnull)) &&
        success(pipeline(`$probe`; stderr = devnull))
    ok ? flags : String[]
end

@testset "C++ operands that a later operand changes: $runtime" for (column, runtime) in ((3, :exceptions), (4, :portable))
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
    calls = [runtime === :portable ?
        "{ double out = 0; int status = $name(x, 3, &out); std::printf(\"%d %.17g\\n\", status, out); }" :
        "std::printf(\"0 %.17g\\n\", $name(x, 3));" for name in translated]
    program = """
    $(join(sources, "\n"))
    #include <cstdio>
    int main() {
      const double inputs[][3] = {$(join(("{" * join(x, ", ") * "}" for x in INPUTS), ", "))};
      for (const auto& x : inputs) {
        $(join(calls, "\n    "))
      }
    }
    """
    mktempdir() do dir
        file, binary = joinpath(dir, "operands.cpp"), joinpath(dir, "operands")
        write(file, program)
        run(`$compiler -std=c++17 $(sanitizers(compiler, dir)) $file -o $binary`)
        results = split.(readlines(`$binary`))
        @test length(results) == length(translated) * length(INPUTS)
        for ((x, name), (status, value)) in zip(((x, name) for x in INPUTS for name in translated), results)
            @testset "$name" begin
                @test status == "0"
                @test parse(Float64, value) == native(name, x)
            end
        end
    end
end

@testset "C++ operands that nothing changes get no local of their own" begin
    @test !occursin("rk_kept", cpp_source(unrelated; want = :y, runtime = :portable))
    @test occursin("rk_kept", cpp_source(call; want = :y, runtime = :portable))
    # A new array held until the slice's positions are read is not copied.
    @test !copies(:new_slice, :exceptions) && !copies(:new_slice, :portable)
    @test copies(:store_slice, :exceptions) && copies(:store_slice, :portable)
end

end
