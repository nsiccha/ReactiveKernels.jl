module CppBranchLocalTests

# Julia's `if` opens no scope: a local first assigned in the arms of a
# conditional is defined after it on every path that assigned it. cpp_source
# declares such a local before the conditional when every arm that completes
# assigns it one type, and the arms assign that storage. A read after the
# conditional of a local some completing path leaves unassigned refuses, since
# Julia raises UndefVarError on that path.

using ReactiveKernels, Test, Libdl, Enzyme

@kernel both_arms(x::Float64, flag::Bool) = begin
    result = begin
        if flag
            y = x + 1.0
        else
            y = x - 1.0
        end
        y * 2.0
    end
end
# The arms inside a loop body, read later in the same iteration.
@kernel loop_arms(x::Float64, flag::Bool, n::Int64) = begin
    result = begin
        total = 0.0
        k = 0
        while k < n
            if flag
                y = x + k
            else
                y = x - k
            end
            total = total + y
            k = k + 1
        end
        total
    end
end
# One arm keeps the borrowed input, the other allocates: the portable local
# borrows, and the exception runtime has no common storage for the two.
@kernel loop_arms_vector(x::Vector{Float64}, flag::Bool, n::Int64) = begin
    result = begin
        total = 0.0 * x
        k = 0
        while k < n
            if flag
                y = x
            else
                y = -x
            end
            total = total + y
            k = k + 1
        end
        total
    end
end
@kernel owned_arms(x::Vector{Float64}, flag::Bool) = begin
    result = begin
        if flag
            y = x .+ 1.0
        else
            y = 3.0 .* x
        end
        y .* 2.0
    end
end
@kernel value_arms(x::Float64, flag::Bool) = begin
    result = begin
        z = flag ? (y = x * x) : (y = exp(x))
        y + z
    end
end
@kernel chained_arms(x::Float64, k::Int64) = begin
    result = begin
        if k == 1
            y = x
        elseif k == 2
            y = 2.0 * x
        else
            if x > 0.0
                y = x * x
            else
                y = -x
            end
        end
        y + 1.0
    end
end
# Only the arm that completes types the local.
@kernel throwing_arm(x::Float64) = begin
    result = begin
        if x > 0.0
            y = log(x)
        else
            throw(DomainError(x, "nonpositive"))
        end
        y + 1.0
    end
end
@kernel skipping_arm(x::Float64, n::Int64) = begin
    result = begin
        total = 0.0
        for i in 1:n
            if i == 2
                continue
            else
                y = i * x
            end
            total += y
        end
        total
    end
end
@kernel typed_arms(x::Float64, flag::Bool) = begin
    result = begin
        if flag
            y::Float64 = 1
        else
            y = x
        end
        y * x
    end
end
@kernel tuple_arms(x::Float64, flag::Bool) = begin
    result = begin
        if flag
            a, b = x, 2.0
        else
            a, b = 3.0, x
        end
        a * b
    end
end
# A local one arm assigns needs no storage after the conditional unless read there.
@kernel one_arm_unread(x::Float64, flag::Bool) = begin
    result = begin
        total = x
        if flag
            y = x + 1.0
            total = y * y
        end
        total
    end
end
@kernel one_arm(x::Float64, flag::Bool) = begin
    result = begin
        if flag
            y = x + 1.0
        end
        y * 2.0
    end
end
@kernel short_circuit(x::Float64, flag::Bool) = begin
    result = begin
        flag && (y = x; true)
        y * 2.0
    end
end
@kernel typed_differently(x::Float64, flag::Bool) = begin
    result = begin
        if flag
            y = 1
        else
            y = x
        end
        y * x
    end
end

scalar_call(f, x, flag::Bool) = (out = Ref(NaN);
    (ccall(f, Cint, (Cdouble, Bool, Ref{Cdouble}), x, flag, out), out[]))
scalar_call(f, x, n::Int64) = (out = Ref(NaN);
    (ccall(f, Cint, (Cdouble, Int64, Ref{Cdouble}), x, n, out), out[]))
scalar_call(f, x, flag::Bool, n::Int64) = (out = Ref(NaN);
    (ccall(f, Cint, (Cdouble, Bool, Int64, Ref{Cdouble}), x, flag, n, out), out[]))
scalar_call(f, x::Float64) = (out = Ref(NaN);
    (ccall(f, Cint, (Cdouble, Ref{Cdouble}), x, out), out[]))
function vector_call(f, x, flag)
    out, n = zeros(length(x)), Ref{Int64}(-1)
    status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Bool, Ptr{Cdouble}, Int64, Ref{Int64}),
                   x, length(x), flag, out, length(out), n)
    status, out[1:max(n[], 0)]
end
function vector_call(f, x, flag, count)
    out, n = zeros(length(x)), Ref{Int64}(-1)
    status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Bool, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                   x, length(x), flag, count, out, length(out), n)
    status, out[1:max(n[], 0)]
end
exceptions_call(f, x, flag::Bool) = ccall(f, Cdouble, (Cdouble, Bool), x, flag)
exceptions_call(f, x, n::Int64) = ccall(f, Cdouble, (Cdouble, Int64), x, n)
exceptions_call(f, x, flag::Bool, n::Int64) = ccall(f, Cdouble, (Cdouble, Bool, Int64), x, flag, n)
exceptions_call(f, x::Float64) = ccall(f, Cdouble, (Cdouble,), x)

# Scalar kernels, their inputs, and whether the exception runtime runs them.
const SCALAR_CASES = (
    (:both_arms, both_arms, [(1.5, true), (1.5, false), (-2.0, true)]),
    (:loop_arms, loop_arms, [(1.5, flag, n) for flag in (true, false) for n in (0, 1, 3)]),
    (:value_arms, value_arms, [(0.5, true), (0.5, false), (-1.5, false)]),
    (:chained_arms, chained_arms, [(1.5, k) for k in (1, 2, 3)] ∪ [(-1.5, 3)]),
    (:throwing_arm, throwing_arm, [(2.0,), (0.5,)]),
    (:skipping_arm, skipping_arm, [(1.5, n) for n in (0, 1, 2, 5)]),
    (:typed_arms, typed_arms, [(1.5, true), (1.5, false)]),
    (:tuple_arms, tuple_arms, [(1.5, true), (1.5, false)]),
    (:one_arm_unread, one_arm_unread, [(1.5, true), (1.5, false)]),
)

function compile(sources, dir, name; flags = String[])
    path = joinpath(dir, name * ".cpp")
    library = joinpath(dir, name * "." * Libdl.dlext)
    write(path, join(sources, "\n"))
    run(`$(Sys.which("c++")) -std=c++17 -O1 -fPIC -shared $flags $path -o $library`)
    library
end

@testset "C++ locals first assigned in conditional arms" begin
    for runtime in (:portable, :exceptions)
        for (name, spec, _) in SCALAR_CASES
            @test cpp_source(spec; want=:result, runtime) isa String
        end
        @test cpp_source(owned_arms; want=:result, runtime) isa String
        # One plan emits one text.
        @test cpp_source(both_arms; want=:result, runtime) == cpp_source(both_arms; want=:result, runtime)
        for (spec, reason) in ((one_arm, "only some paths"), (short_circuit, "only some paths"),
                               (typed_differently, "different types"))
            error = try
                cpp_source(spec; want=:result, runtime)
                nothing
            catch e
                e
            end
            @test error isa CppEmissionError
            @test occursin(reason, sprint(showerror, error))
        end
    end
    @test cpp_source(loop_arms_vector; want=:result, runtime=:portable) isa String
    @test_throws CppEmissionError cpp_source(loop_arms_vector; want=:result, runtime=:exceptions)

    # The emitted local is declared before the conditional, as for a local
    # assigned before it.
    source = cpp_source(both_arms; want=:result, runtime=:portable)
    declaration = match(r"double (rk__?y\w*)\{\};", source)
    @test declaration !== nothing
    @test findnext("if (rk_flag", source, last(findfirst(declaration.match, source))) !== nothing
    @test count("$(declaration[1]) = ", source) == 2
    @test !occursin("auto $(declaration[1])", source)

    native_one_arm = prepare(one_arm; want=:result)
    @test native_one_arm(1.5, true) == 5.0
    @test_throws UndefVarError native_one_arm(1.5, false)

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for execution checks"
    else
        mktempdir() do dir
            portable = compile(vcat(
                [cpp_source(spec; want=:result, runtime=:portable, name=Symbol("portable_", name))
                 for (name, spec, _) in SCALAR_CASES],
                cpp_source(loop_arms_vector; want=:result, runtime=:portable, name=:portable_loop_arms_vector),
                cpp_source(owned_arms; want=:result, runtime=:portable, name=:portable_owned_arms)),
                dir, "portable")
            exceptions = compile(vcat(
                [cpp_source(spec; want=:result, runtime=:exceptions, name=Symbol("exceptions_", name))
                 for (name, spec, _) in SCALAR_CASES]), dir, "exceptions")
            handles = Libdl.dlopen.((portable, exceptions))
            try
                for (name, spec, inputs) in SCALAR_CASES
                    native = prepare(spec; want=:result)
                    p = Libdl.dlsym(handles[1], Symbol("portable_", name))
                    e = Libdl.dlsym(handles[2], Symbol("exceptions_", name))
                    for args in inputs
                        @test scalar_call(p, args...) === (Cint(0), native(args...))
                        @test exceptions_call(e, args...) === native(args...)
                    end
                end
                # The arm that throws reports its domain error.
                @test_throws DomainError prepare(throwing_arm; want=:result)(-1.0)
                @test first(scalar_call(Libdl.dlsym(handles[1], :portable_throwing_arm), -1.0)) == 4
                native = prepare(loop_arms_vector; want=:result)
                f = Libdl.dlsym(handles[1], :portable_loop_arms_vector)
                for x in (Float64[], [1.0, 2.0]), flag in (true, false), n in (0, 2)
                    @test vector_call(f, x, flag, n) == (0, native(x, flag, n))
                end
                native = prepare(owned_arms; want=:result)
                f = Libdl.dlsym(handles[1], :portable_owned_arms)
                for x in (Float64[], [1.0, -2.0]), flag in (true, false)
                    @test vector_call(f, x, flag) == (0, native(x, flag))
                end
            finally
                Libdl.dlclose.(handles)
            end
        end
    end
end

@testset "Ordinary reverse through C++ locals first assigned in arms" begin
    cases = ((:both_arms, both_arms, (true, false)), (:value_arms, value_arms, (true, false)),
             (:loop_arms, loop_arms, ((true, 3), (false, 3))), (:chained_arms, chained_arms, (1, 2, 3)),
             (:skipping_arm, skipping_arm, (0, 5)))
    point = 1.25
    reference = Dict(name => [Enzyme.autodiff(Enzyme.Reverse, prepare(spec; want=:result), Enzyme.Active,
                                  Enzyme.Active(point), Enzyme.Const.(Tuple(rest))...)[1][1]
                              for rest in (r isa Tuple ? r : (r,) for r in rests)]
                     for (name, spec, rests) in cases)
    @test reference[:both_arms] == [2.0, 2.0]
    @test reference[:loop_arms] == [3.0, 3.0]
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        for runtime in (:portable, :exceptions)
            sources = [cpp_source(spec; want=:result, name=name, runtime) for (name, spec, _) in cases]
            push!(sources, """
                #include <cstdio>
                extern "C" { extern int enzyme_const;
                    double __enzyme_autodiff(void*, ...); }
                """)
            calls = String[]
            for (name, spec, rests) in cases, rest in rests
                # Integer constants reach the wrapper as int64_t, then the kernel's type.
                rest = rest isa Tuple ? rest : (rest,)
                values = ["int64_t($(Int(r)))" for r in rest]
                parameters = join(("int64_t a$i" for i in eachindex(rest)), ", ")
                arguments = join((r isa Bool ? "static_cast<bool>(a$i)" : "a$i" for (i, r) in enumerate(rest)), ", ")
                wrapper = "f$(length(calls) + 1)"
                call = runtime === :portable ?
                    "double out = 0; if ($name(x, $arguments, &out)) return 1e300; return out;" :
                    "return $name(x, $arguments);"
                push!(sources, "static double $wrapper(double x, $parameters) { $call }")
                constants = join(("enzyme_const, " * v for v in values), ", ")
                push!(calls, "std::printf(\"%.17g %.17g\\n\", $wrapper($point, $(join(values, ", "))), " *
                             "__enzyme_autodiff((void*)$wrapper, $point, $constants));")
            end
            push!(sources, "int main() {\n" * join(calls, "\n") * "\n}")
            mktempdir() do directory
                source, primal, differentiated, executable =
                    [joinpath(directory, name) for name in ("arms.cpp", "primal.ll", "reverse.ll", "reverse")]
                write(source, join(sources, "\n"))
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$clang -std=c++17 -O2 $flags -S -emit-llvm $source -o $primal`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $primal -o $differentiated`)
                run(`$clang -O2 $differentiated -o $executable`)
                rows = [parse.(Float64, split(line)) for line in readlines(`$executable`)]
                expected = [[prepare(spec; want=:result)(point, (rest isa Tuple ? rest : (rest,))...),
                             reference[name][j]]
                            for (name, spec, rests) in cases for (j, rest) in enumerate(rests)]
                @test length(rows) == length(expected)
                for (row, want) in zip(rows, expected)
                    @test row ≈ want
                end
            end
        end
    end
end

end
