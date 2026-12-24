module CppBranchLocalTests

# Julia's `if` opens no scope: a local first assigned in the arms of a
# conditional is defined after it on every path that assigned it. cpp_source
# declares such a local before the conditional when every arm that completes
# assigns it one type, and the arms assign that storage. A read after the
# conditional of a local some completing path leaves unassigned refuses, since
# Julia raises UndefVarError on that path.
#
# Julia also rebinds a local to whichever array is assigned to it. A local whose
# storage owns its array and that is assigned a borrowed input stores a copy;
# its value is then borrowed, so writing it refuses as writing the input does,
# after a conditional or loop through which some path may have made it so.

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

@kernel owned_then_input(x::Vector{Float64}, flag::Bool) = begin
    result = begin
        y = zeros(Float64, length(x))
        if flag
            y = x
        end
        y .* 2.0
    end
end
@kernel input_then_owned(x::Vector{Float64}, flag::Bool) = begin
    result = begin
        y = x
        if flag
            y = zeros(Float64, length(x))
        end
        y .* 2.0
    end
end
@kernel loop_input_into_owned(x::Vector{Float64}, n::Int64) = begin
    result = begin
        y = zeros(Float64, length(x))
        k = 0
        while k < n
            y = x
            k = k + 1
        end
        y .* 2.0
    end
end
# A local made owned again may be written again.
@kernel owned_again(x::Vector{Float64}, flag::Bool) = begin
    result = begin
        y = zeros(Float64, length(x))
        if flag
            y = x
        end
        y = 3.0 .* y
        y[1] = 5.0
        y
    end
end
# Each arm starts from the ownership before the conditional.
@kernel written_in_other_arm(x::Vector{Float64}, flag::Bool) = begin
    result = begin
        y = zeros(Float64, length(x))
        if flag
            y = x
        else
            y[1] = 2.0
        end
        y .* 2.0
    end
end
@kernel tuple_input(x::Vector{Float64}, flag::Bool) = begin
    result = begin
        t = (zeros(Float64, length(x)), 1.0)
        if flag
            t = (x, 2.0)
        end
        t[1] .* t[2]
    end
end
# Julia writes the input `x` through `y` on the paths that assigned it.
# A kernel refuses a statement that writes into an input; a function whose name
# does not say that it writes is found by the translation.
@traceable function written_in_written_after_input(x, flag)
    y = zeros(Float64, length(x))
    if flag
        y = x
    end
    y[1] = 1.0
    y
end
@kernel written_after_input(x::Vector{Float64}, flag::Bool) = begin
    result = written_in_written_after_input(x, flag)
end
@traceable function written_in_written_before_input(x, n)
    y = zeros(Float64, length(x))
    k = 0
    while k < n
        y[1] = 1.0
        y = x
        k = k + 1
    end
    y
end
@kernel written_before_input(x::Vector{Float64}, n::Int64) = begin
    result = written_in_written_before_input(x, n)
end
# A kernel called as a helper rebinds its own parameter, not the caller's local.
@kernel rebinding_helper(p::Vector{Float64}) = begin
    total = begin
        p = 3.0 .* p
        sum(p)
    end
end
@kernel rebinding_caller(x::Vector{Float64}) = begin
    result = begin
        y = 2.0 .* x
        s = rebinding_helper(y)
        y .+ s
    end
end
# Julia writes the caller's vector through the parameter before rebinding it:
# portable arrays share their data, the exception runtime's parameter is a copy.
@traceable function writing_helper(p)
    p[1] = 0.0
    p = 3.0 .* p
    sum(p)
end
@kernel writing_caller(x::Vector{Float64}) = begin
    result = begin
        y = 2.0 .* x
        s = writing_helper(y)
        y .+ s
    end
end

# Conditionals nested `depth` deep in one body: level k first assigns `y_k` in
# both arms, and its first arm holds level k + 1 and builds `y_k` from
# `y_(k+1)`. With `vector`, the first arm allocates `y_k` and writes it, and the
# second keeps the borrowed input: the arms of every level disagree on the
# local's ownership, so the declared local borrows, and the first arm keeps the
# array it allocated, writable, in a local of its own until it completes.
function nested_arms(name, depth; vector = false)
    y(k) = Symbol(:y, k)
    body = :(if c > $depth; $(y(depth)) = $(vector ? :(x .* 2.0) : :(x * 2.0)); else; $(y(depth)) = x; end)
    for k in depth-1:-1:1
        first = vector ? quote
            $body
            $(y(k)) = $(y(k + 1)) .+ 1.0
            $(y(k))[1] = $(Float64(k))
        end : quote
            $body
            $(y(k)) = $(y(k + 1)) + 1.0
        end
        second = vector ? :($(y(k)) = x) : :($(y(k)) = x - $(Float64(k)))
        body = :(if c > $k; $first; else; $second; end)
    end
    T = vector ? :(Vector{Float64}) : :Float64
    Core.eval(@__MODULE__, :(@kernel $name(x::$T, c::Int64) = begin
        result = begin
            $body
            $(vector ? :(sum(y1)) : :(y1 * 1.0))
        end
    end))
end
nested_arms(:nested_scalar, 6)
nested_arms(:nested_vector, 6; vector = true)
nested_arms(:deep_scalar, 20)

# Scalar losses through a reassigned local, for reverse mode.
@kernel reassigned_loss(x::Vector{Float64}, flag::Bool) = begin
    result = begin
        y = zeros(Float64, length(x))
        if flag
            y = x
        end
        sum(y .* y)
    end
end
@kernel loop_reassigned_loss(x::Vector{Float64}, n::Int64) = begin
    result = begin
        y = 2.0 .* x
        k = 0
        while k < n
            y = x
            k = k + 1
        end
        sum(y .* y)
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
function vector_call(f, x)
    out, n = zeros(length(x)), Ref{Int64}(-1)
    status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                   x, length(x), out, length(out), n)
    status, out[1:max(n[], 0)]
end
function vector_call(f, x, flag::Bool)
    out, n = zeros(length(x)), Ref{Int64}(-1)
    status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Bool, Ptr{Cdouble}, Int64, Ref{Int64}),
                   x, length(x), flag, out, length(out), n)
    status, out[1:max(n[], 0)]
end
function vector_call(f, x, count::Int64)
    out, n = zeros(length(x)), Ref{Int64}(-1)
    status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                   x, length(x), count, out, length(out), n)
    status, out[1:max(n[], 0)]
end
function exceptions_vector_call(f, x)
    out = zeros(length(x))
    out[1:ccall(f, Int64, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64), x, length(x), out, length(out))]
end
function exceptions_vector_call(f, x, flag::Bool)
    out = zeros(length(x))
    out[1:ccall(f, Int64, (Ptr{Cdouble}, Int64, Bool, Ptr{Cdouble}, Int64), x, length(x), flag, out, length(out))]
end
function exceptions_vector_call(f, x, count::Int64)
    out = zeros(length(x))
    out[1:ccall(f, Int64, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64), x, length(x), count, out, length(out))]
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

# Vector kernels, their inputs, and whether the exception runtime translates them.
const REASSIGNED_CASES = (
    (:owned_then_input, owned_then_input, [([1.0, 2.0], true), ([1.0, 2.0], false), (Float64[], true)], true),
    (:input_then_owned, input_then_owned, [([1.0, 2.0], true), ([1.0, 2.0], false)], false),
    (:loop_input_into_owned, loop_input_into_owned, [([1.0, 2.0], n) for n in (0, 1, 2)], true),
    (:owned_again, owned_again, [([1.0, 2.0], true), ([1.0, 2.0], false)], true),
    (:written_in_other_arm, written_in_other_arm, [([1.0, 2.0], true), ([1.0, 2.0], false)], true),
    (:tuple_input, tuple_input, [([1.0, 2.0], true), ([1.0, 2.0], false)], false),
    (:rebinding_caller, rebinding_caller, [([1.0, 2.0],), (Float64[],)], true),
    (:writing_caller, writing_caller, [([1.0, 2.0],)], false),
)

@testset "C++ locals reassigned between owned and borrowed arrays" begin
    for (name, spec, _, exceptions) in REASSIGNED_CASES
        @test cpp_source(spec; want=:result, runtime=:portable) isa String
        exceptions && @test cpp_source(spec; want=:result, runtime=:exceptions) isa String
    end
    error = try
        cpp_source(input_then_owned; want=:result, runtime=:exceptions)
    catch e
        e
    end
    @test error isa CppEmissionError
    @test occursin("holds a borrowed array and is assigned an owned one", sprint(showerror, error))
    # The copy keeps the input unwritten: the local's value is borrowed.
    source = cpp_source(owned_then_input; want=:result, runtime=:portable)
    @test occursin(r"rk__?y\w* = rk_cpp::copy\(rk_context, rk_x", source)
    for (spec, runtimes) in ((written_after_input, (:portable, :exceptions)),
                             (written_before_input, (:portable, :exceptions)),
                             (writing_caller, (:exceptions,))), runtime in runtimes
        error = try
            cpp_source(spec; want=:result, runtime)
        catch e
            e
        end
        @test error isa CppEmissionError
        @test occursin("writing a borrowed input", sprint(showerror, error))
    end
    # A rebound parameter has storage of its own: the called kernel's function
    # takes the portable array handle by value, never a reference to the
    # caller's local.
    source = cpp_source(rebinding_caller; want=:result, runtime=:portable)
    @test occursin(r"rk_cpp::array<double> rk_p\w*[,)]", source)
    @test !occursin(r"auto&& rk_p\w* = ", source)
    # Natively that writes the caller's vector.
    x = [3.0, 2.0]
    prepare(written_after_input; want=:result)(x, true)
    @test x == [1.0, 2.0]

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for execution checks"
    else
        mktempdir() do dir
            portable = compile([cpp_source(spec; want=:result, runtime=:portable, name=Symbol("portable_", name))
                                for (name, spec, _, _) in REASSIGNED_CASES], dir, "portable")
            exceptions = compile([cpp_source(spec; want=:result, runtime=:exceptions, name=Symbol("exceptions_", name))
                                  for (name, spec, _, exceptions) in REASSIGNED_CASES if exceptions], dir, "exceptions")
            handles = Libdl.dlopen.((portable, exceptions))
            try
                for (name, spec, inputs, exceptions) in REASSIGNED_CASES
                    native = prepare(spec; want=:result)
                    p = Libdl.dlsym(handles[1], Symbol("portable_", name))
                    for (x, rest...) in inputs
                        expected = native(copy(x), rest...)
                        @test vector_call(p, x, rest...) == (0, expected)
                        exceptions || continue
                        e = Libdl.dlsym(handles[2], Symbol("exceptions_", name))
                        @test exceptions_vector_call(e, x, rest...) == expected
                    end
                end
            finally
                Libdl.dlclose.(handles)
            end
        end
    end
end

# Lowering each arm a first time only to learn the types of the locals it
# assigns first lowered a conditional nested d deep 2^d times (todo 0t5i0ox).
@testset "C++ conditionals nested deep lower each arm once" begin
    for runtime in (:portable, :exceptions)
        source = cpp_source(nested_scalar; want=:result, runtime)
        # Each level declares its local once, before its conditional, and both
        # arms assign that storage.
        for k in 1:6
            @test count(Regex("double rk__?y$(k)\\{\\};"), source) == 1
            @test count(Regex("\\brk__?y$(k) = "), source) == 2
        end
        @test !occursin(r"auto rk__?y", source)
    end
    # The declared local of arms that disagree on ownership borrows; the arm
    # that allocated stores its own array in it where it completes.
    source = cpp_source(nested_vector; want=:result, runtime=:portable)
    for k in 1:6
        @test count(Regex("rk_cpp::view<double> rk__?y$(k)\\{\\};"), source) == 1
        @test occursin(Regex("\\b(rk__?y$(k)) = \\1_2;"), source)
    end
    @test_throws CppEmissionError cpp_source(nested_vector; want=:result, runtime=:exceptions)

    # Lowering 2^20 innermost arms took minutes; each arm once takes milliseconds.
    elapsed = @elapsed source = cpp_source(deep_scalar; want=:result, runtime=:portable)
    @test elapsed < 10
    @test count(r"double rk__?y\d+\{\};", source) == 20

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for execution checks"
    else
        mktempdir() do dir
            portable = compile([cpp_source(nested_scalar; want=:result, runtime=:portable, name=:portable_scalar),
                                cpp_source(nested_vector; want=:result, runtime=:portable, name=:portable_vector)],
                               dir, "portable")
            exceptions = compile([cpp_source(nested_scalar; want=:result, runtime=:exceptions, name=:exceptions_scalar)],
                                 dir, "exceptions")
            handles = Libdl.dlopen.((portable, exceptions))
            try
                scalar, vector = prepare(nested_scalar; want=:result), prepare(nested_vector; want=:result)
                for c in 0:7
                    @test scalar_call(Libdl.dlsym(handles[1], :portable_scalar), 1.25, c) === (Cint(0), scalar(1.25, c))
                    @test exceptions_call(Libdl.dlsym(handles[2], :exceptions_scalar), 1.25, c) === scalar(1.25, c)
                    x = [1.25, -0.5]
                    out = Ref(NaN)
                    status = ccall(Libdl.dlsym(handles[1], :portable_vector), Cint,
                                   (Ptr{Cdouble}, Int64, Int64, Ref{Cdouble}), x, length(x), c, out)
                    @test (status, out[]) === (Cint(0), vector(copy(x), c))
                    @test x == [1.25, -0.5]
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

@testset "Ordinary reverse through C++ locals reassigned to a borrowed input" begin
    x = [0.5, -1.25, 2.0]
    cases = ((:reassigned_loss, reassigned_loss, (true, false)),
             (:loop_reassigned_loss, loop_reassigned_loss, (0, 1, 2)))
    reference = Dict((name, c) => begin
                         dx = zero(x)
                         Enzyme.autodiff(Enzyme.Reverse, prepare(spec; want=:result), Enzyme.Active,
                                         Enzyme.Duplicated(copy(x), dx), Enzyme.Const(c))
                         dx
                     end for (name, spec, constants) in cases for c in constants)
    @test reference[(:reassigned_loss, true)] == 2 .* x
    @test reference[(:reassigned_loss, false)] == zero(x)
    @test reference[(:loop_reassigned_loss, 0)] == 8 .* x
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        for runtime in (:portable, :exceptions)
            sources = [cpp_source(spec; want=:result, name, runtime) for (name, spec, _) in cases]
            push!(sources, """extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }""")
            for (name, spec, constants) in cases
                argument = name === :reassigned_loss ? "static_cast<bool>(c)" : "c"
                call = runtime === :portable ?
                    "double out = 0; return $name(x, n, $argument, &out) ? 1e300 : out;" :
                    "return $name(x, n, $argument);"
                push!(sources, """
                    static double $(name)_loss(const double* x, int64_t n, int64_t c) { $call }
                    extern "C" double $(name)_primal(const double* x, int64_t n, int64_t c) { return $(name)_loss(x, n, c); }
                    extern "C" void $(name)_reverse(const double* x, double* dx, int64_t n, int64_t c) {
                      __enzyme_autodiff((void*)$(name)_loss, enzyme_dup, x, dx, enzyme_const, n, enzyme_const, c);
                    }""")
            end
            mktempdir() do directory
                source, primal, differentiated, library = [joinpath(directory, name) for name in
                    ("reassigned.cpp", "primal.ll", "reverse.bc", "reverse." * Libdl.dlext)]
                write(source, join(sources, "\n"))
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$clang -std=c++17 -O2 $flags -fPIC -S -emit-llvm $source -o $primal`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme $primal -o $differentiated`)
                run(`$clang -O2 -shared -fPIC $differentiated -o $library`)
                handle = Libdl.dlopen(library)
                try
                    for (name, spec, constants) in cases, c in constants
                        f = Libdl.dlsym(handle, Symbol(name, :_primal))
                        r = Libdl.dlsym(handle, Symbol(name, :_reverse))
                        @test ccall(f, Cdouble, (Ptr{Cdouble}, Int64, Int64), x, length(x), Int64(c)) ≈
                              prepare(spec; want=:result)(copy(x), c)
                        dx = zero(x)
                        ccall(r, Cvoid, (Ptr{Cdouble}, Ptr{Cdouble}, Int64, Int64), x, dx, length(x), Int64(c))
                        @test dx ≈ reference[(name, c)]
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
