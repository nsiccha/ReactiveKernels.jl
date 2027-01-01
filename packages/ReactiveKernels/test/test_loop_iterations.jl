module LoopIterationTests
# From Julia 1.12 on, macro hygiene returns the iteration of every `for` loop
# as a block, one iteration included: `for i in 1:n` comes back as
# `for begin var"#1#i" = 1:n end`, where 1.10 and 1.11 return the assignment
# itself. `cpp_source` then refused every authored loop of a compiled body
# (`unsupported loop iterator`). `compile` now gives every program the single
# assignment (`_single_loop_iterations`, codegen.jl). The block form is built
# by hand below, so the checks run on every Julia version, not only where
# hygiene makes it.
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, jax_source, compile
include("../../ReactiveKernelsJAX/test/jax_python.jl")

const BLOCK_LOOP = Expr(:for, Expr(:block, :(i = 1:length(q))), :(s += w * q[i]))

@kernel authored_loop(q::Vector{Float64}, w::Float64) = begin
    lp = begin
        s = 0.0
        for i in 1:length(q)
            s += w * q[i]
        end
        s
    end
end
@eval @kernel block_loop(q::Vector{Float64}, w::Float64) = begin
    lp = begin
        s = 0.0
        $BLOCK_LOOP
        s
    end
end

# An embedded kernel's loop, called in a lazy arm: the emitters read the
# embedded kernel's compiled body there, not its recipe source.
@kernel embedded_loop(q::Vector{Float64}, w::Float64) = begin
    lp = begin
        s = 0.0
        for i in 1:length(q)
            s += w * q[i]
        end
        s
    end
end
@kernel arm_loop(q::Vector{Float64}, w::Float64) = begin
    lp = w <= 0 ? 0.0 : embedded_loop(q, w)
end

loops(ex) = ex isa Expr ?
    [ex.head === :for ? Any[ex] : Any[]; (l for a in ex.args for l in loops(a))...] : Any[]

@testset "the loop that `@simd` expands to has one iteration" begin
    # From Julia 1.13 on `@simd` gives the block. The passes over a plate's program
    # read the assignment, before the program is compiled.
    expanded = ReactiveKernels._simd_loop(:(for i in r; s += i; end))
    @test Meta.isexpr(only(loops(expanded)).args[1], :(=), 2)
end

@testset "loop iterations of a compiled program" begin
    one = :((constants, callables, q, w) -> begin
        s = 0.0
        $BLOCK_LOOP
        s
    end)
    f = compile(one)
    loop = only(loops(ReactiveKernels._program_expression(f)))
    @test Meta.isexpr(loop.args[1], :(=), 2)
    @test loop.args[1].args[1] === :i
    @test f((), (), [1.0, 2.0, 3.0], 2.0) == 12.0
    # A loop over several iterations keeps its block.
    two = :((constants, callables, n) -> begin
        s = 0
        for i in 1:n, j in 1:i
            s += j
        end
        s
    end)
    g = compile(two)
    loop = only(loops(ReactiveKernels._program_expression(g)))
    @test Meta.isexpr(loop.args[1], :block)
    @test count(a -> !(a isa LineNumberNode), loop.args[1].args) == 2
    @test g((), (), 3) == 10
    # The input program is not written.
    @test Meta.isexpr(BLOCK_LOOP.args[1], :block)
    @test Meta.isexpr(only(loops(one)).args[1], :block)
end

# `jax_source` lowers an authored loop from its recipe source, which hygiene
# does not rewrite; the hand-built block stands in for hygiene's output only
# where a compiled body is read (`cpp_source`, an embedded kernel).
@testset "an authored loop in C++ and JAX: $name" for (name, k, jax) in
        (("authored", authored_loop, true), ("block", block_loop, false),
         ("arm", arm_loop, false))
    native = prepare(k; want = :lp)
    src = cpp_source(k; want = :lp, name = Symbol(:loop_, name), runtime = :portable)
    # The authored loop is one runtime loop over its range, whatever the
    # data's length (the runtime's own helpers loop in other forms).
    @test count(r"for \(const int64_t \w+ : ", src) == 1
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to run the emitted loop"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "loop.cpp"), joinpath(dir, "loop." * Libdl.dlext)
            write(file, src)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                ptr = Libdl.dlsym(handle, Symbol(:loop_, name))
                output = Ref(-99.0)
                for n in (0, 1, 7)
                    q = collect(0.5 .+ 0.25 .* (0:n-1))
                    @test ccall(ptr, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                                q, n, 1.5, output) == 0
                    @test output[] ≈ native(q, 1.5)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
    if jax
        jsrc = jax_source(k; want = :lp)
        if rk_jax_available()
            for n in (1, 7)
                q = collect(0.5 .+ 0.25 .* (0:n-1))
                got = rk_jax_evaluate(jsrc, :kernel, (q, 1.5); grad = true)
                @test got.value ≈ native(q, 1.5)
                @test got.grad ≈ fill(1.5, n)
            end
        else
            @test_skip "RK_JAX_PYTHON names no Python with jax"
        end
    end
end

end
