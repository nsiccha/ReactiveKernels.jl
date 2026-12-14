module CppCumulativeTests

using ReactiveKernels, Test, Libdl, Enzyme
using ReactiveKernels: cpp_source, _cpp_type

const TYPES = (Float32, Float64, Int32, Int64, UInt32, UInt64, Bool)
const RUNTIMES = (:portable, :exceptions)
for T in TYPES
    name = Symbol(:cumulative_, T)
    @eval @kernel $name(q::Vector{$T}, d::Int64) = begin
        result = cumsum(q; dims=d)
    end
    R = Base.promote_op(Base.add_sum, T, T)
    @eval function call_prefix(fn, q::Vector{$T}, d)
        out, count = Vector{$R}(undef, length(q)), Ref(Int64(-1))
        status = ccall(fn, Cint,
            (Ptr{$T}, Int64, Int64, Ptr{$R}, Int64, Ref{Int64}),
            q, length(q), d, out, length(out), count)
        status, out, count[]
    end
end

@kernel cumulative_default(q::Vector{Float64}) = begin
    result = cumsum(q)
end
# Prefix sums of vectors the body owns or views, whose result it reads again.
@kernel cumulative_ordered(q::Vector{Float64}) = begin
    steps = [i == 1 ? q[i] : exp(q[i]) for i in 1:length(q)]
    ordered = cumsum(steps)
    result = ordered .+ sum(ordered)
end
@kernel cumulative_tail(q::Vector{Float64}) = begin
    result = cumsum(q[2:length(q)])
end
@kernel cumulative_flags(q::Vector{Float64}) = begin
    result = cumsum([x > 0 for x in q])
end
@kernel cumulative_range(q::Vector{Float64}) = begin
    result = cumsum(1:length(q))
end
const VECTORS = (; cumulative_default, cumulative_ordered, cumulative_tail,
                 cumulative_flags, cumulative_range)
@kernel cumulative_loss(q::Vector{Float64}, d::Int64) = begin
    result = d == 0 ? 0.0 : begin
        prefix = cumsum(q; dims=d)
        sum(i * prefix[i] for i in 1:length(prefix); init=0.0)
    end
end

# An entry of the exception runtime behind the portable one's C signature:
# it returns its length, and throws where the portable entry returns status 1.
function checked_entry(name, T, R; dims)
    d, pass = dims ? ("int64_t d, ", "d, ") : ("", "")
    """
    extern "C" int checked_$name(const $(_cpp_type(T))* q, int64_t n, $d$(_cpp_type(R))* out,
                                 int64_t capacity, int64_t* count) {
      try { *count = $name(q, n, $(pass)out, capacity); return 0; }
      catch (const std::invalid_argument&) { return 1; }
    }
    """
end

function check_accumulation(runtime)
    sources = [cpp_source(getfield(@__MODULE__, Symbol(:cumulative_, T));
        want=:result, name=Symbol(:cumulative_, T), runtime) for T in TYPES]
    natives = map(spec -> prepare(spec; want=:result), VECTORS)
    for (name, spec) in pairs(VECTORS)
        push!(sources, cpp_source(spec; want=:result, name, runtime))
    end
    @test all(s -> occursin("throw ", s) == (runtime === :exceptions), sources)
    prefix = runtime === :exceptions ? "checked_" : ""
    if runtime === :exceptions
        for T in TYPES
            push!(sources, checked_entry("cumulative_$T", T,
                Base.promote_op(Base.add_sum, T, T); dims=true))
        end
        for (name, native) in pairs(natives)
            push!(sources, checked_entry(name, Float64, eltype(native([1.0])); dims=false))
        end
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "compiled checks need a C++17 compiler"
        return
    end
    flags = runtime === :portable ? ["-fno-exceptions"] : String[]
    mktempdir() do dir
        file, library = joinpath(dir, "prefix.cpp"), joinpath(dir, "prefix." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared $flags -Wall -Werror $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            for T in TYPES
                fn = Libdl.dlsym(handle, Symbol(prefix, :cumulative_, T))
                # Cancellation distinguishes Julia's pairwise prefixes from
                # a serial sum, including immediately around its split size.
                pattern = T <: AbstractFloat ? T[1e16, -1e16, 1, -2, 0.5] :
                    T === Bool ? Bool[true, false, true] : T[typemax(T), 1, 0, 3]
                for n in (0, 1, 3, 127, 128, 129, 257, 513), d in (1, 2, 4)
                    q = [pattern[mod1(i, length(pattern))] for i in 1:n]
                    before = copy(q)
                    status, out, count = call_prefix(fn, q, d)
                    @test status == 0
                    @test count == n
                    @test isequal(out, cumsum(q; dims=d))
                    @test q == before
                end
                @test first(call_prefix(fn, T[], 0)) == 1
                @test first(call_prefix(fn, pattern, -1)) == 1
            end
            for (name, native) in pairs(natives), n in (0, 1, 3, 129, 300)
                q = name === :cumulative_ordered ? sin.(1.0:n) :
                    [(1e16, -1e16, 1.0)[mod1(i, 3)] for i in 1:n]
                before, expected = copy(q), native(q)
                out, count = similar(expected), Ref(Int64(-1))
                @test ccall(Libdl.dlsym(handle, Symbol(prefix, name)), Cint,
                    (Ptr{Float64}, Int64, Ptr{Cvoid}, Int64, Ref{Int64}),
                    q, length(q), out, length(out), count) == 0
                @test count[] == length(expected)
                @test name === :cumulative_ordered ? out ≈ expected : isequal(out, expected)
                @test q == before
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "C++ cumulative sums match Julia accumulation: $runtime" for runtime in RUNTIMES
    check_accumulation(runtime)
end

# The exception runtime emits no gradient entry: its caller differentiates the
# numerical function with static Enzyme.
const EXCEPTIONS_GRADIENT = """
extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
static double loss(const double* q, int64_t n, int64_t d) { return cumulative_loss(q, n, d); }
extern "C" int cumulative_loss_gradient(const double* q, int64_t n, int64_t d, double* value, double* dq) {
  *value = loss(q, n, d);
  for (int64_t i = 0; i < n; ++i) dq[i] = 0.0;
  __enzyme_autodiff((void*)loss, enzyme_dup, q, dq, enzyme_const, n, enzyme_const, d);
  return 0;
}
"""

function check_reverse(runtime)
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang, opt = Sys.which("clang++-21"), Sys.which("opt-21")
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    portable = runtime === :portable
    source = portable ? cpp_source(cumulative_loss; want=:result, name=:cumulative_loss,
        runtime, gradient=:q) :
        cpp_source(cumulative_loss; want=:result, name=:cumulative_loss, runtime) * EXCEPTIONS_GRADIENT
    flags = portable ? ["-fno-exceptions"] : String[]
    mktempdir() do dir
        file, ll, ell, bc, library = (joinpath(dir, "prefix" * ext) for ext in
            (".cpp", ".ll", ".e.ll", ".bc", "." * Libdl.dlext))
        write(file, source)
        run(`$clang -std=c++17 -O2 -fPIC $flags -S -emit-llvm $file -o $ll`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
        run(`$opt -passes=default\<O2\> $ell -o $bc`)
        run(`$clang -shared -fPIC $bc -o $library`)
        handle = Libdl.dlopen(library)
        try
            native = prepare(cumulative_loss; want=:result)
            fn = Libdl.dlsym(handle, :cumulative_loss_gradient)
            for n in (0, 1, 128, 129, 257, 513), d in (0, 1, 2)
                q = sin.(Float64.(1:n)) ./ 10
                before, native_dq = copy(q), zero(q)
                Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                    Enzyme.Duplicated(q, native_dq), Enzyme.Const(d))
                value, dq = Ref(NaN), fill(NaN, n)
                @test ccall(fn, Cint,
                    (Ptr{Float64}, Int64, Int64, Ref{Float64}, Ptr{Float64}),
                    q, n, d, value, dq) == 0
                @test value[] ≈ native(q, d) atol=1e-12
                @test dq ≈ native_dq atol=1e-12
                @test q == before
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "Ordinary native and static Enzyme through cumulative sums: $runtime" for runtime in RUNTIMES
    check_reverse(runtime)
end

end # module
