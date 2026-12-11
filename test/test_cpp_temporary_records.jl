module CppTemporaryRecordsTests
# A field of a record that no local holds: a called function's returned tuple
# read in place (`two(n)[1] * b`), a named tuple's field (`named(n).ramp`), a
# slice of such a field, one inside a loop, and an active vector through one
# under static Enzyme. C++ destroys such a temporary at the end of its
# statement, so a field the emitter bound by reference dangled: the portable
# entry returned status 1 or 5 where native Julia gives the values (snag
# `portable-c-eleme-62626b3e`, from BayesianRegressionModels'
# `hsgp_basis(x; k, domain)[1] * beta`). The emitter now holds such a record
# in a local first, as `t = two(n); t[1] * b` always did.
# The gradient check runs only when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21
# Enzyme plugin. A matrix-vector product (`t[1] * b`) emits the matvec
# runtime, which includes Eigen's headers by default (`test_cpp_matvec.jl`).

using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source
import Eigen_jll

const EIGEN_INCLUDE = joinpath(Eigen_jll.artifact_dir, "include", "eigen3")

@traceable two(n) = (fill(1.0, n, 2), [Float64(j) for j in 1:n])
@traceable named(n) = (ones = fill(1.0, n), ramp = [Float64(j) for j in 1:n])
@traceable doubled(h) = h .* 2.0
@traceable scaled(q) = (q .* 2.0, q .* q)

@kernel tr_product(n::Int64, b::Vector{Float64}) = begin
    f = two(n)[1] * b
end
@kernel tr_passed(n::Int64) = begin
    f = doubled(two(n)[2])
end
@kernel tr_field(n::Int64) = begin
    f = doubled(named(n).ramp)
end
@kernel tr_slice(n::Int64) = begin
    s = sum(two(n)[2][2:n])
end
@kernel tr_loop(n::Int64, m::Int64) = begin
    s = begin
        acc = 0.0
        for k in 1:m
            acc += k * sum(two(n)[2])
        end
        acc
    end
end
@kernel tr_bound(n::Int64, b::Vector{Float64}) = begin
    t = two(n)
    f = t[1] * b
end
@kernel tr_active(q::Vector{Float64}) = begin
    lp = sum(scaled(q)[2]) + sum(scaled(q)[1])
end

const ENTRIES = ((:tr_product, tr_product, (:n, :b), :f), (:tr_passed, tr_passed, (:n,), :f),
                 (:tr_field, tr_field, (:n,), :f), (:tr_slice, tr_slice, (:n,), :s),
                 (:tr_loop, tr_loop, (:n, :m), :s), (:tr_bound, tr_bound, (:n, :b), :f))

# Every `std::get` reads a local or a field of one: no field is taken from a
# call's result, a `std::make_tuple` or a wrapped body.
function fields_of_locals(source)
    for m in eachmatch(r"std::get<[0-9]+>\(", source)
        rest = source[m.offset+ncodeunits(m.match):end]
        occursin(r"^(?:std::get<[0-9]+>\()*rk_[A-Za-z0-9_]*\)", rest) || return false
    end
    true
end

@testset "cpp_source: a field of a returned record read in place" begin
    sources = Dict(name => string(cpp_source(k; have, want, name, runtime = :portable))
                   for (name, k, have, want) in ENTRIES)
    for (name, source) in sources
        @test fields_of_locals(source)
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "compiled checks need a C++17 compiler"
        return
    end
    mktempdir() do dir
        file = joinpath(dir, "temporary_records.cpp")
        library = joinpath(dir, "temporary_records." * Libdl.dlext)
        write(file, join(values(sources), "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -Wall -Werror -isystem $EIGEN_INCLUDE $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            out, len = fill(NaN, 64), Ref{Int64}(-1)
            vector_entry(name, n, b) = ccall(Libdl.dlsym(handle, name), Cint,
                (Int64, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Int64}), n, b, length(b), out, 64, len)
            for n in (0, 1, 4, 9), b in ([1.0, 2.0], [-0.5, 3.0])
                for (name, k) in ((:tr_product, tr_product), (:tr_bound, tr_bound))
                    expected = prepare(k; have = (:n, :b), want = (:f,))(n, b)
                    @test vector_entry(name, n, b) == 0
                    @test out[1:len[]] == expected
                end
            end
            # A product whose operands do not conform keeps its own status.
            @test vector_entry(:tr_product, 3, [1.0, 2.0, 3.0]) != 0
            for n in (0, 1, 4, 9)
                for (name, k) in ((:tr_passed, tr_passed), (:tr_field, tr_field))
                    status = ccall(Libdl.dlsym(handle, name), Cint,
                                   (Int64, Ptr{Float64}, Int64, Ref{Int64}), n, out, 64, len)
                    @test status == 0
                    @test out[1:len[]] == prepare(k; have = (:n,), want = (:f,))(n)
                end
                s = Ref(NaN)
                @test ccall(Libdl.dlsym(handle, :tr_slice), Cint, (Int64, Ref{Float64}), n, s) == 0
                @test s[] == prepare(tr_slice; have = (:n,), want = (:s,))(n)
                for m in (0, 1, 5)
                    @test ccall(Libdl.dlsym(handle, :tr_loop), Cint, (Int64, Int64, Ref{Float64}), n, m, s) == 0
                    @test s[] == prepare(tr_loop; have = (:n, :m), want = (:s,))(n, m)
                end
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "cpp_source: static Enzyme reverse through a returned record's fields" begin
    source = cpp_source(tr_active; want = :lp, name = :tr_active, runtime = :portable, gradient = :q)
    @test fields_of_locals(source)
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        return
    end
    mktempdir() do dir
        file, ll, ell, bc = (joinpath(dir, "tr_active" * ext) for ext in (".cpp", ".ll", ".e.ll", ".bc"))
        write(file, source)
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -isystem $EIGEN_INCLUDE -S -emit-llvm $file -o $ll`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
        run(`$opt -passes=default\<O2\> $ell -o $bc`)
        library = joinpath(dir, "tr_active." * Libdl.dlext)
        run(`$clang -shared -fPIC $bc -o $library`)
        handle = Libdl.dlopen(library)
        try
            fg = Libdl.dlsym(handle, :tr_active_gradient)
            lp = prepare(tr_active; want = :lp)
            for q in (Float64[], [0.7], [0.7, -1.3, 2.5])
                value, dq = Ref(NaN), fill(NaN, length(q))
                @test ccall(fg, Cint, (Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                            q, length(q), value, dq) == 0
                @test value[] ≈ lp(q)
                # The closed form, an independent reference: d/dq (q² + 2q).
                @test dq ≈ 2 .* q .+ 2.0 atol = 1e-12
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
