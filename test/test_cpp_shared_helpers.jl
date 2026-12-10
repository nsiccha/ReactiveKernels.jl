module CppSharedHelpersTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test, Libdl
include("cpp_test_helpers.jl")

# Runtime ragged ranges, including empty groups. The same callable occurs
# under different callers and after other calls that mint local names.
@traceable function ragged_squares(q, offsets, scale)
    total = 0.0
    for g in 1:(length(offsets) - 1)
        for i in offsets[g]:(offsets[g + 1] - 1)
            total += scale * q[i] * q[i]
        end
    end
    total
end
@kernel model(q::Vector{Float64}, offsets::Vector{Int64}, scale::Float64) = begin
    lp = ragged_squares(q, offsets, scale)
end
const VG = ad_value_and_gradient_kernel(model, AutoEnzyme(); active = :q, want = :lp)
const VG_COPY = ad_value_and_gradient_kernel(deepcopy(model), AutoEnzyme(); active = :q, want = :lp)
@kernel caller(q::Vector{Float64}, offsets::Vector{Int64}, scale::Float64) = begin
    vg = VG(q, offsets, scale)
    result = vg[1] + sum(vg[2])
end
@kernel later_caller(q::Vector{Float64}, offsets::Vector{Int64}, scale::Float64, run::Bool) = begin
    head = sum(q)
    result = run ? head + VG_COPY(q, offsets, scale)[1] + sum(VG(q, offsets, scale)[2]) : head
end

# Identical scalar argument types, but a different active port or primal.
@kernel scalar(x::Float64, y::Float64) = begin
    f = x * x * y
end
@kernel different(x::Float64, y::Float64) = begin
    f = x * y * y
end
const GX = ad_value_and_gradient_kernel(scalar, AutoEnzyme(); active=:x, want=:f)
const GY = ad_value_and_gradient_kernel(scalar, AutoEnzyme(); active=:y, want=:f)
const GDIFF = ad_value_and_gradient_kernel(different, AutoEnzyme(); active=:x, want=:f)
@kernel scalar_call(x::Float64, y::Float64) = begin
    dx = GX(x, y)[2]
    dy = GY(x, y)[2]
    other = GDIFF(x, y)[2]
    result = dx + dy + other
end

# A rule's struct tape and registration are part of the shared unit. Keep its
# registration private so independently compiled entries also link together.
@kernel rule_graph(x::Real, s::Real) = begin
    y::Real = s * x * x
    dx::Real = 2 * s * x
    ds::Real = x * x
end
const square_rule = scalar_derivative_rule(rule_graph; primal=:y, partials=(x=:dx, s=:ds))
@kernel rule_model(x::Float64, s::Float64) = begin
    result = square_rule(x, s)
end
@kernel rule_model32(x::Float32, s::Float32) = begin
    result = square_rule(x, s)
end

gradient_helpers(source) = unique([m.captures[1] for m in
    eachmatch(r"static int (rk_shared_[a-f0-9]+)_gradient\(", source)])

@testset "independent portable entries share private definitions" begin
    a = cpp_entry(caller; want=:result, name=:shared_a)
    b = cpp_entry(later_caller; want=:result, name=:shared_b)
    scalar_source = cpp_source(scalar_call; want=:result, name=:shared_scalar, runtime=:portable)
    @test only(gradient_helpers(a.source)) == only(gradient_helpers(b.source))
    @test length(gradient_helpers(scalar_source)) == 3
    @test a.source == cpp_source(caller; want=:result, name=:shared_a, runtime=:portable)
    @test b.source == cpp_entry(later_caller; want=:result, name=:shared_b).source
    @test occursin("for (int64_t", a.source)
    @test !occursin("rk_shared_", cpp_header(a))

    r1 = cpp_entry(rule_model; want=:result, name=:rule_a)
    r2 = cpp_entry(rule_model; want=:result, name=:rule_b)
    r32 = cpp_entry(rule_model32; want=:result, name=:rule_float)
    @test only(cpp_registered_rules(r1.source)) == only(cpp_registered_rules(r2.source))
    @test only(cpp_registered_rules(r1.source)) != only(cpp_registered_rules(r32.source))

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is required"
    else
        mktempdir() do dir
            files = [joinpath(dir, "rule$i.cpp") for i in 1:3]
            for (file, entry) in zip(files, (r1, r2, r32))
                write(file, entry.source)
            end
            # Separate translation units, and the same entries concatenated.
            for (i, paths) in enumerate((files, [joinpath(dir, "joined.cpp")]))
                i == 2 && write(only(paths), join((r1.source, r2.source, r32.source), "\n"))
                library = joinpath(dir, "rules$i." * Libdl.dlext)
                run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $paths -o $library`)
                handle = Libdl.dlopen(library)
                try
                    for entry in (:rule_a, :rule_b)
                        out = Ref(0.0)
                        @test ccall(Libdl.dlsym(handle, entry), Cint, (Float64, Float64, Ref{Float64}), 2.0, 3.0, out) == 0
                        @test out[] == 12.0
                    end
                    out = Ref(0.0f0)
                    @test ccall(Libdl.dlsym(handle, :rule_float), Cint, (Float32, Float32, Ref{Float32}), 2.0f0, 3.0f0, out) == 0
                    @test out[] == 12.0f0
                finally
                    Libdl.dlclose(handle)
                end
            end
            file = joinpath(dir, "gradients.cpp")
            write(file, a.source * "\n" * b.source)
            preprocessed = read(`$compiler -std=c++17 -E -P $file`, String)
            @test count(r"\b__enzyme_autodiff_rk_gradient\(\(void\*\)", preprocessed) == 1
            @test count("static int " * only(gradient_helpers(a.source)) * "_gradient(", preprocessed) == 1
            # Reversing the entries keeps their shared definitions valid too.
            write(file, b.source * "\n" * a.source)
            run(`$compiler -std=c++17 -fno-exceptions -fsyntax-only $file`)
        end
    end

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM tools"
    else
        mktempdir() do dir
            file, ll, ell, library = [joinpath(dir, name) for name in ("all.cpp", "p.ll", "e.ll", "all." * Libdl.dlext)]
            write(file, join((a.source, b.source, scalar_source), "\n"))
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
            run(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $ll -o $ell`; stderr=joinpath(dir, "enzyme.log")))
            @test !occursin(r"call [^\n]*@__enzyme_autodiff", read(ell, String))
            run(`$clang -O2 -shared -fPIC $ell -o $library`)
            handle = Libdl.dlopen(library)
            try
                fa, fb = Libdl.dlsym(handle, :shared_a), Libdl.dlsym(handle, :shared_b)
                native_a, native_b = prepare(caller; want=:result), prepare(later_caller; want=:result)
                for n in (0, 1, 7, 23), scale in (0.25, 2.0)
                    q = collect(range(-0.4, 0.8; length=max(n, 2)))[1:n]
                    offsets = Int64[1, 1, 1 + n ÷ 2, n + 1]
                    before, out = copy(q), Ref(0.0)
                    @test ccall(fa, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Float64, Ref{Float64}), q, n, offsets, length(offsets), scale, out) == 0
                    @test out[] ≈ native_a(q, offsets, scale) atol=1e-12
                    for flag in (false, true)
                        @test ccall(fb, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Float64, Bool, Ref{Float64}), q, n, offsets, length(offsets), scale, flag, out) == 0
                        @test out[] ≈ native_b(q, offsets, scale, flag) atol=1e-12
                    end
                    @test q == before
                end
                q, bad_offsets, out = [0.2, 0.4], Int64[1, 100], Ref(0.0)
                @test ccall(fb, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Float64, Bool, Ref{Float64}), q, 2, bad_offsets, 2, 1.0, false, out) == 0
                @test out[] == sum(q) # The inactive arm must not read its invalid range.
                out = Ref(0.0)
                @test ccall(Libdl.dlsym(handle, :shared_scalar), Cint, (Float64, Float64, Ref{Float64}), 2.0, 3.0, out) == 0
                @test out[] == 25.0 # 2xy + x² + y²: activity and body stay distinct.
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end
end
