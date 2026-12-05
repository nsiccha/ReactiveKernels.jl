using ReactiveKernels, ReactiveKernelsPPL, Test, Libdl
using ReactiveKernels: cpp_source, cpp_header

# Portable C++ of built `@rkppl` programs (snag `rkppl-portable-c-480e6ade`,
# decision `0iahc5y`): one source per program serves every data set, the
# entries take the model's own data names, and the data entry computes the
# data-only definitions in the graph.

const CPP_TOY = @rkppl begin
    sigma ~ restricted(Normal(0, 1), 0, Inf)
    rho ~ Uniform(lo, hi)
    k ~ LogNormal(0, 1)
    b[1:K] .~ Normal.(0, 1)
    lnrm = log(sum(cases) / length(cases))
    eta = lnrm .+ rho .* x .+ k .* sum(b)
    traj = exp.(eta)
    y .~ Normal.(eta, sigma)
end

const CPP_SCALAR = @rkppl begin
    sigma ~ restricted(Normal(0, 1), 0, Inf)
    mu ~ Normal(m0, 2)
    y .~ Normal.(mu, sigma)
end

cpp_toy(; n = 5, K = 3) = CPP_TOY(; x = collect(range(0.1, 2.0; length = n)),
    cases = collect(range(3.0, 6.0; length = K)), lo = 0.1, hi = 2.0, K) |
    (; y = collect(range(1.2, 4.4; length = n)))

@testset "cpp_source of a built @rkppl program: boundary and entries" begin
    bound = cpp_toy()
    built = build_kernel(bound)
    header = cpp_header(built, bound; want = :sampler, name = :toy_lp)
    # The model's own data names, sorted, after `unconstrained`; the data-only
    # definition last; no binding-internal port.
    @test occursin("int toy_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        "int64_t rk_K, const double* rk_cases_data, int64_t rk_cases_size, double rk_hi, " *
        "double rk_lo, const double* rk_x_data, int64_t rk_x_size, const double* rk_y_data, " *
        "int64_t rk_y_size, double rk_lnrm, double* rk_result_data);", header)
    @test !occursin("_rkppl_", header)
    data_header = cpp_header(built, bound; want = :data, name = :toy_data)
    @test occursin("int toy_data(int64_t rk_K, const double* rk_cases_data, int64_t rk_cases_size, " *
        "double rk_hi, double rk_lo, const double* rk_x_data, int64_t rk_x_size, " *
        "const double* rk_y_data, int64_t rk_y_size, double* rk_result_data);", data_header)
    # Several outputs are one record, its fields named by the selection.
    record = cpp_header(built, bound; want = (log_density = :sampler, traj = :traj), name = :toy_both)
    @test occursin("log_density", record) && occursin("traj", record)
    # A model that computes nothing from its data has no data entry.
    scalar = CPP_SCALAR(; m0 = 0.5) | (; y = [0.3, -0.1, 0.8])
    @test_throws ContractValidationError cpp_source(build_kernel(scalar), scalar; want = :data)
    @test occursin("double rk_m0", cpp_header(build_kernel(scalar), scalar))
    # One source serves every data set of the program.
    other = cpp_toy(; n = 7, K = 4)
    @test cpp_source(build_kernel(other), other; name = :toy_lp) ==
        cpp_source(built, bound; name = :toy_lp)
end

@testset "cpp_source of a built @rkppl program: values" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        bound = cpp_toy()
        built = build_kernel(bound)
        scalar = CPP_SCALAR(; m0 = 0.5) | (; y = [0.3, -0.1, 0.8])
        unit = join((cpp_source(built, bound; want = :sampler, name = :toy_lp),
                     cpp_source(built, bound; want = :prior, name = :toy_prior),
                     cpp_source(built, bound; want = :traj, name = :toy_traj),
                     cpp_source(built, bound; want = :data, name = :toy_data),
                     cpp_source(build_kernel(scalar), scalar; name = :scalar_lp)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "toy.cpp"), joinpath(dir, "toy." * Libdl.dlext)
            write(file, unit)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                lp, prior, traj, data =
                    (Libdl.dlsym(handle, s) for s in (:toy_lp, :toy_prior, :toy_traj, :toy_data))
                # The data entry, then the entries, for two data sets of
                # different sizes from the one library.
                for (n, K) in ((5, 3), (7, 4))
                    b = cpp_toy(; n, K)
                    c = b.columns
                    x, y, cases = Vector{Float64}(c[:x]), Vector{Float64}(c[:y]), Vector{Float64}(c[:cases])
                    lnrm = Ref(NaN)
                    @test ccall(data, Cint, (Int64, Ptr{Cdouble}, Int64, Cdouble, Cdouble,
                        Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                        K, cases, length(cases), 2.0, 0.1, x, n, y, n, lnrm) == 0
                    @test lnrm[] == log(sum(cases) / length(cases))
                    bb = build_kernel(b)
                    u = collect(range(-0.3, 0.4; length = 3 + K))
                    entry(f, out) = ccall(f, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64,
                        Cdouble, Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                        u, length(u), K, cases, length(cases), 2.0, 0.1, x, n, y, n, lnrm[], out)
                    value = Ref(NaN)
                    @test entry(lp, value) == 0
                    @test value[] ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
                    @test entry(prior, value) == 0
                    @test value[] ≈ prepare_query(bb, b, :prior)(u) rtol = 1e-13
                    trajectory, count = zeros(n), Ref{Int64}(0)
                    @test ccall(traj, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64,
                        Cdouble, Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble,
                        Ptr{Cdouble}, Int64, Ref{Int64}),
                        u, length(u), K, cases, length(cases), 2.0, 0.1, x, n, y, n, lnrm[],
                        trajectory, n, count) == 0
                    @test count[] == n
                    @test trajectory ≈ prepare_query(bb, b, (:traj,))(u) rtol = 1e-13
                    # A point of another binding's length is the length error.
                    value[] = 7.0
                    @test ccall(lp, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64,
                        Cdouble, Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble,
                        Ref{Cdouble}), u, length(u) - 1, K, cases, length(cases), 2.0, 0.1,
                        x, n, y, n, lnrm[], value) == 2
                    @test value[] == 7.0
                end
                s = build_kernel(scalar)
                value = Ref(NaN)
                @test ccall(Libdl.dlsym(handle, :scalar_lp), Cint, (Ptr{Cdouble}, Int64, Cdouble,
                    Ptr{Cdouble}, Int64, Ref{Cdouble}), [-0.3, 0.4], 2, 0.5, [0.3, -0.1, 0.8], 3,
                    value) == 0
                @test value[] ≈ prepare_query(s, scalar, :sampler)([-0.3, 0.4]) rtol = 1e-13
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# Static Enzyme over the emitted entry, as `test_cpp_authored_errors_ad.jl`
# runs it in ReactiveKernels: the gradient matches the native one.
@testset "cpp_source of a built @rkppl program: static Enzyme gradient" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        bound = cpp_toy()
        built = build_kernel(bound)
        u = collect(range(-0.3, 0.4; length = 6))
        driver = """
        #include <cstdio>
        #include <cstdint>
        #include <cmath>
        extern "C" { extern int enzyme_dup; extern int enzyme_const; void __enzyme_autodiff(void*, ...); }
        static const double X[] = {$(join(bound.columns[:x], ", "))};
        static const double Y[] = {$(join(bound.columns[:y], ", "))};
        static const double C[] = {$(join(bound.columns[:cases], ", "))};
        static double f(const double* u, int64_t n, double lnrm) {
          double out = 0;
          int status = toy_lp(u, n, 3, C, 3, 2.0, 0.1, X, 5, Y, 5, lnrm, &out);
          return status ? NAN : out;
        }
        int main() {
          double u[] = {$(join(u, ", "))}, du[6] = {0};
          double lnrm = $(repr(log(sum(bound.columns[:cases]) / 3)));
          __enzyme_autodiff((void*)f, enzyme_dup, u, du, enzyme_const, (int64_t)6, enzyme_const, lnrm);
          for (double g : du) std::printf("%.17g\\n", g);
        }
        """
        mktempdir() do dir
            source = joinpath(dir, "toy.cpp")
            write(source, cpp_source(built, bound; name = :toy_lp) * driver)
            primal, differentiated, executable =
                joinpath(dir, "primal.ll"), joinpath(dir, "reverse.ll"), joinpath(dir, "toy")
            run(`$clang -std=c++17 -O2 -fno-exceptions -S -emit-llvm $source -o $primal`)
            run(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $primal -o $differentiated`;
                stderr = devnull))
            run(`$clang -O2 $differentiated -o $executable`)
            gradient = parse.(Float64, split(strip(read(`$executable`, String))))
            q = prepare_query(built, bound, :sampler)
            fd = map(eachindex(u)) do i
                h = 1e-6
                up, dn = copy(u), copy(u)
                up[i] += h
                dn[i] -= h
                (q(up) - q(dn)) / 2h
            end
            @test gradient ≈ fd rtol = 1e-6
        end
    end
end
