using ReactiveKernels, ReactiveKernelsPPL, Test, Libdl
using ReactiveKernels: cpp_source, cpp_header

# A cut of a built program (snag `cut-without-unco-546cd716`, co-report
# `b4dff988`, decision `0x3xoxd`): `have` names values of the program that a
# query or an entry takes as given instead of computing them. The data stay
# the binding's, and an entry takes them by the model's own names, never by a
# binding-internal port such as `_rkppl_value_s0`, which a cut of `built.spec`
# takes.

@rkppl cut_noise(s0) = begin
    tau ~ LogNormal(0, 1)
    scale = s0 * tau
    scale
end

const CUT_TOY = @rkppl begin
    sigma ~ cut_noise(s0)
    rho ~ Uniform(lo, hi)
    k ~ LogNormal(0, 1)
    b[1:K] .~ Normal.(0, 1)
    lnrm = log(sum(cases) / length(cases))
    eta = lnrm .+ rho .* x .+ k .* sum(b)
    traj = exp.(eta) .* sigma
    ehead = view(eta, 1:2)
    lead = sum(ehead) * k
    y .~ Normal.(eta, sigma)
end

cut_toy(; n = 5, K = 3) = CUT_TOY(; x = collect(range(0.1, 2.0; length = n)),
    cases = collect(range(3.0, 6.0; length = K)), lo = 0.1, hi = 2.0, s0 = 0.7, K) |
    (; y = collect(range(1.2, 4.4; length = n)))

# The trajectory from its parts, as the program computes it.
cut_traj(c, rho, k, b, sigma) =
    exp.(log(sum(c[:cases]) / length(c[:cases])) .+ rho .* c[:x] .+ k .* sum(b)) .* sigma

const CUT_TAU = Symbol("sigma.tau")

@testset "prepare_query with given values: a cut of the program" begin
    bound = cut_toy()
    built = build_kernel(bound)
    c = bound.columns
    u = collect(range(-0.3, 0.4; length = 6))
    full = prepare_query(built, bound, (:traj,))
    parts = prepare_query(built, bound, (:rho, :k, :b, :sigma, CUT_TAU))
    rho, k, b, sigma, tau = parts(u)
    @test sigma ≈ 0.7 * tau rtol = 1e-14
    @test full(u) ≈ cut_traj(c, rho, k, b, sigma) rtol = 1e-13

    # A given parameter: the query computes the rest from `u` and the data.
    at_k = prepare_query(built, bound, (:traj,); have = (:k,))
    @test at_k(u, k) ≈ full(u) rtol = 1e-13
    @test at_k(u, 2.5) ≈ cut_traj(c, rho, 2.5, b, sigma) rtol = 1e-13
    # A submodel's local, by its path.
    at_tau = prepare_query(built, bound, (:traj,); have = (CUT_TAU,))
    @test at_tau(u, 1.3) ≈ cut_traj(c, rho, k, b, 0.7 * 1.3) rtol = 1e-13
    # A preset reads the given values too: the log density at a given `k`.
    @test prepare_query(built, bound, :prior; have = (:k,))(u, k) ≈
          prepare_query(built, bound, :prior)(u) rtol = 1e-13
    # A cut that reads no coordinate leaves `u` unread, at any length.
    at_eta = prepare_query(built, bound, (:traj,); have = (:eta, :sigma))
    eta = collect(range(0.2, 0.9; length = 5))
    @test at_eta(Float64[], eta, 1.5) ≈ exp.(eta) .* 1.5 rtol = 1e-14
    # Given values come after `u`, before runtime inputs.
    at_k_x = prepare_query(built, bound, (:traj,); have = (:k,), inputs = (:x,))
    x2 = collect(range(0.3, 1.1; length = 5))
    @test at_k_x(u, 2.5, x2) ≈ cut_traj((; cases = c[:cases], x = x2), rho, 2.5, b, sigma) rtol = 1e-13
    @test_throws r"the given value \(`k`\) and 1 runtime input" at_k_x(u, x2)

    # refused (decision `0x3xoxd`): what the data already give, `u` itself, a
    # name the program does not define, and one name twice.
    for (name, why) in ((:x, "comes from the data"), (:s0, "comes from the data"),
                        (:y, "comes from the data"), (:lnrm, "comes from the data"),
                        (:unconstrained, "already takes first"),
                        (:nope, "not a value of the program"))
        @test_throws Regex("`have` names `$name`, .*$why") prepare_query(built, bound,
            (:traj,); have = (name,))
    end
    @test_throws r"`have` names `k` twice" prepare_query(built, bound, (:traj,); have = (:k, :k))
end

@testset "entry_kernel and cpp_entry with given values" begin
    bound = cut_toy()
    built = build_kernel(bound)
    data = entry_data(bound)
    u = collect(range(-0.3, 0.4; length = 6))
    at_k = prepare_query(built, bound, (:traj,); have = (:k, CUT_TAU))

    # The given values are inputs of their own after the data record.
    kernel = entry_kernel(built, bound; have = (:k, CUT_TAU), want = :traj)
    @test kernel.have_names == [:unconstrained, :data, :k, CUT_TAU]
    @test prepare(kernel)(u, data, 2.5, 1.3) ≈ at_k(u, 2.5, 1.3) rtol = 1e-13

    # The entry takes the model's data names, then the data entry's value,
    # then the given values by their own names; no binding-internal port.
    header = cpp_header(built, bound; have = (:k, CUT_TAU), want = :traj, name = :cut_traj)
    @test !occursin("_rkppl_", header)
    @test occursin(r"int cut_traj\(const double\* rk_unconstrained_data, int64_t rk_unconstrained_size, int64_t rk_K, const double\* rk_cases_data, int64_t rk_cases_size, double rk_hi, double rk_lo, double rk_s0, const double\* rk_x_data, int64_t rk_x_size, const double\* rk_y_data, int64_t rk_y_size, double rk_lnrm, double rk_k, double rk_sigma[^,]*tau, ", header)
    # A given value reached through an alias (`sigma`, the submodel's return
    # `sigma.scale`) keeps its own name, and the type of its value.
    eta = collect(range(0.2, 0.9; length = 5))
    at_eta = entry_kernel(built, bound; have = (:eta, :sigma), want = :traj)
    @test at_eta.have_names == [:unconstrained, :data, :eta, :sigma]
    @test prepare(at_eta)(Float64[], data, eta, 1.5) ≈ exp.(eta) .* 1.5 rtol = 1e-14
    header_eta = cpp_header(built, bound; have = (:eta, :sigma), want = :traj, name = :cut_eta)
    @test occursin(r"double rk_lnrm, const double\* rk_eta_data, int64_t rk_eta_size, double rk_sigma, ", header_eta)
    @test !occursin("scale", header_eta)
    # A given value the program computes as a view: the entry takes it dense.
    at_head = prepare_query(built, bound, (:lead,); have = (:ehead,))
    @test at_head(u, [0.5, 0.25]) ≈ 0.75 * prepare_query(built, bound, (:k,))(u) rtol = 1e-14
    @test prepare(entry_kernel(built, bound; have = (:ehead,), want = :lead))(u, data, [0.5, 0.25]) ≈
          at_head(u, [0.5, 0.25]) rtol = 1e-14
    @test occursin(r"double rk_lnrm, const double\* rk_ehead_data, int64_t rk_ehead_size, ",
                   cpp_header(built, bound; have = (:ehead,), want = :lead, name = :cut_head))
    # One source serves every binding of the program.
    other = cut_toy(; n = 7, K = 4)
    @test cpp_source(build_kernel(other), other; have = (:k, CUT_TAU), want = :traj,
                     name = :cut_traj) == cpp_source(built, bound; have = (:k, CUT_TAU),
                     want = :traj, name = :cut_traj)

    # refused: the data entry computes from the data alone, and what `have`
    # refuses natively.
    @test_throws r"takes no given values" cpp_entry(built, bound; have = (:k,), want = :data)
    @test_throws r"`have` names `s0`, which comes from the data" cpp_entry(built, bound;
        have = (:s0,), want = :traj)
    @test_throws r"`have` names `lnrm`, which comes from the data" entry_kernel(built, bound;
        have = (:lnrm,), want = :traj)

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entry"
    else
        source = join((cpp_source(built, bound; have = (:k, CUT_TAU), want = :traj, name = :cut_traj),
                       cpp_source(built, bound; have = (:eta, :sigma), want = :traj, name = :cut_eta),
                       cpp_source(built, bound; have = (:ehead,), want = :lead, name = :cut_head)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "cut.cpp"), joinpath(dir, "cut." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (n, K) in ((5, 3), (7, 4))
                    b = cut_toy(; n, K)
                    d = entry_data(b)
                    bb = build_kernel(b)
                    uu = collect(range(-0.3, 0.4; length = 3 + K))
                    out, count = zeros(n), Ref{Int64}(0)
                    @test ccall(Libdl.dlsym(handle, :cut_traj), Cint,
                        (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64, Cdouble, Cdouble,
                         Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble, Cdouble,
                         Cdouble, Ptr{Cdouble}, Int64, Ref{Int64}),
                        uu, length(uu), K, d.cases, K, d.hi, d.lo, d.s0, d.x, n, d.y, n,
                        d.lnrm, 2.5, 1.3, out, n, count) == 0
                    @test count[] == n
                    @test out ≈ prepare_query(bb, b, (:traj,); have = (:k, CUT_TAU))(uu, 2.5, 1.3) rtol = 1e-13
                    # A cut reading no coordinate takes an empty `unconstrained`.
                    eta_n = collect(range(0.2, 0.9; length = n))
                    @test ccall(Libdl.dlsym(handle, :cut_eta), Cint,
                        (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64, Cdouble, Cdouble,
                         Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble,
                         Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64, Ref{Int64}),
                        Float64[], 0, K, d.cases, K, d.hi, d.lo, d.s0, d.x, n, d.y, n,
                        d.lnrm, eta_n, n, 1.5, out, n, count) == 0
                    @test out ≈ exp.(eta_n) .* 1.5 rtol = 1e-14
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end
