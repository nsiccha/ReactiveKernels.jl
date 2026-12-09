using ReactiveKernels, ReactiveKernelsPPL, Test, Libdl
using DifferentiationInterface, Enzyme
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

# Per-element array bounds, entries picked by data positions, a data entry
# returning positions, and the binding as `plan` (snag
# `rkppl-cpp-source-b9316b01`, from EpiNow2's model).
const CPP_BOUNDS = @rkppl begin
    p[1:length(lo)] .~ restricted.(Flat.(), lo, hi)
    y .~ Normal.(sum(p), 1.0)
end

const CPP_GATHERS = @rkppl begin
    b[1:K] .~ Normal.(0, 1)
    picked = b[rows]
    picked .~ Normal.(0.5, 2.0)
    scored = b[1:(on != 0 ? K : 0)]
    scored .~ Normal.(0, 2.0)
    z = exp.(b)
    used = z[1:n]
    used .~ LogNormal.(0, 1)
    y .~ Normal.(sum(b), 1.0)
end

# A simplex: the Dirichlet prior checks its concentration's length and values,
# and the transform maps `length(alpha) - 1` coordinates onto the simplex.
const CPP_SIMPLEX = @rkppl begin
    w ~ Dirichlet(alpha)
    y .~ Normal.(sum(w .* x), 1.0)
end

struct CppGatherInputs
    K::Int64
    n::Int64
    on::Int64
    rows::Ptr{Int64}
    rows_length::Int64
    y::Ptr{Cdouble}
    y_length::Int64
end
struct CppGatherOutputs
    scored::Ptr{Int64}
    scored_capacity::Int64
    scored_length::Int64
    used::Ptr{Int64}
    used_capacity::Int64
    used_length::Int64
end

@testset "cpp_source of a built @rkppl program: array bounds, data positions, bindings" begin
    lo, hi, y = [0.0, 0.1], [Inf, 2.0], [0.3, 0.5]
    binding = CPP_BOUNDS(; lo, hi, y)
    plan = bind_data(binding)
    built = build_kernel(plan)
    # A binding is the plan `bind_data` lowers it to.
    @test cpp_source(build_kernel(binding), binding; name = :bounds_lp) ==
        cpp_source(built, plan; name = :bounds_lp)
    @test cpp_header(build_kernel(binding), binding; name = :bounds_lp) ==
        cpp_header(built, plan; name = :bounds_lp)
    gathers = CPP_GATHERS(; K = 4, rows = [3, 1, 3], on = 1, n = 2) | (; y)
    gbuilt = build_kernel(gathers)
    alpha, sx = [1.0, 2.0, 3.0, 0.5], [0.5, 1.0, 2.0, -1.0]
    simplex = CPP_SIMPLEX(; alpha, x = sx) | (; y)
    # A simplex of data length 1 is the same program: its transform reads
    # `length(alpha) - 1` coordinates, here none, and gives `[1.0]` (snag
    # `rkppl-cpp-simple-93bbe419`; it was the constant `[1.0]` before).
    single = CPP_SIMPLEX(; alpha = [2.0], x = [0.7]) | (; y)
    @test cpp_source(build_kernel(single), single; name = :simplex_lp) ==
        cpp_source(build_kernel(simplex), simplex; name = :simplex_lp)
    @test prepare_query(build_kernel(single), single, :sampler)(Float64[]) ≈
        sum(@. -(y - 0.7)^2 / 2 - log(2π) / 2) rtol = 1e-13
    # Two positions the binding computes, `1:(on != 0 ? K : 0)` and `1:n`: the
    # data entry returns them as integer vectors in a record, and the other
    # entries take them as integer vectors.
    data_header = cpp_header(gbuilt, gathers; want = :data, name = :gathers_data)
    @test occursin("int gathers_data(const gathers_data_inputs* rk_inputs, " *
        "gathers_data_outputs* rk_outputs);", data_header)
    @test count("  int64_t* data;", data_header) == 2
    @test occursin("const int64_t* rk__rkppl_index_1_data, int64_t rk__rkppl_index_1_size, " *
        "const int64_t* rk__rkppl_index_2_data, int64_t rk__rkppl_index_2_size, double* rk_result_data);",
        cpp_header(gbuilt, gathers; name = :gathers_lp))
    bound = ReactiveKernelsPPL._query_bound(gathers)
    @test bound[:_rkppl_index_1] == 1:4 && bound[:_rkppl_index_2] == 1:2
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        unit = join((cpp_source(built, plan; name = :bounds_lp),
                     cpp_source(gbuilt, gathers; name = :gathers_lp),
                     cpp_source(gbuilt, gathers; want = :data, name = :gathers_data)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "picked.cpp"), joinpath(dir, "picked." * Libdl.dlext)
            write(file, unit)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                bounds_lp, gathers_lp, gathers_data =
                    (Libdl.dlsym(handle, s) for s in (:bounds_lp, :gathers_lp, :gathers_data))
                value = Ref(NaN)
                bounds(u, hi) = ccall(bounds_lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                    Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                    u, length(u), hi, length(hi), lo, length(lo), y, length(y), value)
                u = [-0.3, 0.4]
                @test bounds(u, hi) == 0
                @test value[] ≈ prepare_query(built, plan, :sampler)(u) rtol = 1e-13
                # A bound of another size than the array: the dimension error.
                @test_throws DimensionMismatch ReactiveKernelsPPL._array_prior_cells([2.0], (2,))
                value[] = 7.0
                @test bounds(u, [2.0]) == 1
                @test value[] == 7.0
                # The data entry, then the density, for two data sets.
                for (K, rows, on, n) in ((4, [3, 1, 3], 1, 2), (3, [2], 0, 3))
                    b = CPP_GATHERS(; K, rows, on, n) | (; y)
                    scored, used = fill(Int64(-1), 4), fill(Int64(-1), 4)
                    inputs = Ref(CppGatherInputs(K, n, on, pointer(rows), length(rows), pointer(y), length(y)))
                    outputs = Ref(CppGatherOutputs(pointer(scored), 4, -1, pointer(used), 4, -1))
                    @test GC.@preserve rows y scored used ccall(gathers_data, Cint,
                        (Ref{CppGatherInputs}, Ref{CppGatherOutputs}), inputs, outputs) == 0
                    scored = scored[1:outputs[].scored_length]
                    used = used[1:outputs[].used_length]
                    held = ReactiveKernelsPPL._query_bound(b)
                    @test scored == held[:_rkppl_index_1] == collect(1:(on != 0 ? K : 0))
                    @test used == held[:_rkppl_index_2] == collect(1:n)
                    gather(u, rows) = ccall(gathers_lp, Cint, (Ptr{Cdouble}, Int64, Int64, Int64, Int64,
                        Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Ptr{Int64}, Int64, Ptr{Int64}, Int64,
                        Ref{Cdouble}), u, length(u), K, n, on, rows, length(rows), y, length(y),
                        scored, length(scored), used, length(used), value)
                    u = collect(range(-0.4, 0.5; length = K))
                    @test gather(u, rows) == 0
                    @test value[] ≈ prepare_query(build_kernel(b), b, :sampler)(u) rtol = 1e-13
                    # A position outside `b`: the bounds error.
                    value[] = 7.0
                    @test gather(u, [K + 1]) == 3
                    @test value[] == 7.0
                end
            finally
                Libdl.dlclose(handle)
            end
        end
        # A Dirichlet prior's `loggamma` brings Boost.Math's digamma, whose
        # headers `RK_CPP_BOOST_INCLUDE` names when the compiler lacks them.
        boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
        flags = isempty(boost) ? String[] : ["-isystem", boost]
        source = cpp_source(build_kernel(simplex), simplex; name = :simplex_lp)
        mktempdir() do dir
            probe = joinpath(dir, "boost.cpp")
            write(probe, "#include <boost/math/special_functions/digamma.hpp>\n")
            if !success(pipeline(`$compiler -std=c++17 -fsyntax-only $flags $probe`; stderr = devnull))
                @test_skip "Boost.Math headers are needed to compile a Dirichlet entry"
                return
            end
            file, library = joinpath(dir, "simplex.cpp"), joinpath(dir, "simplex." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $flags $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                simplex_lp, value = Libdl.dlsym(handle, :simplex_lp), Ref(NaN)
                call(u, alpha) = ccall(simplex_lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble},
                    Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                    u, length(u), alpha, length(alpha), sx, length(sx), y, length(y), value)
                native = prepare_query(build_kernel(simplex), simplex, :sampler)
                # The origin, inside, and far out of the transform.
                for u in ([0.0, 0.0, 0.0], [-0.3, 0.4, 1.2], [30.0, -40.0, 5.0])
                    @test call(u, alpha) == 0
                    @test value[] ≈ native(u) rtol = 1e-13
                end
                # The same entry for a simplex of length 1: no coordinates.
                @test ccall(simplex_lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                    Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                    Float64[], 0, [2.0], 1, [0.7], 1, y, length(y), value) == 0
                @test value[] ≈ prepare_query(build_kernel(single), single, :sampler)(Float64[]) rtol = 1e-13
                # An entry that underflows to 0 gives `0 * log(0)`, NaN, as natively.
                @test call([-800.0, 2.0, 0.1], alpha) == 0
                @test isnan(value[]) && isnan(native([-800.0, 2.0, 0.1]))
                # A concentration that is not positive: binding refuses it, and
                # the entry, which takes it as data, gives the graph's -Inf.
                negative = [1.0, -2.0, 3.0, 0.5]
                @test_throws ContractValidationError CPP_SIMPLEX(; alpha = negative, x = sx) | (; y)
                @test call([0.1, 0.2, 0.3], negative) == 0
                @test value[] == -Inf
            finally
                Libdl.dlclose(handle)
            end
        end
    end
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

# The reference: native evaluation's ordinary Enzyme reverse gradient.
function cpp_native_gradient(built, bound, u)
    sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
    g = similar(u)
    value, _ = sampler_value_and_gradient!(sampler, g, u)
    value, g
end

# The entries' boundary for a Julia caller (snag `rkppl-public-cpp-a03c1520`,
# user pick on decision `1yzknqt`): `entry_data` is a binding's data as one
# record under the names `cpp_header` declares, and `entry_kernel` the cut
# `cpp_entry` translates, as a kernel of `(unconstrained, data)`.
const ENTRY_TOY = cpp_toy()
const ENTRY_BUILT = build_kernel(ENTRY_TOY)
const ENTRY_K = entry_kernel(ENTRY_BUILT, ENTRY_TOY)
const ENTRY_VG = ReactiveKernels.ad_value_and_gradient_kernel(
    ENTRY_K, AutoEnzyme(); active = :unconstrained, want = workflow_wants(:sampler))

# A kernel calling the model's entry, whose C++ translates the call.
@kernel entry_caller(u::Vector{Float64}, data) = begin
    twice = 2.0 * ENTRY_K(u, data)
end

# A kernel calling the model's value and gradient, as an online entry does.
@kernel entry_outer(u::Vector{Float64}, data) = begin
    vg = ENTRY_VG(u, data)
    value = vg[1]
    gradient = vg[2]
end

# A program with a value named like the record's default input.
const ENTRY_NAMED_DATA = @rkppl begin
    mu ~ Normal(0, 1)
    data .~ Normal.(mu, 1.0)
end

# The input record `cpp_header` declares for the toy's record entry.
struct EntryVector
    data::Ptr{Cdouble}
    length::Int64
end
struct EntryToyData
    K::Int64
    cases::EntryVector
    hi::Cdouble
    lo::Cdouble
    x::EntryVector
    y::EntryVector
    lnrm::Cdouble
end
struct EntryToyInputs
    unconstrained::EntryVector
    data::EntryToyData
end

@testset "entry_data and entry_kernel: the entries' boundary for Julia" begin
    data = entry_data(ENTRY_TOY)
    # The record's fields are the entries' inputs after `unconstrained`, in the
    # order `cpp_header` declares them (the first testset above).
    @test keys(data) == (:K, :cases, :hi, :lo, :x, :y, :lnrm)
    @test keys(entry_data(ENTRY_TOY; derived = false)) == (:K, :cases, :hi, :lo, :x, :y)
    c = ENTRY_TOY.columns
    @test data.K == 3 && data.lo == 0.1 && data.hi == 2.0
    @test data.cases == c[:cases] && data.x == c[:x] && data.y == c[:y]
    # What binding computed from the data.
    @test data.lnrm == log(sum(c[:cases]) / length(c[:cases]))
    # A binding and the plan `bind_data` lowers it to give one record.
    binding = CPP_BOUNDS(; lo = [0.0, 0.1], hi = [Inf, 2.0], y = [0.3, 0.5])
    @test entry_data(binding) == entry_data(bind_data(binding)) ==
          (; hi = [Inf, 2.0], lo = [0.0, 0.1], y = [0.3, 0.5])

    k = ENTRY_K
    @test k.have_names == [:unconstrained, :data]
    @test k.want_names == [workflow_wants(:sampler)]
    entry = prepare(k)
    data_entry = prepare(entry_kernel(ENTRY_BUILT, ENTRY_TOY; want = :data))
    traj = prepare(entry_kernel(ENTRY_BUILT, ENTRY_TOY; want = :traj))
    outer = prepare(entry_outer; have = (:u, :data), want = (:value, :gradient))
    # One kernel serves every data set of the program, as one C++ source does.
    for (n, K) in ((5, 3), (7, 4))
        b = cpp_toy(; n, K)
        bb = build_kernel(b)
        d = entry_data(b)
        u = collect(range(-0.3, 0.4; length = 3 + K))
        @test entry(u, d) ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
        @test traj(u, d) ≈ prepare_query(bb, b, (:traj,))(u) rtol = 1e-13
        # The data entry computes what binding computed.
        @test data_entry(entry_data(b; derived = false)) == d.lnrm
        value, gradient = outer(u, d)
        reference, g = cpp_native_gradient(bb, b, u)
        @test value ≈ reference rtol = 1e-13
        @test gradient ≈ g rtol = 1e-12
    end

    # The record entry's C++ value is `cpp_entry`'s.
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entry"
    else
        types = (; unconstrained = Vector{Float64}, data = typeof(data))
        source = cpp_source(k; types, name = :toy_record, runtime = :portable)
        @test occursin("toy_record_inputs", cpp_header(source))
        # One source serves every data set of the program.
        other = cpp_toy(; n = 7, K = 4)
        @test cpp_source(entry_kernel(build_kernel(other), other); types, name = :toy_record,
                         runtime = :portable) == source
        caller = cpp_source(entry_caller; have = (:u, :data), want = :twice,
                            types = (; u = Vector{Float64}, data = typeof(data)),
                            name = :toy_caller, runtime = :portable)
        mktempdir() do dir
            file, library = joinpath(dir, "record.cpp"), joinpath(dir, "record." * Libdl.dlext)
            write(file, join((source, caller), "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                u = collect(range(-0.3, 0.4; length = 6))
                vec(x) = EntryVector(pointer(x), length(x))
                call(f) = begin
                    value = Ref(NaN)
                    status = GC.@preserve u data ccall(Libdl.dlsym(handle, f), Cint,
                        (Ref{EntryToyInputs}, Ref{Cdouble}),
                        EntryToyInputs(vec(u), EntryToyData(data.K, vec(data.cases), data.hi,
                            data.lo, vec(data.x), vec(data.y), data.lnrm)), value)
                    status, value[]
                end
                status, value = call(:toy_record)
                @test status == 0
                @test value ≈ entry(u, data) rtol = 1e-13
                status, value = call(:toy_caller)
                @test status == 0
                @test value ≈ 2 * entry(u, data) rtol = 1e-13
            finally
                Libdl.dlclose(handle)
            end
        end
    end

    # refused: a value named like the record's input would be two ports of one
    # name (decision `1yzknqt`); `record` names the record another way.
    named = ENTRY_NAMED_DATA() | (; data = [0.2, -0.1])
    built = build_kernel(named)
    @test_throws ContractValidationError entry_kernel(built, named)
    renamed = entry_kernel(built, named; record = :inputs)
    @test renamed.have_names == [:unconstrained, :inputs]
    @test prepare(renamed)([0.3], entry_data(named)) ≈
          prepare_query(built, named, :sampler)([0.3]) rtol = 1e-13
    # refused: the entries' data are those of a binding, as for `cpp_source`.
    @test_throws ContractValidationError entry_data(CPP_TOY())
end

# Count likelihoods (todo `1v26o95`, decision `1s9rmz1`): native preparation
# folds each one's data-only normalizer sum, such as the sum of
# `-loggamma(y + 1)`, to one constant, so the entries take the sum as an input
# after what binding computes, and the data entry computes it once per data
# set. A Poisson, a weighted negative binomial, a Binomial plate over a sampled
# probability, and the fused Binomial-logit form (`_ppl_lchoose_`).
const CPP_COUNTS = @rkppl begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    phi ~ LogNormal(0, 1)
    p ~ Uniform(0, 1)
    eta = a .+ b .* x
    y .~ Poisson.(exp.(eta))
    z .~ weighted.(NegativeBinomial2.(exp.(eta), phi), w)
    m .~ Binomial.(n, p)
    k .~ Binomial.(n, logistic.(eta))
end

cpp_counts(; N = 5) = CPP_COUNTS(; x = collect(range(-1.0, 1.0; length = N)),
    w = collect(range(0.5, 1.5; length = N)), n = fill(6, N)) |
    (; y = [mod(3i, 7) for i in 1:N], z = [mod(5i, 9) for i in 1:N],
       m = [mod(i, 7) for i in 1:N], k = [mod(2i, 7) for i in 1:N])

const CPP_COUNT_SUMS = (:_ppl_lchoose_k_resp, :_ppl_lnorm_m_resp, :_ppl_lnorm_y_resp,
                        :_ppl_lnorm_z_resp)

const CPP_POISSON = @rkppl begin
    a ~ Normal(0, 1)
    y .~ Poisson.(exp.(a .+ x))
end

const COUNTS_K = entry_kernel(build_kernel(cpp_counts()), cpp_counts())
const COUNTS_VG = ReactiveKernels.ad_value_and_gradient_kernel(
    COUNTS_K, AutoEnzyme(); active = :unconstrained, want = workflow_wants(:sampler))

@kernel counts_outer(u::Vector{Float64}, data) = begin
    vg = COUNTS_VG(u, data)
    value = vg[1]
    gradient = vg[2]
end

# The data entry's records, as `cpp_header(...; want = :data)` declares them.
struct CountsArray{T}
    data::Ptr{T}
    length::Int64
end
struct CountsDataInputs
    k::CountsArray{Int64}
    m::CountsArray{Int64}
    n::CountsArray{Int64}
    w::CountsArray{Cdouble}
    x::CountsArray{Cdouble}
    y::CountsArray{Int64}
    z::CountsArray{Int64}
end
struct CountsDataOutputs
    lchoose_k::Cdouble
    lnorm_m::Cdouble
    lnorm_y::Cdouble
    lnorm_z::Cdouble
end

cpp_logfactorial(k) = sum(log, 1:k; init = 0.0)
cpp_logchoose(n, k) = cpp_logfactorial(n) - cpp_logfactorial(k) - cpp_logfactorial(n - k)

@testset "count likelihoods: the data entry computes the normalizer sums" begin
    bound = cpp_counts()
    built = build_kernel(bound)
    # Every entry takes the sums after the data, in sorted order, and the
    # data entry returns them.
    header = cpp_header(built, bound; name = :counts_lp)
    @test occursin("const int64_t* rk_z_data, int64_t rk_z_size, double rk__ppl_lchoose_k_resp, " *
        "double rk__ppl_lnorm_m_resp, double rk__ppl_lnorm_y_resp, double rk__ppl_lnorm_z_resp, " *
        "double* rk_result_data);", header)
    @test occursin("typedef struct counts_data_outputs {\n  double rk__ppl_lchoose_k_resp;\n" *
        "  double rk__ppl_lnorm_m_resp;\n  double rk__ppl_lnorm_y_resp;\n" *
        "  double rk__ppl_lnorm_z_resp;\n} counts_data_outputs;",
        cpp_header(built, bound; want = :data, name = :counts_data))
    source = cpp_source(built, bound; name = :counts_lp)
    @test !occursin("_ppl_pwn_", source)
    # No `loggamma` of the data runs per call: a Poisson entry calls none, and
    # its data entry, which computes the sum, does.
    poisson = CPP_POISSON(; x = [0.1, 0.5, -0.2]) | (; y = [1, 4, 0])
    pbuilt = build_kernel(poisson)
    loggammas(s) = count(r"loggamma\(rk_context,", s)
    @test loggammas(cpp_source(pbuilt, poisson; name = :poisson_lp)) == 0
    @test loggammas(cpp_source(pbuilt, poisson; want = :data, name = :poisson_data)) > 0
    # One source serves every data set of the program: it does not grow with
    # the data.
    other = cpp_counts(; N = 8)
    @test cpp_source(build_kernel(other), other; name = :counts_lp) == source

    # The record: the data, then the sums, at the values native preparation
    # folds them to.
    data = entry_data(bound)
    record = (:k, :m, :n, :w, :x, :y, :z, CPP_COUNT_SUMS...)
    @test keys(data) == record
    @test keys(entry_data(bound; derived = false)) == (:k, :m, :n, :w, :x, :y, :z)
    @test entry_data(built, bound) == data
    @test Tuple(data[s] for s in CPP_COUNT_SUMS) ==
        prepare_query(built, bound, CPP_COUNT_SUMS)(zeros(4))
    c = bound.columns
    @test data._ppl_lnorm_y_resp ≈ -sum(cpp_logfactorial, c[:y]) rtol = 1e-13
    @test data._ppl_lnorm_z_resp ≈ -sum(c[:w] .* cpp_logfactorial.(c[:z])) rtol = 1e-13
    @test data._ppl_lnorm_m_resp ≈ sum(cpp_logchoose.(c[:n], c[:m])) rtol = 1e-13
    @test data._ppl_lchoose_k_resp ≈ sum(cpp_logchoose.(c[:n], c[:k])) rtol = 1e-13

    # Values and gradients equal native evaluation's for several data sets,
    # one with empty responses, whose sums are zero.
    entry = prepare(COUNTS_K)
    data_entry = prepare(entry_kernel(built, bound; want = :data))
    outer = prepare(counts_outer; have = (:u, :data), want = (:value, :gradient))
    u = [0.3, -0.2, 0.4, -0.1]
    for N in (5, 8, 0)
        b = cpp_counts(; N)
        bb = build_kernel(b)
        d = entry_data(bb, b)
        # The data entry's sums are preparation's folded ones, to rounding.
        @test collect(data_entry(entry_data(b; derived = false))) ≈
            [d[s] for s in CPP_COUNT_SUMS] rtol = 1e-13
        N == 0 && @test all(iszero, (d[s] for s in CPP_COUNT_SUMS))
        @test entry(u, d) ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
        value, gradient = outer(u, d)
        reference, g = cpp_native_gradient(bb, b, u)
        @test value ≈ reference rtol = 1e-13
        @test gradient ≈ g rtol = 1e-12
    end

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        # The negative binomial's `loggamma` brings Boost.Math's digamma, whose
        # headers `RK_CPP_BOOST_INCLUDE` names when the compiler lacks them.
        boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
        flags = isempty(boost) ? String[] : ["-isystem", boost]
        unit = join((source, cpp_source(built, bound; want = :data, name = :counts_data)), "\n")
        mktempdir() do dir
            probe = joinpath(dir, "boost.cpp")
            write(probe, "#include <boost/math/special_functions/digamma.hpp>\n")
            if !success(pipeline(`$compiler -std=c++17 -fsyntax-only $flags $probe`; stderr = devnull))
                @test_skip "Boost.Math headers are needed to compile a negative binomial entry"
                return
            end
            file, library = joinpath(dir, "counts.cpp"), joinpath(dir, "counts." * Libdl.dlext)
            write(file, unit)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $flags $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                lp, data_fn = Libdl.dlsym(handle, :counts_lp), Libdl.dlsym(handle, :counts_data)
                for N in (5, 8, 0)
                    b = cpp_counts(; N)
                    bb = build_kernel(b)
                    d = entry_data(bb, b)
                    arr(v) = CountsArray(pointer(v), Int64(length(v)))
                    sums = Ref(CountsDataOutputs(NaN, NaN, NaN, NaN))
                    status = GC.@preserve d ccall(data_fn, Cint,
                        (Ref{CountsDataInputs}, Ref{CountsDataOutputs}),
                        CountsDataInputs(arr(d.k), arr(d.m), arr(d.n), arr(d.w), arr(d.x),
                                         arr(d.y), arr(d.z)), sums)
                    @test status == 0
                    lchoose_k, lnorm_m, lnorm_y, lnorm_z = sums[].lchoose_k, sums[].lnorm_m,
                        sums[].lnorm_y, sums[].lnorm_z
                    @test all(isapprox.((lchoose_k, lnorm_m, lnorm_y, lnorm_z),
                        Tuple(d[s] for s in CPP_COUNT_SUMS); rtol = 1e-13, atol = 1e-12))
                    value = Ref(NaN)
                    @test ccall(lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Int64}, Int64, Ptr{Int64},
                        Int64, Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                        Ptr{Int64}, Int64, Ptr{Int64}, Int64, Cdouble, Cdouble, Cdouble, Cdouble,
                        Ref{Cdouble}), u, length(u), d.k, N, d.m, N, d.n, N, d.w, N, d.x, N,
                        d.y, N, d.z, N, lchoose_k, lnorm_m, lnorm_y, lnorm_z, value) == 0
                    @test value[] ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# A law whose `observation_logdensity_split` holds splits its observations'
# `lognormalizer` off as the count laws do (`_additive_plate_stmts!`), so the
# entries take that sum too, whatever its value: the owned LogNormal's is zero,
# its `-log(v)` staying in the kernel.
const CPP_LOGNORMAL = @rkppl begin
    a ~ Normal(0, 1)
    s ~ LogNormal(0, 1)
    v .~ LogNormal.(a .+ x, s)
end

cpp_lognormal(; N = 4) = CPP_LOGNORMAL(; x = collect(range(-1.0, 1.0; length = N))) |
    (; v = [exp(0.3i - 0.5) for i in 1:N])
cpp_lognormal_logpdf(m, s, v) = -log(v) - log(s) - log(2pi) / 2 - (log(v) - m)^2 / (2s^2)

@testset "a LogNormal likelihood: the entries take its normalizer sum" begin
    bound = cpp_lognormal()
    built = build_kernel(bound)
    @test occursin("const double* rk_x_data, int64_t rk_x_size, double rk__ppl_lnorm_v_resp, " *
        "double* rk_result_data);", cpp_header(built, bound; name = :lognormal_lp))
    source = cpp_source(built, bound; name = :lognormal_lp)
    @test !occursin("_ppl_pwn_", source)
    data = entry_data(bound)
    @test keys(data) == (:v, :x, :_ppl_lnorm_v_resp)
    @test entry_data(built, bound) == data
    @test data._ppl_lnorm_v_resp ==
        only(prepare_query(built, bound, (:_ppl_lnorm_v_resp,))(zeros(2)))

    entry = prepare(entry_kernel(built, bound))
    data_entry = prepare(entry_kernel(built, bound; want = :data))
    u = [0.2, -0.3]
    posterior(b) = let a = u[1], s = exp(u[2])
        -log(2pi) / 2 - a^2 / 2 + cpp_lognormal_logpdf(0.0, 1.0, s) + u[2] +
            sum(cpp_lognormal_logpdf.(a .+ b.columns[:x], s, b.columns[:v]); init = 0.0)
    end
    for N in (4, 7, 0)
        b = cpp_lognormal(; N)
        bb = build_kernel(b)
        d = entry_data(bb, b)
        @test only(data_entry(entry_data(b; derived = false))) ≈ d._ppl_lnorm_v_resp atol = 1e-13
        @test entry(u, d) ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
        @test entry(u, d) ≈ posterior(b) rtol = 1e-12
    end

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        unit = join((source, cpp_source(built, bound; want = :data, name = :lognormal_data)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "lognormal.cpp"), joinpath(dir, "lognormal." * Libdl.dlext)
            write(file, unit)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                lp, data_fn = Libdl.dlsym(handle, :lognormal_lp), Libdl.dlsym(handle, :lognormal_data)
                for N in (4, 7, 0)
                    b = cpp_lognormal(; N)
                    d = entry_data(build_kernel(b), b)
                    lnorm, value = Ref(NaN), Ref(NaN)
                    @test ccall(data_fn, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                        Ref{Cdouble}), d.v, N, d.x, N, lnorm) == 0
                    @test lnorm[] ≈ d._ppl_lnorm_v_resp atol = 1e-13
                    @test ccall(lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble},
                        Int64, Cdouble, Ref{Cdouble}), u, length(u), d.v, N, d.x, N, lnorm[],
                        value) == 0
                    @test value[] ≈ posterior(b) rtol = 1e-12
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# The entry of a built program as a `CppEntry`, from which ReactiveKernels
# writes the R and WebAssembly bindings (snag `rkppl-cpp-entry-0fcd19c2`): the
# cut `cpp_source` translates, translated once.
@testset "cpp_entry of a built @rkppl program: entries and bindings" begin
    bound = cpp_toy()
    built = build_kernel(bound)
    lp = cpp_entry(built, bound; name = :toy_lp, gradient = :unconstrained)
    traj = cpp_entry(built, bound; want = :traj, name = :toy_traj)
    data = cpp_entry(built, bound; want = :data, name = :toy_data)
    @test lp isa CppEntry && traj isa CppEntry && data isa CppEntry
    # Its source is `cpp_source`'s, for every kind of entry.
    @test lp.source == cpp_source(built, bound; name = :toy_lp, gradient = :unconstrained)
    @test traj.source == cpp_source(built, bound; want = :traj, name = :toy_traj)
    @test data.source == cpp_source(built, bound; want = :data, name = :toy_data)
    @test cpp_header(lp) == cpp_header(built, bound; name = :toy_lp, gradient = :unconstrained)
    # The inputs are the model's own names, as the header's, and the gradient
    # is with respect to `unconstrained`.
    @test [i.port for i in lp.inputs] == [:unconstrained, :K, :cases, :hi, :lo, :x, :y, :lnrm]
    @test first.(lp.gradient) == [:unconstrained]
    @test lp.want === :sampler && traj.want === :traj
    # A binding is the plan `bind_data` lowers it to.
    binding = CPP_BOUNDS(; lo = [0.0, 0.1], hi = [Inf, 2.0], y = [0.3, 0.5])
    @test cpp_entry(build_kernel(binding), binding; name = :bounds_lp).source ==
        cpp_entry(build_kernel(binding), bind_data(binding); name = :bounds_lp).source ==
        cpp_source(build_kernel(binding), binding; name = :bounds_lp)
    # Several outputs are a record entry, its fields named by the selection.
    both = cpp_entry(built, bound; want = (log_density = :sampler, traj = :traj), name = :toy_both)
    @test both.record.want == [:log_density, :traj]
    # `cpp_source`'s refusals.
    @test_throws r"the data entry \(`want = :data`\) .* has no gradient entry" cpp_entry(built,
        bound; want = :data, gradient = :unconstrained)
    @test_throws r"`gradient` names `x`, a data input" cpp_entry(built, bound; gradient = :x)
    scalar = CPP_SCALAR(; m0 = 0.5) | (; y = [0.3, -0.1, 0.8])
    @test_throws ContractValidationError cpp_entry(build_kernel(scalar), scalar; want = :data)

    # The bindings of one entry from `cpp_entry`'s arguments, and of several.
    @test cpp_r_bindings(built, bound; name = :toy_lp, gradient = :unconstrained) == cpp_r_bindings(lp)
    @test cpp_wasm_bindings(built, bound; want = :traj, name = :toy_traj) == cpp_wasm_bindings(traj)
    rsource = cpp_r_bindings([data, lp, traj])
    @test occursin("SEXP rk_r_toy_lp_gradient(SEXP inputs)", rsource)
    @test occursin("{\"rk_r_toy_lp_gradient\", (DL_FUNC) &rk_r_toy_lp_gradient, 1},",
        cpp_r_registration([data, lp, traj]; package = "rktoy"))
    @test occursin("[\"toy_lp\"]: { inputs: [[\"unconstrained\", \"f64\", true], [\"K\", \"i64\", false], ",
        cpp_wasm_bindings(lp).js)
    # The data entry of positions returns them in a record, whose fields are
    # the inputs of that name of the other entries.
    gathers = CPP_GATHERS(; K = 4, rows = [3, 1, 3], on = 1, n = 2) | (; y = [0.3, 0.5])
    gbuilt = build_kernel(gathers)
    gdata = cpp_entry(gbuilt, gathers; want = :data, name = :gathers_data)
    glp = cpp_entry(gbuilt, gathers; name = :gathers_lp)
    @test gdata.record.want == [:_rkppl_index_1, :_rkppl_index_2]
    @test [i.port for i in glp.inputs][end-1:end] == gdata.record.want
    @test occursin("SEXP rk_r_gathers_data(SEXP inputs)", cpp_r_bindings(gdata))

    R = Sys.which("R")
    if R === nothing
        @test_skip "R bindings need R"
    else
        # An R package of the program's value entries: the data entry, then
        # the density and the trajectory with what it returned, for two data
        # sets of different sizes; and the record of positions passed back.
        entries = [data, cpp_entry(built, bound; name = :toy_lp), traj, gdata, glp]
        rlit(v::AbstractVector) = "c(" * join(repr.(v), ", ") * ")"
        rlit(v::Integer) = string(v, "L")
        rlit(v::Real) = repr(Float64(v))
        rlist(nt) = "list(" * join(("$k = $(rlit(v))" for (k, v) in pairs(nt)), ", ") * ")"
        sets = [(; n = 5, K = 3), (; n = 7, K = 4)]
        script = IOBuffer()
        print(script, raw"""
            args <- commandArgs(trailingOnly = TRUE)
            ns <- asNamespace(args[1])
            call <- function(f, inputs) .Call(get(f, envir = ns), inputs)
            out <- function(key, x) cat(key, "|", paste(sprintf("%a", as.numeric(x)), collapse = ","), "\n", sep = "")
            fails <- function(key, expr) cat(key, "|", tryCatch({ force(expr); "NO ERROR" },
              error = function(e) conditionMessage(e)), "\n", sep = "")
            """)
        points = Dict{Int,Vector{Float64}}()
        for (i, (; n, K)) in enumerate(sets)
            c = cpp_toy(; n, K).columns
            u = points[i] = collect(range(-0.3, 0.4; length = 3 + K))
            d = (; K, cases = Vector{Float64}(c[:cases]), hi = 2.0, lo = 0.1,
                x = Vector{Float64}(c[:x]), y = Vector{Float64}(c[:y]))
            println(script, "d <- ", rlist(d))
            println(script, "lnrm <- call(\"rk_r_toy_data\", d)")
            println(script, "out(\"lnrm_$i\", lnrm)")
            println(script, "inputs <- c(list(unconstrained = $(rlit(u))), d, list(lnrm = lnrm))")
            println(script, "out(\"lp_$i\", call(\"rk_r_toy_lp\", inputs))")
            println(script, "out(\"traj_$i\", call(\"rk_r_toy_traj\", inputs))")
            println(script, "inputs\$unconstrained <- inputs\$unconstrained[-1]")
            println(script, "fails(\"lp_length_$i\", call(\"rk_r_toy_lp\", inputs))")
        end
        g = (; K = 4, n = 2, on = 1, rows = [3, 1, 3], y = [0.3, 0.5])
        ug = [-0.4, 0.1, 0.25, 0.5]
        println(script, "g <- ", rlist(g))
        println(script, "positions <- call(\"rk_r_gathers_data\", g)")
        println(script, "cat(\"positions|\", paste(names(positions), collapse = \",\"), \"\\n\", sep = \"\")")
        println(script, "out(\"index_1\", positions[[1]])")
        println(script, "out(\"index_2\", positions[[2]])")
        println(script, "out(\"gathers_lp\", call(\"rk_r_gathers_lp\", c(list(unconstrained = $(rlit(ug))), g, positions)))")
        hexes(s) = [parse(Float64, h) for h in split(s, ",")]
        mktempdir() do dir
            package, library = joinpath(dir, "rkpplbind"), joinpath(dir, "library")
            mkpath(joinpath(package, "src")); mkpath(library)
            write(joinpath(package, "DESCRIPTION"), "Package: rkpplbind\nVersion: 0.0.1\nTitle: Test\n" *
                "Description: Test.\nLicense: MIT\nAuthor: RK\nMaintainer: RK <rk@example.invalid>\n")
            write(joinpath(package, "NAMESPACE"), "useDynLib(rkpplbind, .registration = TRUE)\n")
            write(joinpath(package, "src", "Makevars"), "CXX_STD = CXX17\nPKG_CXXFLAGS = -fno-exceptions\n")
            write(joinpath(package, "src", "entries.cpp"), join(getfield.(entries, :source), "\n"))
            write(joinpath(package, "src", "bindings.c"), cpp_r_bindings(entries))
            write(joinpath(package, "src", "registration.c"), cpp_r_registration(entries; package = "rkpplbind"))
            install_log = joinpath(dir, "install.log")
            success(pipeline(Cmd(`$R CMD INSTALL --library=$library $package`; dir); stdout = install_log,
                stderr = install_log)) || error("R CMD INSTALL failed:\n" * read(install_log, String))
            file = joinpath(dir, "check.R")
            write(file, String(take!(script)))
            libraries = split(read(`Rscript --vanilla -e "cat(.libPaths(), sep='\n')"`, String), '\n'; keepempty = false)
            text = withenv("R_LIBS_USER" => join([library; libraries], ':')) do
                read(`Rscript --vanilla $file rkpplbind`, String)
            end
            t = Dict(first(p) => last(p) for p in (split(l, "|"; limit = 2) for l in split(chomp(text), "\n")))
            for (i, (; n, K)) in enumerate(sets)
                b = cpp_toy(; n, K)
                bb, u, c = build_kernel(b), points[i], b.columns
                @test only(hexes(t["lnrm_$i"])) == log(sum(c[:cases]) / length(c[:cases]))
                @test only(hexes(t["lp_$i"])) ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
                @test hexes(t["traj_$i"]) ≈ prepare_query(bb, b, (:traj,))(u) rtol = 1e-13
                @test t["lp_length_$i"] == "RK entry 'toy_lp' failed with status 2 (length)"
            end
            @test t["positions"] == "_rkppl_index_1,_rkppl_index_2"
            @test hexes(t["index_1"]) == 1:4 && hexes(t["index_2"]) == 1:2
            @test only(hexes(t["gathers_lp"])) ≈ prepare_query(gbuilt, gathers, :sampler)(ug) rtol = 1e-13
        end
    end
end

# A law chosen by a condition: the ternary of `test_law_branches.jl`. The
# data entry computes the condition, so the gradient entry differentiates the
# selected branch with the condition constant.
const CPP_LAW = @rkppl begin
    x ~ fam == 1 ? LogNormal(a, b) : restricted(Normal(a, b), 0, Inf)
    y .~ Normal.(x, 1.0)
end
const CPP_LAW_Y = [1.2, 0.7, 1.9]

# `gradient = :unconstrained` adds the value-and-gradient entry, which static
# Enzyme differentiates (ReactiveKernels `docs/src/cpp-gradient.md`).
@testset "cpp_source of a built @rkppl program: gradient entry" begin
    bound = cpp_toy()
    built = build_kernel(bound)
    source = cpp_source(built, bound; name = :toy_lp, gradient = :unconstrained)
    header = cpp_header(source)
    # The value entry, and beside it the gradient entry: the same inputs, the
    # value, then the derivative with respect to `unconstrained`.
    @test occursin("int toy_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        "int64_t rk_K, const double* rk_cases_data, int64_t rk_cases_size, double rk_hi, " *
        "double rk_lo, const double* rk_x_data, int64_t rk_x_size, const double* rk_y_data, " *
        "int64_t rk_y_size, double rk_lnrm, double* rk_result_data);", header)
    @test occursin("int toy_lp_gradient(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        "int64_t rk_K, const double* rk_cases_data, int64_t rk_cases_size, double rk_hi, " *
        "double rk_lo, const double* rk_x_data, int64_t rk_x_size, const double* rk_y_data, " *
        "int64_t rk_y_size, double rk_lnrm, double* rk_result_data, " *
        "double* rk_unconstrained_gradient);", header)
    @test !occursin("_rkppl_", header)
    # The packed point is active and every other input constant.
    @test occursin("enzyme_dup, rk_unconstrained_data, rk_unconstrained_gradient, " *
        "enzyme_const, rk_unconstrained_size, enzyme_const, &rk_K_input", source)
    # One source serves every data set of the program.
    other = cpp_toy(; n = 7, K = 4)
    @test cpp_source(build_kernel(other), other; name = :toy_lp, gradient = :unconstrained) == source

    # The derivative is with respect to the packed parameters, so a data
    # input, a value the data entry computes, and the data entry are refused.
    @test_throws ContractValidationError cpp_source(built, bound; gradient = :x)
    @test_throws r"`gradient` names `x`, a data input" cpp_source(built, bound; gradient = :x)
    @test_throws r"`gradient` names `lnrm`, a data input" cpp_source(built, bound;
        gradient = (:unconstrained, :lnrm))
    @test_throws ContractValidationError cpp_source(built, bound; want = :data,
        gradient = :unconstrained)
    @test_throws r"the data entry \(`want = :data`\) .* has no gradient entry" cpp_source(built,
        bound; want = :data, gradient = :unconstrained)
    # ReactiveKernels' own refusals pass through: a name no input carries (a
    # parameter), a name twice, the exception runtime, a vector WANT and
    # several WANTs.
    @test_throws r"`gradient` port `sigma` is not a HAVE input" cpp_source(built, bound;
        gradient = :sigma)
    @test_throws ArgumentError cpp_source(built, bound; gradient = (:unconstrained, :unconstrained))
    @test_throws r"needs `runtime = :portable`" cpp_source(built, bound; runtime = :exceptions,
        gradient = :unconstrained)
    @test_throws CppEmissionError cpp_source(built, bound; want = :traj, gradient = :unconstrained)
    @test_throws CppEmissionError cpp_source(built, bound; want = (:sampler, :prior),
        gradient = :unconstrained)

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        law = CPP_LAW(; fam = 1, a = 0.5, b = 0.8) | (; y = CPP_LAW_Y)
        law_built = build_kernel(law)
        unit = join((source, cpp_source(built, bound; want = :data, name = :toy_data),
                     cpp_source(law_built, law; name = :law_lp, gradient = :unconstrained),
                     cpp_source(law_built, law; want = :data, name = :law_data)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "entries.cpp"), joinpath(dir, "entries." * Libdl.dlext)
            primal, reverse, optimized = (joinpath(dir, f) for f in ("p.ll", "e.ll", "o.bc"))
            write(file, unit)
            # At -O2, as a consumer compiles it. The toy's `eta` is an array
            # the entry allocates and fills in a loop; at -O2 such a loop can
            # need libEnzyme cb5597b1 or later (RK `docs/src/cpp-gradient.md`).
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $primal`)
            log = joinpath(dir, "enzyme.log")
            success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $primal -o $reverse`;
                stderr = log)) || error("static Enzyme failed:\n" * read(log, String))
            run(`$opt -passes=default\<O2\> $reverse -o $optimized`)
            run(`$clang -shared -fPIC $optimized -o $library`)
            handle = Libdl.dlopen(library)
            try
                lp, lp_gradient, data =
                    (Libdl.dlsym(handle, s) for s in (:toy_lp, :toy_lp_gradient, :toy_data))
                # Two data sets of different sizes from the one library.
                for (n, K) in ((5, 3), (7, 4))
                    b = cpp_toy(; n, K)
                    c = b.columns
                    x, y, cases = Vector{Float64}(c[:x]), Vector{Float64}(c[:y]), Vector{Float64}(c[:cases])
                    lnrm = Ref(NaN)
                    @test ccall(data, Cint, (Int64, Ptr{Cdouble}, Int64, Cdouble, Cdouble,
                        Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                        K, cases, length(cases), 2.0, 0.1, x, n, y, n, lnrm) == 0
                    toy_value(u, value) = ccall(lp, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble},
                        Int64, Cdouble, Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble,
                        Ref{Cdouble}), u, length(u), K, cases, length(cases), 2.0, 0.1, x, n, y, n,
                        lnrm[], value)
                    toy_gradient(u, value, du) = ccall(lp_gradient, Cint, (Ptr{Cdouble}, Int64, Int64,
                        Ptr{Cdouble}, Int64, Cdouble, Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble},
                        Int64, Cdouble, Ref{Cdouble}, Ptr{Cdouble}), u, length(u), K, cases,
                        length(cases), 2.0, 0.1, x, n, y, n, lnrm[], value, du)
                    bb = build_kernel(b)
                    for u in (collect(range(-0.3, 0.4; length = 3 + K)),
                              collect(range(0.6, -0.5; length = 3 + K)))
                        value, du, primal = Ref(NaN), fill(NaN, length(u)), Ref(NaN)
                        @test toy_gradient(u, value, du) == 0
                        @test toy_value(u, primal) == 0
                        # The gradient entry's value is the value entry's.
                        @test value[] === primal[]
                        native_value, native_du = cpp_native_gradient(bb, b, u)
                        @test value[] ≈ native_value rtol = 1e-13
                        @test du ≈ native_du rtol = 1e-12
                    end
                    # A point of another binding's length is the length error:
                    # the value is kept and the derivatives are zero.
                    u = collect(range(-0.3, 0.4; length = 2 + K))
                    value, du = Ref(7.0), fill(7.0, length(u))
                    @test toy_gradient(u, value, du) == 2
                    @test value[] == 7.0
                    @test du == zeros(length(u))
                end

                law_lp_gradient, law_data = (Libdl.dlsym(handle, s) for s in (:law_lp_gradient, :law_data))
                law_gradient(u, condition, fam, value, du) = ccall(law_lp_gradient, Cint, (Ptr{Cdouble},
                    Int64, Cdouble, Cdouble, Int64, Ptr{Cdouble}, Int64, Bool, Ref{Cdouble},
                    Ptr{Cdouble}), u, length(u), 0.5, 0.8, fam, CPP_LAW_Y, length(CPP_LAW_Y),
                    condition, value, du)
                # One library differentiates either law: the data entry
                # computes the condition from `fam`.
                for fam in (0, 1)
                    b = CPP_LAW(; fam, a = 0.5, b = 0.8) | (; y = CPP_LAW_Y)
                    bb = build_kernel(b)
                    condition = Ref(false)
                    @test ccall(law_data, Cint, (Cdouble, Cdouble, Int64, Ptr{Cdouble}, Int64, Ref{Bool}),
                        0.5, 0.8, fam, CPP_LAW_Y, length(CPP_LAW_Y), condition) == 0
                    for u in ([-0.4], [0.3])
                        value, du = Ref(NaN), [NaN]
                        @test law_gradient(u, condition[], fam, value, du) == 0
                        native_value, native_du = cpp_native_gradient(bb, b, u)
                        @test value[] ≈ native_value rtol = 1e-13
                        @test du ≈ native_du rtol = 1e-12
                        # The selected law's derivative in closed form, as
                        # `test_law_branches.jl` states it.
                        x = exp(u[1])
                        prior = fam == 1 ? -1 - (u[1] - 0.5) / 0.8^2 : -(x - 0.5) / 0.8^2 * x
                        @test du[1] ≈ prior + 1 + sum((CPP_LAW_Y .- x) .* x) rtol = 1e-12
                    end
                    value, du = Ref(7.0), [7.0, 7.0]
                    @test law_gradient([0.1, 0.2], condition[], fam, value, du) == 2
                    @test value[] == 7.0 && du == [0.0, 0.0]
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# A data-only matrix that a parameter vector multiplies, as a basis times its
# coefficients: binding computes the basis (it is a kernel's array operand),
# so the entries take their inputs as a record, and so does the gradient entry
# (ReactiveKernels 0.1.564; snag `cpp-source-gradi-ca37cee2`).
@kernel cpp_rec_cos_basis(t::Vector{Float64}, m::Int64) = begin
    table = begin
        out = zeros(length(t), m)
        for j in 1:m
            for i in 1:length(t)
                out[i, j] = cos(t[i] * j)
            end
        end
        out
    end
end
@kernel cpp_rec_basis_noise(basis::Matrix{Float64}, b::Vector{Float64}) = begin
    noise = basis * b
end
const CPP_REC_BASIS = @rkppl begin
    sigma ~ restricted(Normal(0, 1), 0, Inf)
    b[1:K] .~ Normal.(0, 1)
    basis = cpp_rec_cos_basis(t, K)
    eta = cpp_rec_basis_noise(basis, b)
    y .~ Normal.(eta, sigma)
end
cpp_rec_basis(; n = 4, K = 3) = CPP_REC_BASIS(; t = collect(range(0.1, 1.5; length = n)), K) |
    (; y = collect(range(1.0, -0.5; length = n)))

# The C layout of `rec_lp_inputs` (its header).
struct CppRecVector
    data::Ptr{Float64}
    length::Int64
end
struct CppRecMatrix
    data::Ptr{Float64}
    rows::Int64
    cols::Int64
end
struct CppRecInputs
    unconstrained::CppRecVector
    K::Int64
    t::CppRecVector
    y::CppRecVector
    basis::CppRecMatrix
end

@testset "cpp_source of a built @rkppl program: record gradient entry" begin
    bound = cpp_rec_basis()
    built = build_kernel(bound)
    source = cpp_source(built, bound; name = :rec_lp, gradient = :unconstrained)
    header = cpp_header(source)
    # Each entry also takes a caller's workspace (ReactiveKernels 0.1.579).
    @test occursin("int rec_lp(const rec_lp_inputs* rk_inputs, rec_lp_outputs* rk_outputs);\n" *
        "int rec_lp_ws(rk_cpp_workspace* rk_workspace, const rec_lp_inputs* rk_inputs, rec_lp_outputs* rk_outputs);\n" *
        "rk_cpp_workspace* rec_lp_workspace_new(void);\nvoid rec_lp_workspace_free(rk_cpp_workspace* rk_workspace);\n" *
        "int rec_lp_gradient(const rec_lp_inputs* rk_inputs, double* rk_result_data, " *
        "double* rk_unconstrained_gradient);\n" *
        "int rec_lp_gradient_ws(rk_cpp_workspace* rk_workspace, const rec_lp_inputs* rk_inputs, double* rk_result_data, " *
        "double* rk_unconstrained_gradient);", header)
    @test occursin("  rec_lp_inputs_rk_basis rk_basis;\n} rec_lp_inputs;", header)
    # The packed point is active; the basis and the other data are constant.
    @test occursin("enzyme_dup, rk_inputs->rk_unconstrained.data, rk_unconstrained_gradient, " *
        "enzyme_const, rk_inputs->rk_unconstrained.length, ", source)
    @test occursin("enzyme_const, rk_inputs->rk_basis.data, enzyme_const, rk_inputs->rk_basis.rows, " *
        "enzyme_const, rk_inputs->rk_basis.cols, ", source)
    @test sprint(show, cpp_entry(built, bound; name = :rec_lp, gradient = :unconstrained)) ==
        "CppEntry(:rec_lp, record ABI, gradient = (unconstrained))"
    other = cpp_rec_basis(; n = 6, K = 2)
    @test cpp_source(build_kernel(other), other; name = :rec_lp, gradient = :unconstrained) == source
    @test_throws r"`gradient` names `basis`, a data input" cpp_source(built, bound; gradient = :basis)

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "entries.cpp"), joinpath(dir, "entries." * Libdl.dlext)
            primal, reverse, optimized = (joinpath(dir, f) for f in ("p.ll", "e.ll", "o.bc"))
            write(file, source)
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $primal`)
            log = joinpath(dir, "enzyme.log")
            success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $primal -o $reverse`;
                stderr = log)) || error("static Enzyme failed:\n" * read(log, String))
            run(`$opt -passes=default\<O2\> $reverse -o $optimized`)
            run(`$clang -shared -fPIC $optimized -o $library`)
            handle = Libdl.dlopen(library)
            try
                lp, lp_gradient = Libdl.dlsym(handle, :rec_lp), Libdl.dlsym(handle, :rec_lp_gradient)
                record(u, t, y, basis, K) = CppRecInputs(CppRecVector(pointer(u), length(u)), K,
                    CppRecVector(pointer(t), length(t)), CppRecVector(pointer(y), length(y)),
                    CppRecMatrix(pointer(basis), size(basis)...))
                rec_value(u, t, y, basis, K, value) = GC.@preserve u t y basis value ccall(lp, Cint,
                    (Ref{CppRecInputs}, Ptr{Cdouble}), record(u, t, y, basis, K), value)
                rec_gradient(u, t, y, basis, K, value, du) = GC.@preserve u t y basis value du ccall(lp_gradient,
                    Cint, (Ref{CppRecInputs}, Ptr{Cdouble}, Ptr{Cdouble}), record(u, t, y, basis, K), value, du)
                # Two data sets of different sizes from the one library.
                for (n, K) in ((4, 3), (6, 2))
                    b = cpp_rec_basis(; n, K)
                    bb, c = build_kernel(b), b.columns
                    t, y = Vector{Float64}(c[:t]), Vector{Float64}(c[:y])
                    # What binding computed, as the data entry returns it.
                    basis = Matrix{Float64}(c[:basis])
                    @test basis == [cos(t[i] * j) for i in 1:n, j in 1:K]
                    for u in (collect(range(-0.3, 0.4; length = 1 + K)),
                              collect(range(0.6, -0.5; length = 1 + K)))
                        value, du, primal = [NaN], fill(NaN, length(u)), [NaN]
                        @test rec_gradient(u, t, y, basis, K, value, du) == 0
                        @test rec_value(u, t, y, basis, K, primal) == 0
                        @test value[1] === primal[1]
                        native_value, native_du = cpp_native_gradient(bb, b, u)
                        @test value[1] ≈ native_value rtol = 1e-13
                        @test du ≈ native_du rtol = 1e-12
                    end
                    # A point of another binding's length is the length error:
                    # the value is kept and the derivatives are zero.
                    u = collect(range(-0.3, 0.4; length = K))
                    value, du = [7.0], fill(7.0, K)
                    @test rec_gradient(u, t, y, basis, K, value, du) == 2
                    @test value == [7.0] && du == zeros(K)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# An ordered vector, `c ~ Ordered(d, n)`, is Stan's ordered transform, step for
# step as native execution: `c[1] = u[1]`, `c[i] = c[i - 1] + exp(u[i])`, with
# the log Jacobian `sum(u[2:end])`. Its length is data that the entry reads
# when it runs, so one source serves every `n`, 0 and 1 included.
const CPP_ORDERED = @rkppl begin
    c ~ Ordered(Normal(0, 2), n)
    y .~ Normal.(sum(c) + 0.5, 1.0)
end
const CPP_ORDERED_Y = [0.1, 0.2, -0.3]
cpp_ordered(n) = CPP_ORDERED(; n) | (; y = CPP_ORDERED_Y)

# The density in closed form: the element priors, the Jacobian and the
# likelihood of the ordered vector `u` maps to.
function cpp_ordered_density(u)
    normal(x, m, s) = -log(sqrt(2pi)) - log(s) - ((x - m) / s)^2 / 2
    c = isempty(u) ? Float64[] : cumsum([u[1]; exp.(u[2:end])])
    sum(normal.(c, 0, 2); init = 0.0) + sum(u[2:end]; init = 0.0) +
        sum(normal.(CPP_ORDERED_Y, sum(c; init = 0.0) + 0.5, 1); init = 0.0)
end

@testset "cpp_source of a built @rkppl program: ordered vectors" begin
    ns = (0, 1, 2, 5)
    sources = [cpp_source(build_kernel(cpp_ordered(n)), cpp_ordered(n); name = :ordered_lp,
        gradient = :unconstrained) for n in ns]
    @test allequal(sources)
    @test allequal(cpp_source(build_kernel(cpp_ordered(n)), cpp_ordered(n); name = :ordered_lp)
        for n in ns)
    @test occursin("int ordered_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        "int64_t rk_n, const double* rk_y_data, int64_t rk_y_size, double* rk_result_data);",
        cpp_header(first(sources)))
    # The origin, inside, and far out of the transform, at each length.
    points(n) = (zeros(n), [-0.7 + 0.5 * (i - 1) for i in 1:n], [3.0 * (-1)^i for i in 1:n])
    y = CPP_ORDERED_Y
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        source = cpp_source(build_kernel(cpp_ordered(0)), cpp_ordered(0); name = :ordered_lp)
        mktempdir() do dir
            file, library = joinpath(dir, "ordered.cpp"), joinpath(dir, "ordered." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                ordered_lp, value = Libdl.dlsym(handle, :ordered_lp), Ref(NaN)
                call(u, n) = ccall(ordered_lp, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble},
                    Int64, Ref{Cdouble}), u, length(u), n, y, length(y), value)
                for n in ns
                    b = cpp_ordered(n)
                    native = prepare_query(build_kernel(b), b, :sampler)
                    for u in points(n)
                        @test call(u, n) == 0
                        @test value[] ≈ native(u) rtol = 1e-13
                        @test value[] ≈ cpp_ordered_density(u) rtol = 1e-13
                    end
                    # A point of another length: the length error.
                    value[] = 7.0
                    @test call(zeros(n + 1), n) == 2
                    @test value[] == 7.0
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "ordered.cpp"), joinpath(dir, "ordered." * Libdl.dlext)
            primal, reverse, optimized = (joinpath(dir, f) for f in ("p.ll", "e.ll", "o.bc"))
            write(file, first(sources))
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $primal`)
            log = joinpath(dir, "enzyme.log")
            success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $primal -o $reverse`;
                stderr = log)) || error("static Enzyme failed:\n" * read(log, String))
            run(`$opt -passes=default\<O2\> $reverse -o $optimized`)
            run(`$clang -shared -fPIC $optimized -o $library`)
            handle = Libdl.dlopen(library)
            try
                lp_gradient = Libdl.dlsym(handle, :ordered_lp_gradient)
                gradient(u, n, value, du) = ccall(lp_gradient, Cint, (Ptr{Cdouble}, Int64, Int64,
                    Ptr{Cdouble}, Int64, Ref{Cdouble}, Ptr{Cdouble}), u, length(u), n, y, length(y),
                    value, du)
                for n in ns
                    b = cpp_ordered(n)
                    bb = build_kernel(b)
                    for u in points(n)
                        value, du = Ref(NaN), fill(NaN, n)
                        @test gradient(u, n, value, du) == 0
                        native_value, native_du = cpp_native_gradient(bb, b, u)
                        @test value[] ≈ native_value rtol = 1e-13
                        @test du ≈ native_du rtol = 1e-12
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# Scalar priors of one family, `a ~ Normal(0, 1)` beside `b ~ Normal(0, 1)` or
# `b ~ Normal(0, 2)`, share one prior whose settings are typed vector literals,
# `Float64[0.0, 0.0]`; `cpp_source` translates them from ReactiveKernels
# 0.1.573 and refused them before.
const CPP_SAME_FAMILY_X = [0.5, -1.0, 1.5, 0.0, -0.5]
const CPP_SAME_FAMILY_Y = [0.9, -1.2, 2.1, 0.3, -0.4]
const CPP_SAME_FAMILY = (
    (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        y .~ Normal.(a .+ b .* x, 1.0)
    end) => 1.0,
    (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 2)
        y .~ Normal.(a .+ b .* x, 1.0)
    end) => 2.0)
cpp_same_family(model) = model() | (; x = CPP_SAME_FAMILY_X, y = CPP_SAME_FAMILY_Y)
function cpp_same_family_density(u, sd)
    normal(x, m, s) = -log(sqrt(2pi)) - log(s) - ((x - m) / s)^2 / 2
    a, b = u
    normal(a, 0, 1) + normal(b, 0, sd) + sum(normal.(CPP_SAME_FAMILY_Y, a .+ b .* CPP_SAME_FAMILY_X, 1))
end

@testset "cpp_source of a built @rkppl program: scalar priors of one family" begin
    points = ([0.0, 0.0], [0.3, -0.7], [-2.0, 1.5])
    x, y = CPP_SAME_FAMILY_X, CPP_SAME_FAMILY_Y
    sources = [cpp_source(build_kernel(cpp_same_family(m)), cpp_same_family(m); name = :same_lp)
        for (m, _) in CPP_SAME_FAMILY]
    gradient_sources = [cpp_source(build_kernel(cpp_same_family(m)), cpp_same_family(m); name = :same_lp,
        gradient = :unconstrained) for (m, _) in CPP_SAME_FAMILY]
    for source in [sources; gradient_sources]
        @test occursin("int same_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
            "const double* rk_x_data, int64_t rk_x_size, const double* rk_y_data, int64_t rk_y_size, " *
            "double* rk_result_data);", cpp_header(source))
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        for ((model, sd), source) in zip(CPP_SAME_FAMILY, sources)
            b = cpp_same_family(model)
            native = prepare_query(build_kernel(b), b, :sampler)
            mktempdir() do dir
                file, library = joinpath(dir, "same.cpp"), joinpath(dir, "same." * Libdl.dlext)
                write(file, source)
                run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    same_lp, value = Libdl.dlsym(handle, :same_lp), Ref(NaN)
                    for u in points
                        @test ccall(same_lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                            Ptr{Cdouble}, Int64, Ref{Cdouble}), u, length(u), x, length(x), y,
                            length(y), value) == 0
                        @test value[] ≈ native(u) rtol = 1e-13
                        @test value[] ≈ cpp_same_family_density(u, sd) rtol = 1e-13
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        for ((model, _), source) in zip(CPP_SAME_FAMILY, gradient_sources)
            b = cpp_same_family(model)
            bb = build_kernel(b)
            mktempdir() do dir
                file, library = joinpath(dir, "same.cpp"), joinpath(dir, "same." * Libdl.dlext)
                primal, reverse, optimized = (joinpath(dir, f) for f in ("p.ll", "e.ll", "o.bc"))
                write(file, source)
                run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $primal`)
                log = joinpath(dir, "enzyme.log")
                success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $primal -o $reverse`;
                    stderr = log)) || error("static Enzyme failed:\n" * read(log, String))
                run(`$opt -passes=default\<O2\> $reverse -o $optimized`)
                run(`$clang -shared -fPIC $optimized -o $library`)
                handle = Libdl.dlopen(library)
                try
                    lp_gradient = Libdl.dlsym(handle, :same_lp_gradient)
                    for u in points
                        value, du = Ref(NaN), fill(NaN, 2)
                        @test ccall(lp_gradient, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                            Ptr{Cdouble}, Int64, Ref{Cdouble}, Ptr{Cdouble}), u, length(u), x,
                            length(x), y, length(y), value, du) == 0
                        native_value, native_du = cpp_native_gradient(bb, b, u)
                        @test value[] ≈ native_value rtol = 1e-13
                        @test du ≈ native_du rtol = 1e-12
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

# A vector literal a program defines, `v = [a, b]` or `v = Float64[a, b]`, or
# passes to a kernel, `cpp_vect_weighted([a, b], [K], [2])`, is a value of its
# own in the built graph: the call `Base.vect(a, b)` or `getindex(Float64, a,
# b)`. `cpp_source` translates it from ReactiveKernels 0.1.585, and from
# ReactiveKernelsPPL 0.1.383 the helpers such programs reach: the row count of
# the observations beside a location (`_observation_rows`), the location over
# those rows (`_ppl_rows`), and the number check of an undotted constructor's
# argument a kernel computes (`_one_distribution_argument`). It refused each
# before (snag `cpp-graph-vect-l-3c921dcf`, from EpiNow2's model).
@kernel cpp_vect_weighted(p::Vector{Float64}, k::Vector{Int64}, c::Vector{Int64}) = begin
    s = p[1] * k[1] + p[2] * c[1]
end
@kernel cpp_vect_twice(v::Vector{Float64}) = begin
    w = 2 .* v
end
const CPP_VECT_Y = [0.1, -0.4, 0.9]
const CPP_VECT = (
    (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        v = [a, b]
        y .~ Normal.(sum(v), 1)
    end) => u -> u[1] + u[2],
    (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        v = Float64[a, b]
        y .~ Normal.(sum(v), 1)
    end) => u -> u[1] + u[2],
    (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        y .~ Normal.(cpp_vect_weighted([a, b], [K], [2]), 1)
    end) => u -> 3 * u[1] + 2 * u[2])
# The location over `x`'s rows, a column of `y`'s length or a single row.
const CPP_VECT_ROWS = @rkppl begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    v = Float64[a, b]
    y .~ Normal.(v[1] .+ v[2] .* x, 1)
end
# `a`'s location reads a kernel's result, so it is checked to be a number.
const CPP_VECT_ONE = @rkppl begin
    b ~ Normal(0, 1)
    w = cpp_vect_twice([b, b])
    a ~ Normal(m - w[2], 1)
    y .~ Normal.(a + b, 1)
end
const CPP_VECT_VECTOR = @rkppl begin
    b ~ Normal(0, 1)
    w = cpp_vect_twice([b, b])
    a ~ Normal(m .- w, 1)
    y .~ Normal.(a + b, 1)
end
cpp_vect_normal(x, m) = -log(sqrt(2pi)) - (x - m)^2 / 2
# The C layout of the kernel-argument program's data entry (its header): the
# literals `[K]` and `[2]` are data positions it computes.
struct CppVectDataInputs
    K::Int64
    y::Ptr{Cdouble}
    y_length::Int64
end
struct CppVectDataOutputs
    k::Ptr{Int64}
    k_capacity::Int64
    k_length::Int64
    c::Ptr{Int64}
    c_capacity::Int64
    c_length::Int64
end

@testset "cpp_source of a built @rkppl program: vector literals" begin
    points = ([0.0, 0.0], [0.3, -0.7], [-2.0, 1.5])
    y = CPP_VECT_Y
    bounds = [model() | (; y) for (model, _) in CPP_VECT[1:2]]
    push!(bounds, first(CPP_VECT[3])(; K = 3) | (; y))
    rows_bound = CPP_VECT_ROWS(; x = [0.5, -1.0, 2.0]) | (; y)
    one_bound = CPP_VECT_ONE(; m = 0.4) | (; y)
    sources = [cpp_source(build_kernel(b), b; name = :vect_lp) for b in bounds]
    rows_source = cpp_source(build_kernel(rows_bound), rows_bound; name = :vect_lp)
    one_source = cpp_source(build_kernel(one_bound), one_bound; name = :vect_lp)
    signature(inputs) = "int vect_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        inputs * "const double* rk_y_data, int64_t rk_y_size, double* rk_result_data);"
    @test occursin(signature(""), cpp_header(sources[1]))
    @test occursin(signature(""), cpp_header(sources[2]))
    @test occursin("int vect_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        "int64_t rk_K, const double* rk_y_data, int64_t rk_y_size, " *
        "const int64_t* rk__rkppl_data_y_location_1_data, int64_t rk__rkppl_data_y_location_1_size, " *
        "const int64_t* rk__rkppl_data_y_location_2_data, int64_t rk__rkppl_data_y_location_2_size, " *
        "double* rk_result_data);", cpp_header(sources[3]))
    data_source = cpp_source(build_kernel(bounds[3]), bounds[3]; want = :data, name = :vect_data)
    @test occursin("int vect_data(const vect_data_inputs* rk_inputs, vect_data_outputs* rk_outputs);",
        cpp_header(data_source))
    @test occursin(signature("const double* rk_x_data, int64_t rk_x_size, "), cpp_header(rows_source))
    @test occursin(signature("double rk_m, "), cpp_header(one_source))
    # One source serves every data set, a single row of `x` included.
    single = CPP_VECT_ROWS(; x = [0.5]) | (; y)
    @test cpp_source(build_kernel(single), single; name = :vect_lp) == rows_source
    # The gradient entries of the same programs.
    for b in [bounds; rows_bound; one_bound]
        @test occursin("vect_lp_gradient", cpp_source(build_kernel(b), b; name = :vect_lp,
            gradient = :unconstrained))
    end
    # An argument that is not a number is refused, as `jax_source` and
    # native evaluation refuse it.
    vector = CPP_VECT_VECTOR(; m = 0.4) | (; y)
    @test_throws ContractValidationError cpp_source(build_kernel(vector), vector)

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        mktempdir() do dir
            function vect_entry(source, file)
                path, library = joinpath(dir, file * ".cpp"), joinpath(dir, file * "." * Libdl.dlext)
                write(path, source)
                run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $path -o $library`)
                library
            end
            for (i, ((_, location), source)) in enumerate(zip(CPP_VECT, sources))
                native = prepare_query(build_kernel(bounds[i]), bounds[i], :sampler)
                handle = Libdl.dlopen(vect_entry(i == 3 ? join((source, data_source), "\n") : source, "vect$i"))
                try
                    lp, value = Libdl.dlsym(handle, :vect_lp), Ref(NaN)
                    if i == 3
                        # The data entry computes the positions `[K]` and `[2]`,
                        # as binding holds them.
                        k, c = fill(Int64(-1), 2), fill(Int64(-1), 2)
                        inputs = Ref(CppVectDataInputs(3, pointer(y), length(y)))
                        outputs = Ref(CppVectDataOutputs(pointer(k), 2, -1, pointer(c), 2, -1))
                        @test GC.@preserve y k c ccall(Libdl.dlsym(handle, :vect_data), Cint,
                            (Ref{CppVectDataInputs}, Ref{CppVectDataOutputs}), inputs, outputs) == 0
                        k, c = k[1:outputs[].k_length], c[1:outputs[].c_length]
                        held = ReactiveKernelsPPL.entry_data(bounds[3])
                        @test k == held._rkppl_data_y_location_1 == [3]
                        @test c == held._rkppl_data_y_location_2 == [2]
                    end
                    for u in points
                        status = i == 3 ?
                            ccall(lp, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64, Ptr{Int64},
                                Int64, Ptr{Int64}, Int64, Ref{Cdouble}), u, length(u), 3, y, length(y),
                                k, length(k), c, length(c), value) :
                            ccall(lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                u, length(u), y, length(y), value)
                        @test status == 0
                        @test value[] ≈ native(u) rtol = 1e-13
                        @test value[] ≈ cpp_vect_normal(u[1], 0) + cpp_vect_normal(u[2], 0) +
                            sum(cpp_vect_normal.(y, location(u))) rtol = 1e-13
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
            handle = Libdl.dlopen(vect_entry(rows_source, "rows"))
            try
                lp, value = Libdl.dlsym(handle, :vect_lp), Ref(NaN)
                call(u, x) = ccall(lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                    Ref{Cdouble}), u, length(u), x, length(x), y, length(y), value)
                for x in ([0.5, -1.0, 2.0], [0.5])
                    b = CPP_VECT_ROWS(; x) | (; y)
                    native = prepare_query(build_kernel(b), b, :sampler)
                    for u in points
                        @test call(u, x) == 0
                        @test value[] ≈ native(u) rtol = 1e-13
                        @test value[] ≈ cpp_vect_normal(u[1], 0) + cpp_vect_normal(u[2], 0) +
                            sum(cpp_vect_normal.(y, u[1] .+ u[2] .* x)) rtol = 1e-13
                    end
                end
                # Two rows beside `y`'s three: the dimension error (status 1)
                # that binding them raises in Julia.
                @test_throws ContractValidationError CPP_VECT_ROWS(; x = [0.5, 1.0]) | (; y)
                @test call(points[2], [0.5, 1.0]) == 1
            finally
                Libdl.dlclose(handle)
            end
            native = prepare_query(build_kernel(one_bound), one_bound, :sampler)
            handle = Libdl.dlopen(vect_entry(one_source, "one"))
            try
                lp, value = Libdl.dlsym(handle, :vect_lp), Ref(NaN)
                for u in points
                    @test ccall(lp, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                        u, length(u), 0.4, y, length(y), value) == 0
                    b, a = u
                    @test value[] ≈ native(u) rtol = 1e-13
                    @test value[] ≈ cpp_vect_normal(b, 0) + cpp_vect_normal(a, 0.4 - 2b) +
                        sum(cpp_vect_normal.(y, a + b)) rtol = 1e-13
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# The compiler and flags of a libc++ build, or `nothing`: wasi-sdk's libc++
# (`RK_WASI_SYSROOT` with clang++-21, as ReactiveKernels'
# `test/test_cpp_bindings.jl` compiles for wasm32), else the host's
# `clang++ -stdlib=libc++` if it has that library. libstdc++'s `<cmath>`
# brings `std::max` and the rest of `<bits/stl_algobase.h>` with it and
# libc++'s does not, so a source naming a facility of a header the portable
# runtime does not include compiles natively and fails there (snag
# `portable-cpp-std-f7843efc`: the simplex transform's `std::max`).
function cpp_libcxx()
    sysroot, clang = get(ENV, "RK_WASI_SYSROOT", ""), Sys.which("clang++-21")
    if !isempty(sysroot) && clang !== nothing
        libcxx = joinpath(sysroot, "include", "wasm32-wasip1", "noeh", "c++", "v1")
        return `$clang --target=wasm32-wasip1 --sysroot=$sysroot -nostdinc++ -isystem $libcxx -fno-exceptions -std=c++17`
    end
    clang = Sys.which("clang++")
    clang === nothing && return nothing
    compiler = `$clang -stdlib=libc++ -fno-exceptions -std=c++17`
    mktempdir() do dir
        probe = joinpath(dir, "probe.cpp")
        write(probe, "#include <cmath>\n")
        success(pipeline(`$compiler -fsyntax-only $probe`; stdout = devnull, stderr = devnull)) ? compiler : nothing
    end
end

@testset "cpp_source of a built @rkppl program: compiles against libc++" begin
    compiler = cpp_libcxx()
    if compiler === nothing
        @test_skip "a libc++ (RK_WASI_SYSROOT, or clang++ -stdlib=libc++) is needed"
    else
        toy, gathers = cpp_toy(), CPP_GATHERS(; K = 4, rows = [3, 1, 3], on = 1, n = 2) | (; y = [0.3, 0.5])
        bounds = CPP_BOUNDS(; lo = [0.0, 0.1], hi = [Inf, 2.0], y = [0.3, 0.5])
        law, same = CPP_LAW(; fam = 1, a = 0.5, b = 0.8) | (; y = CPP_LAW_Y), cpp_same_family(first(first(CPP_SAME_FAMILY)))
        vect = first(CPP_VECT[3])(; K = 3) | (; y = CPP_VECT_Y)
        rows = CPP_VECT_ROWS(; x = [0.5, -1.0, 2.0]) | (; y = CPP_VECT_Y)
        sources = [
            "toy" => cpp_source(build_kernel(toy), toy; name = :toy_lp, gradient = :unconstrained),
            "toy data" => cpp_source(build_kernel(toy), toy; want = :data, name = :toy_data),
            "bounds" => cpp_source(build_kernel(bounds), bounds; name = :bounds_lp),
            "gathers" => cpp_source(build_kernel(gathers), gathers; name = :gathers_lp),
            "gathers data" => cpp_source(build_kernel(gathers), gathers; want = :data, name = :gathers_data),
            "law" => cpp_source(build_kernel(law), law; name = :law_lp, gradient = :unconstrained),
            "record" => cpp_source(build_kernel(cpp_rec_basis()), cpp_rec_basis(); name = :rec_lp,
                gradient = :unconstrained),
            "ordered" => cpp_source(build_kernel(cpp_ordered(2)), cpp_ordered(2); name = :ordered_lp,
                gradient = :unconstrained),
            "same family" => cpp_source(build_kernel(same), same; name = :same_lp, gradient = :unconstrained),
            "vector literal" => cpp_source(build_kernel(vect), vect; name = :vect_lp, gradient = :unconstrained),
            "vector literal data" => cpp_source(build_kernel(vect), vect; want = :data, name = :vect_data),
            "vector literal rows" => cpp_source(build_kernel(rows), rows; name = :rows_lp, gradient = :unconstrained)]
        # A Dirichlet prior's `loggamma` brings Boost.Math's digamma, whose
        # headers `RK_CPP_BOOST_INCLUDE` names when the compiler lacks them.
        boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
        flags = isempty(boost) ? String[] : ["-isystem", boost]
        mktempdir() do dir
            probe = joinpath(dir, "boost.cpp")
            write(probe, "#include <boost/math/special_functions/digamma.hpp>\n")
            if success(pipeline(`$compiler -fsyntax-only $flags $probe`; stdout = devnull, stderr = devnull))
                simplex = CPP_SIMPLEX(; alpha = [1.0, 2.0, 3.0, 0.5], x = [0.5, 1.0, 2.0, -1.0]) | (; y = [0.3, 0.5])
                push!(sources, "simplex" => cpp_source(build_kernel(simplex), simplex; name = :simplex_lp,
                    gradient = :unconstrained))
            else
                @test_skip "Boost.Math headers are needed to compile a Dirichlet entry against libc++"
            end
            for (label, source) in sources
                file, buildlog = joinpath(dir, "unit.cpp"), joinpath(dir, "build.log")
                write(file, source)
                compiled = success(pipeline(`$compiler -fsyntax-only $flags $file`; stdout = buildlog, stderr = buildlog))
                compiled || @info "libc++ build of the $label entry failed" log = read(buildlog, String)
                @test compiled
            end
        end
    end
end
