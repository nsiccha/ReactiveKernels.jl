module DerivativeStabilityTests
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Enzyme, Test

# The check of the derivative native Enzyme compiles for a prepared program
# (snag `rk-ad-pass-type-b179e693`, user decision
# `ReactiveKernels:snag.rk-ad-pass-type-b179e693/decisions/2026-11-17T22-00-23-356-1auv5ma`):
# `type_stability` at `:all` covers the derivative's run-time dispatch and boxes,
# `ad_allocations` its allocations, and `ad_derivative_report` lists every
# finding. Reading the derivative needs Enzyme's dogfood repair
# `derivative_report`; without it the derivative is not checked.

const HOOK = isdefined(Enzyme, :derivative_report) &&
    isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(:derivative_report)

@kernel gathered_product(q::Vector{Float64}; rows::Vector{Int}, factor::Matrix{Float64}) = begin
    matrix = reshape(q, :, size(factor, 1))
    selected = view(matrix, rows, :)
    total::Float64 = sum(abs2, selected * factor)
end

@kernel linear_gaussian(a::Float64, b::Float64, s::Float64, x::Vector{Float64},
                        y::Vector{Float64}) = begin
    mu = a .+ b .* x
    total::Float64 = sum(-0.5 .* ((y .- mu) ./ s) .^ 2) - length(y) * log(s)
    return total
end

@kernel plate_location(a::Float64, s::Float64, t::Vector{Float64},
                       y::Vector{Float64}) = begin
    mu = t .* exp(a)
    pointwise = plate(y, mu) do yi, mi
        -0.5 * ((yi - mi) / s)^2 - log(s)
    end
    total::Float64 = sum(pointwise)
    return total
end

# A plate over RK's scalar rule: the rule's tape over the plate is a native
# allocation whose size is the plate's length. `rk_expm1` has no vector twin,
# so every Enzyme calls its rule in the cells.
@kernel expm1_rule(beta::Vector{Float64}, X::Matrix{Float64},
                   y::Vector{Float64}) = begin
    eta = X * beta
    pointwise = plate(y, eta) do yi, ei
        yi * ei - rk_expm1(ei)
    end
    total::Float64 = sum(pointwise)
    return total
end

# A helper that reads a global of abstract type: its call dispatches at run
# time, in the primal (found at `:all`) and in the derivative.
const SCALE = Ref{Any}(2.0)
hidden(x) = (SCALE[] * x)::Float64
@kernel hidden_scale(a::Float64, y::Vector{Float64}) = begin
    mu = hidden(a)
    total::Float64 = -sum(abs2, y .- mu)
    return total
end

# A helper Enzyme differentiates on its own, called from two statements: its
# derivative's allocation is one finding whose frames end in the helper, and
# whose call sites are the two statements.
@noinline function scaled_total(v::Vector{Float64}, c::Float64)
    w = v .* c
    return sum(w)
end
@kernel two_callers(a::Float64, y::Vector{Float64}) = begin
    u::Float64 = scaled_total(y, a)
    w::Float64 = scaled_total(y, 2a)
    total::Float64 = u * w
    return total
end

# Matrix-vector products whose factors are strided views: a sampled matrix
# and vector packed in one vector, as ReactiveKernelsPPL lays out a model's
# parameters, and a matrix's every other row.
@kernel packed_products(u::Vector{Float64}) = begin
    A = reshape(view(u, 1:9), 3, 3)
    z = view(u, 10:12)
    total::Float64 = sum(abs2, A * z) + sum(abs2, transpose(z) * A)
end
@kernel stepped_product(A::Matrix{Float64}, z::Vector{Float64}) = begin
    total::Float64 = sum(abs2, view(A, 1:2:5, :) * z)
end

# The cells of one tile times a shared integer matrix.
@kernel integer_plate(q::Vector{Vector{Float64}}, A::Matrix{Int}, θ::Vector{Float64}) = begin
    total::Float64 = sum(plate(q) do x
        sum(A * (θ .* x))
    end)
end

# The same with views of a `Float64` matrix: one with gaps in its rows, and one
# without, as which a sampled matrix lies in the sampler's vector.
@kernel gapped_plate(q::Vector{Vector{Float64}}, F::Matrix{Float64}, θ::Vector{Float64}) = begin
    A = view(F, 1:2:size(F, 1), :)
    total::Float64 = sum(plate(q) do x
        sum(A * (θ .* x))
    end)
end

@kernel sampled_plate(q::Vector{Vector{Float64}}, u::Vector{Float64}, m::Int, θ::Vector{Float64}) = begin
    A = reshape(view(u, 3:(m * length(θ) + 2)), m, length(θ))
    total::Float64 = sum(plate(q) do x
        sum(A * (θ .* x))
    end)
end

# Views on either side, transposed or not, and a matrix times its transpose.
@kernel view_products(F::Matrix{Float64}, u::Vector{Float64}) = begin
    G = view(F, 1:2:size(F, 1), :)
    R = reshape(view(u, 2:(length(G) + 1)), size(G, 1), size(G, 2))
    total::Float64 = sum(abs2, G * transpose(R)) + sum(abs2, transpose(G) * R) +
        sum(abs2, transpose(G) * transpose(R * transpose(R))) + sum(abs2, transpose(G) * G)
end

@kernel weighted_right(A, B::Matrix{Float64}, w::Matrix{Float64}) = begin
    total::Float64 = sum(w .* (A * B))
end

@kernel weighted_right_view(F::Matrix{Float64}, B::Matrix{Float64}, w::Matrix{Float64}) = begin
    total::Float64 = sum(w .* (view(F, 1:2:size(F, 1), :) * B))
end

@kernel picked_rows(F::Matrix{Float64}, r::Vector{Int}, B::Matrix{Float64}) = begin
    total::Float64 = sum(view(F, r, :) * B)
end

@kernel integer_products(X::Matrix{Float64}, A) = begin
    left = X * transpose(A)
    right = transpose(A) * transpose(X)
    total::Float64 = sum(abs2, left) + sum(abs2, right)
end

@kernel quadratic(q::Vector{Float64}, scale::Float64) = begin
    total::Float64 = scale * sum(abs2, q) / 2
    return total
end

# A packed vector whose selected entries come from an active vector, the shape
# of ReactiveKernelsPPL's compact cell point: `base` and `slots` are constant.
struct Overlay{B,A,S} <: AbstractVector{Float64}
    base::B
    active::A
    slots::S
end
Base.size(p::Overlay) = size(p.base)
Base.IndexStyle(::Type{<:Overlay}) = IndexLinear()
@inline Base.getindex(p::Overlay, j::Int) =
    iszero(p.slots[j]) ? p.base[j] : p.active[p.slots[j]]

# Two WANT ports, one a view of the overlay: a pullback keeps both values.
@kernel overlay_ports(base::Vector{Float64}, active::Vector{Float64},
                      slots::Vector{Int32}) = begin
    block = view(Overlay(base, active, slots), 1:4)
    total::Float64 = sum(abs2, block)
end

const n = 16
const x = collect(range(-1, 1; length = n))
const y = 0.3 .+ 0.7 .* x .+ 0.1 .* sin.(1:n)
const X = hcat(ones(n), x)
const yb = Float64.(sin.(1:n) .> 0)
const backend = AutoEnzyme(; mode = Enzyme.Reverse)

const quiet = Base.CoreLogging.Warn
derivative_warning(pattern) =
    (:warn, Regex("ReactiveKernels: the reverse-mode derivative .*" * pattern, "s"))

function refusal(f)
    try
        f()
    catch err
        return err
    end
    nothing
end

@testset "ad_allocations: choices" begin
    @test_throws ArgumentError prepare_ad(plate_location, backend, 0.1, 1.2, x, y;
        want = :total, active = :a, ad_allocations = :sometimes)
end

@testset "unstable: code run undifferentiated counts with Enzyme's reachability repair" begin
    # Enzyme's repair `derivative_report_reachability` marks the code of a
    # function only called on an error path `throw_only`; with it, `unstable`
    # also counts calls in code the derivative runs undifferentiated.
    frame(file) = Base.StackTraces.StackFrame(:f, Symbol(file), 1)
    finding(sweep; throw_only = false, file = "/pkg/src/helper.jl") =
        (; kind = :dynamic_dispatch, callee = "jl_invoke", in_function = "f", sweep,
         frames = [frame(file)], in_loop = false, throw_only, bytes = nothing, count = 1)
    # Julia's own functions stay exempt, as their bodies are in the primal check.
    derivative = (; func = Nothing, mode = :reverse, note = "",
        findings = [finding(:primal), finding(:forward), finding(:primal; throw_only = true),
                    finding(:primal; file = "./sort.jl"),
                    finding(:primal; file = joinpath(Sys.STDLIB, "Logging", "src", "x.jl")),
                    # A statement of RK's generated code is not Julia's own,
                    # though its file starts like Base's.
                    finding(:primal; file = "./rk:mu")])
    flag = ReactiveKernels._DERIVATIVE_REPORT_REACHABILITY
    saved = flag[]
    try
        flag[] = false
        @test [last(p).sweep for p in ADDerivativeReport(nothing, [derivative]).unstable] ==
            [:forward]
        flag[] = true
        @test [last(p).sweep for p in ADDerivativeReport(nothing, [derivative]).unstable] ==
            [:primal, :forward, :primal]
    finally
        flag[] = saved
    end
end

@testset "unstable: Julia's logging macros are exempt under each name of their file" begin
    # GPUCompiler 2.33 gives Base's files their installed path in debug info,
    # where earlier versions kept `./logging.jl`. From Julia 1.13 on the file is
    # `logging/logging.jl`, so its name is asked of Julia.
    source = chopprefix(String(first(methods(Base.CoreLogging.logmsg_code)).file), "./")
    installed = joinpath(normpath(Sys.BINDIR, Base.DATAROOTDIR, "julia", "base"), source)
    @test isfile(installed)
    finding(func, file) =
        (; kind = :dynamic_dispatch, callee = "jl_invoke", in_function = "f", sweep = :forward,
         frames = [Base.StackTraces.StackFrame(func, Symbol(file), 1)], in_loop = false,
         throw_only = false, bytes = nothing, count = 1)
    unstable(func, file) = length(ADDerivativeReport(nothing,
        [(; func = Nothing, mode = :reverse, note = "", findings = [finding(func, file)])]).unstable)
    macro_code = Symbol("macro expansion")
    @test [unstable(macro_code, file) for file in (source, "./" * source, installed)] ==
        [0, 0, 0]
    # Neither a client's file of that name nor another function in Base's file.
    @test unstable(macro_code, "/pkg/src/logging.jl") == 1
    @test unstable(:helper, installed) == 1
end

# Enzyme's repair `derivative_report_call_sites` gives a finding the call sites
# of the function holding it (snag `ad-derivative-re-ad950539`, todo `0jg8cg0`).
@testset "a derivative message lists a finding's call sites" begin
    frame(func, file, line) = Base.StackTraces.StackFrame(func, Symbol(file), line)
    site(in_function, frames, call_sites; in_loop = false, count = 1, throw_only = false) =
        (; in_function, sweep = :combined, frames, in_loop, throw_only, count, call_sites)
    finding = (; kind = :gc_allocation, callee = "jl_alloc_array_1d", in_function = "h",
               sweep = :forward, frames = [frame(:helper, "./h.jl", 3)], in_loop = false,
               throw_only = false, bytes = nothing, count = 1)
    head = "  - an allocation on Julia's heap, `jl_alloc_array_1d` (in the forward sweep)\n" *
           "      at helper @ ./h.jl:3"
    # Without the repair a finding has no call sites: the message is unchanged.
    @test ReactiveKernels._derivative_finding_line(finding) == head
    @test ReactiveKernels._derivative_finding_line((; finding..., call_sites = [])) == head
    # Enzyme shares a function's call sites between the sites that call it:
    # they print once, nested under the site they belong to.
    outer = [site("g", [frame(:g, "./g.jl", 7)], [])]
    sites = [site("m", [frame(:mid, "./m.jl", 1), frame(:caller, "./m.jl", 9)], outer),
             site("m", [frame(:mid, "./m.jl", 2)], outer),
             site("loop", [], []; in_loop = true, count = 3)]
    @test ReactiveKernels._derivative_finding_line((; finding..., call_sites = sites)) ==
        join([head,
              "      called from 3 sites:",
              "      - at mid @ ./m.jl:1",
              "        at caller @ ./m.jl:9",
              "        called from 1 site:",
              "        - at g @ ./g.jl:7",
              "      - at mid @ ./m.jl:2",
              "        called from the same site as above",
              "      - in `loop` (in a loop, 3 calls)"], "\n")
end

if !HOOK
    @testset "without Enzyme's derivative report the derivative is not checked" begin
        # Never refused, warned once where a check was asked for.
        kernel = prepare(linear_gaussian)
        prepared = prepare_ad(kernel, backend, 0.1, 0.5, 1.2, x, y; active = :a,
                              ad_allocations = :error)
        @test ad_value_and_gradient(prepared, 0.1, 0.5, 1.2, x, y)[1] ≈ kernel(0.1, 0.5, 1.2, x, y)
        @test_throws ArgumentError ad_derivative_report(prepared, 0.1, 0.5, 1.2, x, y)
    end
else

@testset "strict gradient and Hessian of a gathered matrix product" begin
    q = [0.3, 0.6, 0.7, -0.5, -0.1, 0.9]
    v = [0.6, -1.0, 0.2, 0.7, 0.3, -0.9]
    factor = [0.8 -0.3 0.5; -0.6 0.3 0.7]
    rows = [3, 1]
    # The gradient of `sum(abs2, Q[rows, :] * factor)` in the gathered rows of
    # `X` is `2 * (X[rows, :] * factor) * factor'`, and zero in the other rows.
    function gathered_rows(x)
        X = reshape(x, :, size(factor, 1))
        result = zeros(size(X))
        result[rows, :] .= 2 * (X[rows, :] * factor) * transpose(factor)
        vec(result)
    end
    second = SecondOrder(AutoEnzyme(; mode = Enzyme.Forward), AutoEnzyme(; mode = Enzyme.Reverse))
    for bound in (false, true)
        data = (; rows, factor)
        preparation_args = bound ? (; bound = data) : data
        call_args = bound ? (;) : data
        g = prepare_ad(gathered_product, backend, q; active = :q, want = :total,
                       type_stability = :error, preparation_args...)
        @test ad_gradient(g, q; call_args...) ≈ gathered_rows(q)
        p = prepare_ad_hvp(gathered_product, second, (v,), q; active = :q, want = :total,
                           type_stability = :error, preparation_args...)
        @test only(ad_hvp(p, (v,), q; call_args...)) ≈ gathered_rows(v)
    end
end

@testset "the derivative's allocations: report, warn, refuse" begin
    args = (0.1, 0.5, 1.2, x, y)
    kernel = prepare(linear_gaussian)
    # The broadcast temporaries the primal allocates are allocated by its
    # derivative too.
    prepared = @test_logs min_level = quiet prepare_ad(kernel, backend, args...; active = :a,
                                                       type_stability = :error)
    report = ad_derivative_report(prepared, args...)
    @test report isa ADDerivativeReport
    @test report.value[1] ≈ kernel(args...)
    @test any(d -> d.func == typeof(prepared.call), report.derivatives)
    @test isempty(report.unstable)
    @test !isempty(report.allocations)
    @test all(p -> last(p).kind in (:gc_allocation, :native_allocation), report.allocations)
    @test all(p -> !last(p).throw_only, report.allocations)

    @test_logs derivative_warning("allocates:\n  - an allocation on Julia's heap") match_mode = :any prepare_ad(
        kernel, backend, args...; active = :a, ad_allocations = :warn)
    e = refusal(() -> prepare_ad(kernel, backend, args...; active = :a, ad_allocations = :error))
    @test e isa DerivativeAllocationError
    @test occursin("an allocation on Julia's heap", only(e.messages))
    @test occursin("ad_allocations = :error", sprint(showerror, e))
    # log(s) throws at a negative scale. The strict audit must keep both the
    # compiled allocation finding and the location of the failed evaluation.
    bad_scale = (0.1, 0.5, -1.2, x, y)
    failed = refusal(() -> prepare_ad(kernel, backend, bad_scale...; active = :a,
                                      ad_allocations = :error))
    @test failed isa DerivativeAllocationError
    message = sprint(showerror, failed)
    @test occursin("DomainError", message) && occursin("rk:total", message)
    @test occursin("an allocation on Julia's heap", message)
    # A setting other than `:ignore` checks the derivative at every level.
    @test_throws DerivativeAllocationError prepare_ad(kernel, backend, args...; active = :a,
        ad_allocations = :error, type_stability_level = :values)
    # The preference, scoped like `type_stability`.
    @test_throws DerivativeAllocationError ReactiveKernels._with_type_stability(
        () -> prepare_ad(kernel, backend, args...; active = :a), nothing, nothing, :error)

    # A plate cell whose derivative allocates nothing passes `:error`.
    plate_args = (0.1, 1.2, x, y)
    plate_kernel = prepare(plate_location)
    prepared = @test_logs min_level = quiet prepare_ad(plate_kernel, backend, plate_args...;
        active = :a, type_stability = :error, ad_allocations = :error)
    @test isempty(ad_derivative_report(prepared, plate_args...).allocations)

    # A custom rule's tape over a plate: native, its size known only at run time,
    # which `@allocated` does not count.
    rule_args = ([0.2, -0.3], X, yb)
    prepared = prepare_ad(prepare(expm1_rule), backend, rule_args...; active = :beta)
    report = ad_derivative_report(() -> ad_value_and_gradient!(prepared, zeros(2), rule_args...))
    @test any(p -> last(p).kind === :native_allocation && last(p).bytes === nothing,
              report.allocations)
end

# Snag `ad-derivative-re-ad950539`: Enzyme's report keeps only frames with a
# line, and the statement scopes of RK's generated code had line 0, so every
# finding there named only the generated body. Each statement now has a frame
# `rk:<value>` at line 1, and calls of one function in different statements are
# different findings.
@testset "the derivative's findings name the statement they are in" begin
    statement(frame) = ReactiveKernels._marker_label(frame)
    generated(finding) =
        any(frame -> occursin("RuntimeGeneratedFunctions", String(frame.file)), finding.frames)
    args = (0.1, 0.5, 1.2, x, y)
    prepared = @test_logs min_level = quiet prepare_ad(prepare(linear_gaussian), backend, args...;
                                                       active = :a)
    report = ad_derivative_report(prepared, args...)
    in_body = [f for (_, f) in report.allocations if generated(f)]
    @test !isempty(in_body)
    # Each names its statement, as a frame with a line.
    @test all(f -> any(frame -> statement(frame) !== nothing && frame.line == 1, f.frames), in_body)
    # The broadcast that materializes `mu` allocates in `mu`'s statement, and
    # not in one finding shared with the other statements.
    named = [only(unique(filter(!=("(other statements)"),
                                [statement(fr) for fr in f.frames if statement(fr) !== nothing])))
             for f in in_body]
    @test "mu" in named
    # One finding for each place in a statement that allocates. An array is one
    # allocation, from Julia 1.11 on two, its memory and its header.
    @test allunique([(name, f.callee, f.bytes, f.frames) for (name, f) in zip(named, in_body)])
    VERSION < v"1.11" && @test allunique(named)
    # A statement frame is not Julia's own code.
    @test !any(f -> any(frame -> statement(frame) !== nothing &&
                                 ReactiveKernels._julia_own_frame(frame), f.frames), in_body)
    # The message folds each statement into one frame.
    message = ReactiveKernels._derivative_finding_line(first(in_body))
    @test occursin(r"at macro expansion @ \.?/?rk:\w+:1", message)
    @test !occursin(r"rk:[^\n]*:0\n", message)
end

@testset "the derivative's run-time dispatch at type_stability_level = :all" begin
    args = (0.1, y)
    kernel = prepare(hidden_scale; type_stability_level = :rk)
    # `:rk` checks the primal only: the helper is a leaf, its call statically
    # dispatched.
    prepared = @test_logs min_level = quiet prepare_ad(kernel, backend, args...; active = :a,
        type_stability = :error, type_stability_level = :rk)
    report = ad_derivative_report(prepared, args...)
    @test !isempty(report.unstable)
    @test any(p -> last(p).kind in (:dynamic_dispatch, :enzyme_runtime_fallback),
              report.unstable)
    @test any(p -> any(frame -> frame.func === :hidden, last(p).frames), report.unstable)
    @test ad_gradient(prepared, args...) ≈ -2 * sum(2.0 .* 0.1 .- y) * 2.0

    # At `:all` both the primal and its derivative are reported.
    @test_logs derivative_warning("is not type stable:\n  - a call .* at run time") match_mode = :any prepare_ad(
        kernel, backend, args...; active = :a)
    # Refused with `type_stability = :error`: the primal audit refuses first, so
    # the derivative's refusal is checked on the report itself.
    e = refusal(() -> ReactiveKernels._report_derivative(
        report, typeof(prepared.call), :error, :ignore))
    @test e isa TypeInstabilityError
    @test occursin("derivative native Enzyme compiles", join(e.messages))
    @test occursin("hidden", join(e.messages))
end

@testset "every prepared operator: the derivative check runs at preparation" begin
    args = (0.1, 1.2, x, y)
    pullback = @test_logs min_level = quiet prepare_ad_pullback(plate_location, backend,
        1.0, args...; want = :total, active = :a, type_stability = :error)
    @test !isempty(ad_derivative_report(pullback, 1.0, args...).derivatives)
    # Forward over Reverse: the inner derivative is part of the outer one's code.
    second = SecondOrder(AutoEnzyme(; mode = Enzyme.Forward), backend)
    q, tangents = [0.3, -1.2, 2.0], ([1.0, 0.5, -0.25],)
    hvp = @test_logs min_level = quiet prepare_ad_hvp(quadratic, second, tangents,
        q, 1.7; want = :total, active = :q, type_stability = :error)
    report = ad_derivative_report(hvp, tangents, q, 1.7)
    @test !isempty(report.derivatives)
    @test isempty(report.unstable)
    @test only(ad_hvp(hvp, tangents, q, 1.7)) ≈ 1.7 .* only(tangents)
end

@testset "a finding in a helper called from two statements names both" begin
    statement(frame) = ReactiveKernels._marker_label(frame)
    statements(frames) = [statement(f) for f in frames
                          if statement(f) !== nothing && statement(f) != "(other statements)"]
    args = (0.3, collect(range(0.1, 1.0; length = 8)))
    kernel = prepare(two_callers)
    prepared = @test_logs min_level = quiet prepare_ad(kernel, backend, args...; active = :a)
    report = ad_derivative_report(prepared, args...)
    # The helper's allocation, in both sweeps: its frames end in the helper.
    in_helper = [f for (_, f) in report.allocations
                 if any(frame -> frame.func === :scaled_total, f.frames)]
    @test !isempty(in_helper)
    @test all(f -> isempty(statements(f.frames)), in_helper)
    message = only(refusal(() -> prepare_ad(kernel, backend, args...; active = :a,
                                            ad_allocations = :error)).messages)
    if Enzyme.has_dogfood_repair(:derivative_report_call_sites)
        for f in in_helper
            @test sort([only(statements(s.frames)) for s in f.call_sites]) == ["u", "w"]
            @test length(Enzyme.call_chains(f)) == 2
        end
        @test occursin("called from 2 sites:", message)
        @test occursin(r"- at macro expansion @ \.?/?rk:u:1", message)
        @test occursin(r"- at macro expansion @ \.?/?rk:w:1", message)
    else
        @test !occursin("called from", message)
    end
end

@testset "strict pullback whose kept port values view constant data" begin
    # The pullback stores its port values in a `Duplicated` box. The view holds
    # the constant `base`, which Enzyme gives a zero shadow there, reusing the
    # copy the previous call left in the box (its repair
    # `retained_shadow_emission`). Until its repair `static_zero_shadow_calls`
    # that reuse was a call dispatched at run time, and the strict check refused
    # the preparation (snag `rk-seeded-pullba-213e61b8`: RKPPL's shared-prefix
    # partition pullback; Enzyme snag `retained-shadow-0a3488a8`).
    static_zero_shadows = isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:static_zero_shadow_calls)
    base = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    active = [-0.7, 1.3]
    slots = Int32[0, 1, 0, 2, 0, 0]
    args = (base, active, slots)
    seed = ([0.5, -1.0, 2.0, 0.25], 1.5)
    # The pullback of `⟨seed₁, block⟩ + seed₂ * sum(abs2, block)` in the two
    # active entries, which are entries 2 and 4 of the block.
    expected = [seed[1][2] + 2 * seed[2] * active[1], seed[1][4] + 2 * seed[2] * active[2]]
    pullback = @test_logs min_level = quiet prepare_ad_pullback(overlay_ports, backend,
        seed, args...; want = (:block, :total), active = :active, type_stability_level = :rk)
    value, cotangent = ad_value_and_pullback(pullback, seed, args...)
    @test collect(value[1]) == [0.1, -0.7, 0.3, 1.3]
    @test value[2] ≈ sum(abs2, value[1])
    @test cotangent ≈ expected
    # A warm call reuses the zero shadow the first one left in the box.
    @test ad_pullback(pullback, seed, args...) ≈ expected
    @test base == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    report = ad_derivative_report(pullback, seed, args...)
    @test !isempty(report.derivatives)
    if static_zero_shadows
        @test isempty(report.unstable)
        strict = @test_logs min_level = quiet prepare_ad_pullback(overlay_ports, backend,
            seed, args...; want = (:block, :total), active = :active, type_stability = :error)
        @test ad_pullback(strict, seed, args...) ≈ expected
    else
        @test_broken isempty(report.unstable)
    end
end

# Base's strided matrix-vector product calls LinearAlgebra's `gemv!`, whose
# symmetric and Hermitian fallback dispatches at run time. For views (not for
# a `Matrix` times a `Vector`), the derivative held `runtime_generic_augfwd` and
# `runtime_generic_rev` with a boxed `Char`, and the strict check refused the
# program (snag `in-an-rkppl-dott-921fa09d`:
# a sampled matrix times a cell's sampled vector). RK makes `gemv!`'s BLAS call
# itself, in the native body and in a NonAllocatingKernel's step.
@testset "strict gradient of strided matrix-vector products" begin
    u = [sin(k) for k in 1:12]
    A, z = reshape(u[1:9], 3, 3), u[10:12]
    Az, Atz = A * z, transpose(A) * z
    S = [sin(i + 2j) for i in 1:6, j in 1:3]
    rows = S[1:2:5, :]
    # The native body and the NonAllocatingKernel.
    both(spec, args...) = (prepare(spec; want = :total),
                           prepare_nonallocating(prepare(spec; want = :total), args...))
    for kernel in both(packed_products, u)
        prepared = @test_logs min_level = quiet prepare_ad(kernel, backend, u;
            active = :u, type_stability = :error)
        @test isempty(ad_derivative_report(prepared, u).unstable)
        value, gradient = ad_value_and_gradient(prepared, u)
        @test value ≈ sum(abs2, Az) + sum(abs2, Atz)
        @test gradient ≈ [vec(2 * Az * transpose(z) + 2 * z * transpose(Atz));
                          2 * transpose(A) * Az + 2 * A * Atz]
    end
    for kernel in both(stepped_product, S, z)
        prepared = @test_logs min_level = quiet prepare_ad(kernel, backend, S, z;
            active = (:A, :z), type_stability = :error)
        @test isempty(ad_derivative_report(prepared, S, z).unstable)
        value, gradient = ad_value_and_gradient(prepared, S, z)
        @test value ≈ sum(abs2, rows * z)
        expected = zero(S)
        expected[1:2:5, :] = 2 * (rows * z) * transpose(z)
        @test gradient[1] ≈ expected
        @test gradient[2] ≈ 2 * transpose(rows) * (rows * z)
    end
end

# On Julia 1.10 Base's product of two dense matrices of element types BLAS
# does not take, such as numbers times integers, dispatches its inner call at
# run time, and the strict check refused the gradient (snag
# `reverse-gradient-eb4c27d8`: a batched plate's tile, the cells' vectors times
# a shared integer matrix). RK makes the product itself, in the native body and
# in a NonAllocatingKernel's step.
@testset "strict gradient of a matrix product with integers" begin
    rounded(n) = [Float64[(3i + 5r) % 7 - 3 for i in 1:n] for r in 1:40]
    # A shared dimension of more than one block of 36, and a cell shape of 3.
    for n in (3, 40)
        A = [(i + 2j) % 3 - 1 for i in 1:n, j in 1:n]
        θ, q = Float64[isodd(j) ? 2 : -1 for j in 1:n], rounded(n)
        kernel = prepare(integer_plate; exemplars = (q, A, θ))
        @test ReactiveKernels._runs_batched_plates(kernel)
        prepared = @test_logs min_level = quiet prepare_ad(kernel, backend, q, A, θ;
            active = :θ, type_stability = :error)
        @test isempty(ad_derivative_report(prepared, q, A, θ).unstable)
        value, gradient = ad_value_and_gradient(prepared, q, A, θ)
        # Whole numbers: no sum is rounded.
        @test value == sum(sum(A * (θ .* x)) for x in q)
        @test gradient == vec(sum(A; dims = 1)) .* sum(q)
    end
    X = [sin(i + 2j) for i in 1:5, j in 1:3]
    allocating = prepare(integer_products; want = :total)
    for A in ([1 0 2; 0 -1 1; 3 1 0], BitMatrix([1 0 1; 0 1 1; 1 1 0])),
        kernel in (allocating, prepare_nonallocating(allocating, X, A))

        left, right = X * transpose(A), transpose(A) * transpose(X)
        prepared = @test_logs min_level = quiet prepare_ad(kernel, backend, X, A;
            active = :X, type_stability = :error)
        @test isempty(ad_derivative_report(prepared, X, A).unstable)
        value, gradient = ad_value_and_gradient(prepared, X, A)
        @test value ≈ sum(abs2, left) + sum(abs2, right)
        @test gradient ≈ 2 * left * A + 2 * transpose(A * right)
    end
end

# From Julia 1.11 on Base's product of two matrices of a BLAS type keeps a call
# dispatched at run time where the types do not show that BLAS can take the
# strides, such as a view with gaps in its rows, and the strict check refused
# the gradient (snag `gradient-of-a-ti-07f13314`). A sampled matrix has no such
# call on any version.
@testset "strict gradient of a matrix product with views" begin
    rounded(n) = [Float64[(3i + 5r) % 7 - 3 for i in 1:n] for r in 1:40]
    # Whole numbers, with zeros: no sum is rounded.
    whole(m, n) = Float64[(i + 2j) % 3 - 1 for i in 1:m, j in 1:n]
    for (m, n) in ((3, 3), (8, 5))
        A, q = whole(m, n), rounded(n)
        F, u = repeat(A; inner = (2, 1)), [7.0; -3.0; vec(A); 5.0]
        # Samplers often start at zero.
        θ = Float64[j == 1 ? 0 : isodd(j) ? 2 : -1 for j in 1:n]
        slope = [sum(x -> x[j], q) for j in 1:n]
        for (spec, args, name, right) in (
                (gapped_plate, (q, F, θ), :θ, vec(sum(A; dims = 1)) .* slope),
                (gapped_plate, (q, F, θ), :F, [isodd(i) ? θ[j] * slope[j] : 0.0 for i in 1:2m, j in 1:n]),
                (sampled_plate, (q, u, m, θ), :θ, vec(sum(A; dims = 1)) .* slope),
                (sampled_plate, (q, u, m, θ), :u, [0.0; 0.0; repeat(θ .* slope; inner = m); 0.0]))
            kernel = prepare(spec; exemplars = args)
            @test ReactiveKernels._runs_batched_plates(kernel)
            prepared = @test_logs min_level = quiet prepare_ad(kernel, backend, args...;
                active = name, type_stability = :error)
            @test isempty(ad_derivative_report(prepared, args...).unstable)
            value, gradient = ad_value_and_gradient(prepared, args...)
            @test value == sum(sum(A * (θ .* x)) for x in q)
            @test gradient == right
        end
    end
    F, u = [sin(i + 2j) for i in 1:10, j in 1:4], [cos(3i) for i in 1:22]
    allocating = prepare(view_products; want = :total)
    for kernel in (allocating, prepare_nonallocating(allocating, F, u))
        prepared = @test_logs min_level = quiet prepare_ad(kernel, backend, F, u;
            active = (:F, :u), type_stability = :error)
        @test isempty(ad_derivative_report(prepared, F, u).unstable)
        value, (dF, du) = ad_value_and_gradient(prepared, F, u)
        G, R = F[1:2:end, :], reshape(u[2:21], 5, 4)
        S = R * R'
        P = G' * S'
        @test value ≈ sum(abs2, G * R') + sum(abs2, G' * R) + sum(abs2, P) + sum(abs2, G' * G)
        @test dF[1:2:end, :] ≈ 2 * (G * R') * R + 2 * R * (G' * R)' + 2 * S * P' + 4 * G * (G' * G)
        @test iszero(dF[2:2:end, :])
        dS = 2 * G * P
        @test reshape(du[2:21], 5, 4) ≈ 2 * (R * G') * G + 2 * G * (G' * R) + (dS + dS') * R
        @test du[1] == du[22] == 0
    end
end

# The loop of Julia 1.11 and later leaves out each zero of the right factor,
# and Reverse gave a gradient of 0 there without an error.
@testset "gradient of a matrix product at zeros of the right factor" begin
    A = [1 0 2; 0 -1 1; 3 1 0; 2 2 1]
    w = Float64[i - 2j for i in 1:4, j in 1:3]
    for B in (zeros(3, 3), [0.0 2.0 3.0; 4.0 0.0 6.0; -0.0 1.0 0.0])
        for (spec, left) in ((weighted_right, A), (weighted_right, isodd.(A)), (weighted_right, BitMatrix(isodd.(A))),
                             (weighted_right, Float32.(A)), (weighted_right, Float64.(A)),
                             (weighted_right_view, repeat(Float64.(A); inner = (2, 1))))
            matrix = size(left, 1) == 8 ? left[1:2:8, :] : left
            allocating = prepare(spec; exemplars = (left, B, w))
            for kernel in (allocating, prepare_nonallocating(allocating, left, B, w))
                # On Julia 1.10 the non-allocating step still runs Base's `mul!` for
                # two BLAS types that differ, with a call dispatched at run time.
                known = VERSION < v"1.11-" && left isa Matrix{Float32} && kernel !== allocating
                level = known ? Base.CoreLogging.Error : quiet
                prepared = @test_logs min_level = level prepare_ad(kernel, backend, left, B, w;
                    active = :B, type_stability = known ? :warn : :error)
                @test isempty(ad_derivative_report(prepared, left, B, w).unstable) broken = known
                value, gradient = ad_value_and_gradient(prepared, left, B, w)
                @test value == sum(w .* (matrix * B))
                @test gradient == transpose(matrix) * w
            end
        end
    end
    # A left factor that is not strided: RK's own loop has no such skip.
    F, r, B = [1.0 5.0 2.0; 3.0 -1.0 4.0; 2.0 2.0 7.0], [3, 1], [0.0 2.0; 4.0 0.0; 1.0 3.0]
    allocating = prepare(picked_rows; exemplars = (F, r, B))
    for kernel in (allocating, prepare_nonallocating(allocating, F, r, B))
        prepared = prepare_ad(kernel, backend, F, r, B; active = :B, type_stability = :error)
        value, gradient = ad_value_and_gradient(prepared, F, r, B)
        @test value == sum(F[r, :] * B)
        @test gradient == repeat(vec(sum(F[r, :]; dims = 1)), 1, 2)
    end
end

end # HOOK

end # module
