# Transpile reports: surface/AST + data in, markdown out.
#
# Machine-generated Layer 3 → Layer 4 evidence for BRM→RK transpilation.
# Two input modes:
#   --surface model.jl --data data.jl   hand-written/demo path: model.jl holds
#                                       the `@rkppl begin ... end` block (or a
#                                       bare `begin ... end` block), data.jl
#                                       defines `DATA` (NamedTuple or Dict of
#                                       the values `bind_data` takes).
#   --artifact model.jls                BRM path: `Serialization.serialize`d
#                                       `(; ast::Expr, data, meta)` as emitted
#                                       by the BRM RK backend (`_rk_emit_ast`
#                                       plus the raw columns). `meta` is any
#                                       NamedTuple/Dict (shown verbatim).
# Output: markdown to `--out PATH` or stdout.
#
# Every report runs the REAL pipeline (`lower_rkppl` → `bind_data` →
# `build_kernel` → `prepare_query` → call) and states the posterior value at
# the probe point. A gradient cross-check (AD vs central differences) runs
# only when `transpile_report` gets a `backend` (the CLI env has no AD
# backend; the test env passes Enzyme).

using ReactiveKernelsPPL
using Serialization

const _REPORT_VERSION = 1

# ---------------------------------------------------------------- data input

# Only the keys and the container are normalized here. Values reach
# `bind_data` unchanged: it owns what a data value may be (`ColumnData`:
# numbers and arrays of any shape) and refuses anything else, so the report
# binds exactly what the pipeline binds.
function _norm_cols(data)
    if data isa NamedTuple
        return Dict{Symbol,Any}(pairs(data))
    elseif data isa AbstractDict
        return Dict{Symbol,Any}(_norm_key(k) => v for (k, v) in data)
    end
    throw(ArgumentError(
        "report data must be a NamedTuple or Dict of columns, got $(typeof(data))"))
end

_norm_key(k::Symbol) = k
_norm_key(k::AbstractString) = Symbol(k)
_norm_key(k) = throw(ArgumentError("report data keys must be Symbols, got $(repr(k))"))

# ------------------------------------------------------------- AST fidelity

_strip_lines(x) = x
_strip_lines(s::Symbol) = s
function _strip_lines(ex::Expr)
    return Expr(ex.head, (a isa LineNumberNode ? nothing : _strip_lines(a)
        for a in ex.args if !(a isa LineNumberNode))...)
end

function _assert_same_shape(parsed::Expr, given::Expr, what::String)
    _strip_lines(parsed) == _strip_lines(given) && return nothing
    throw(ArgumentError("$what does not match the input AST " *
                        "(modulo line numbers) — refusing to report a " *
                        "Layer 3 the pipeline did not run"))
end

"""Extract the `begin ... end` block from surface text (`@rkppl ...` or bare)."""
function _surface_block(text::AbstractString)
    ex = Meta.parseall(text)
    # A file parses to `:toplevel` (line nodes included); unwrap the
    # single form it holds.
    if Meta.isexpr(ex, :toplevel)
        forms = [a for a in ex.args if a isa Expr]
        length(forms) == 1 || throw(ArgumentError(
            "surface text must hold exactly one form, got $(length(forms))"))
        ex = forms[1]
    end
    Meta.isexpr(ex, :macrocall) && ex.args[1] === Symbol("@rkppl") || return _as_block(ex)
    length(ex.args) >= 3 || throw(ArgumentError(
        "surface text is an @rkppl call without a block"))
    return _as_block(ex.args[3])
end

_as_block(ex::Expr) = ex.head === :block ? ex :
    throw(ArgumentError("surface text must be a `begin ... end` block, " *
                        "got `$(ex.head)`"))
_as_block(x) = throw(ArgumentError(
    "surface text must be a `begin ... end` block, got $(typeof(x))"))

_render_ast(ast::Expr) = "@rkppl " * sprint(Base.show_unquoted, ast)

# ------------------------------------------------------------ plan summary

_show_cols(cols) = "[" * join(string.(cols), ", ") * "]"
_show_vals(vals) = "[" * join(repr.(vals), ", ") * "]"
_show_subset(s::Colon) = ":"
_show_subset(s::UnitRange) = string(s)
_show_subset(s::Vector) = "[" * join(string.(s), ", ") * "]"
_show_subset(s::Tuple) = "(" * join(repr.(s), ", ") * ")"
_show_expr(e::Expr) = sprint(Base.show_unquoted, e)
_show_expr(e) = repr(e)

function _show_plan(plan::StructuralPlan)
    rs = ["($(r.family) $(r.link), response $(r.response), " *
          "predictor $(r.predictor), scale $(_show_scale(r.scale)), " *
          "weights $(r.weights === nothing ? "nothing" : string(r.weights)), " *
          "evidence ($(r.evidence.kind), $(_show_ev(r.evidence.lower)), " *
          "$(_show_ev(r.evidence.upper))), " *
          "range $(r.range === nothing ? "eachindex" : string(r.range)))" for r in plan.responses]
    ps = ["($(p.name), $(p.link), terms [$([string(t.kind) * " " *
          _show_cols(t.columns) for t in p.terms] |> x -> join(x, ", "))])"
        for p in plan.predictors]
    prs = ["($(p.predictor), $(p.addressee), $(p.location), $(p.scale))"
        for p in plan.population_priors]
    smps = ["($(p.name), $(p.family), $(_show_args(p.args)))" for p in plan.parameters]
    as = ["($(a.name) = $(_show_expr(a.expr)))" for a in plan.assignments]
    ds = ["($(d.name) = $(_show_expr(d.expr)))" for d in plan.derived]
    ms = ["($(m.predictor), $(m.column), values $(_show_vals(m.values)), " *
          "source $(m.source), subset $(_show_subset(m.subset)))"
        for m in plan.levelmaps]
    return join([
        "n_obs = $(plan.n_obs)",
        "responses   = [$(join(rs, ", "))]",
        "predictors  = [$(join(ps, ", "))]",
        "priors      = [$(join(prs, ", "))]",
        "parameters  = [$(join(smps, ", "))]",
        "assignments = [$(join(as, ", "))]",
        "derived     = [$(join(ds, ", "))]",
        "levelmaps   = [$(join(ms, ", "))]",
        "roles       = $(plan.roles)",
    ], "\n")
end

_show_scale(s::Nothing) = "nothing"
_show_scale(s::Real) = repr(s)
_show_scale(s::Symbol) = ":$s"
_show_scale(s::ScalePredictorRef) = "ScalePredictorRef(:$(s.predictor), $(s.link))"
_show_ev(::Nothing) = "nothing"
_show_ev(x) = repr(x)
_show_args(nt::NamedTuple) = "(" * join(["$k=$(repr(v))" for (k, v) in pairs(nt)], ", ") * ")"

# --------------------------------------------------------------- pipeline

function _report_findiff(f, u)
    h = cbrt(eps(Float64))
    g = similar(u, Float64)
    for i in eachindex(u)
        up, dn = copy(u), copy(u)
        up[i] += h
        dn[i] -= h
        g[i] = (f(up) - f(dn)) / (2h)
    end
    return g
end

# Bound-prepare split for multi-probe drivers: lowering/binding/building
# happen once, then each probe runs value + gradient through the same query.
# `_run_pipeline` below keeps its exact behavior on top of these two.
function _prepare_bound_report(bound)
    built = build_kernel(bound)
    kern = prepare_query(built, bound, :sampler)
    return (; bound, built, kern, n = built.layout.total)
end

function _run_report_probe(prep, u_probe; backend = nothing)
    u = u_probe === nothing ? zeros(Float64, prep.n) : Vector{Float64}(u_probe)
    length(u) == prep.n || throw(ArgumentError(
        "probe point has length $(length(u)), layout needs $(prep.n)"))
    val = Base.invokelatest(prep.kern, u)
    grad_line, grad_ok, grad_maxdiff = if backend === nothing
        "gradient cross-check: not run (no AD backend in this environment)",
        nothing, nothing
    else
        q = prepare_sampler(prep.built, prep.bound, u; backend = backend)
        v2, g = sampler_value_and_gradient!(q, similar(u), u)
        ref = _report_findiff(w -> Base.invokelatest(prep.kern, w), u)
        ok = all(isfinite, g) && isapprox(g, ref; rtol = 1e-5, atol = 1e-7)
        err = maximum(abs.(g .- ref))
        "gradient cross-check: AD vs central differences, max|Δ| = $err " *
            (ok ? "PASS" : "FAIL"), ok, err
    end
    return (; u, val, grad_line, grad_ok, grad_maxdiff)
end

# Lower with the data values, as every `@rkppl` entry point does: a number
# lowers as a model-level value and a value holding one array per index is
# seen at lowering. Lowering from the names alone refuses both.
_bind_surface(ast::Expr, cols::AbstractDict{Symbol}) =
    bind_data(lower_rkppl(ast, cols; conditioned = keys(cols)), cols)

function _run_pipeline(ast::Expr, cols::AbstractDict{Symbol}, u_probe;
        backend = nothing)
    bound = _bind_surface(ast, cols)
    prep = _prepare_bound_report(bound)
    pr = _run_report_probe(prep, u_probe; backend = backend)
    kex = kernel_expr(bound, prep.built.layout)
    return (; plan = bound, kernel = kex, u = pr.u, val = pr.val,
        grad_line = pr.grad_line, grad_ok = pr.grad_ok,
        grad_maxdiff = pr.grad_maxdiff)
end

# ----------------------------------------------------------------- report

_show_meta(meta::NamedTuple) = join(["$k = $(repr(v))" for (k, v) in pairs(meta)], "\n")
_show_meta(meta::AbstractDict) =
    join(["$k = $(repr(v))" for (k, v) in sort!(collect(meta); by = first)], "\n")
_show_meta(meta) = repr(meta)

"""
    transpile_report(surface, data; meta, u, backend) -> String

Run the full thin-layer pipeline on surface text (or an `Expr` AST) plus
data columns and render the markdown Layer 3 → Layer 4 report. `meta`
labels the run; `u` overrides the default zero probe point; `backend`
(any `DifferentiationInterface` AD type) enables the gradient cross-check.
"""
function transpile_report end

function transpile_report(surface::AbstractString, data;
        meta = (; source = "surface text"), u = nothing, backend = nothing)
    ast = _surface_block(surface)
    # The report prints the input text verbatim, so fidelity is by
    # construction; still confirm the text parses to one block (done above).
    return _report(ast, _norm_cols(data), string(strip(surface)), meta, u, backend,
        "parsed surface block lowered directly (no separate AST input)")
end

function transpile_report(ast::Expr, data;
        meta = (; source = "emitter AST"), u = nothing, backend = nothing)
    layer3 = _render_ast(ast)
    # The printed Layer 3 must re-parse to the AST the pipeline ran.
    _assert_same_shape(_surface_block(layer3), ast, "rendered Layer 3")
    return _report(ast, _norm_cols(data), layer3, meta, u, backend,
        "rendered Layer 3 re-parses to the input AST (modulo line numbers)")
end

function _report(ast, cols, layer3, meta, u, backend, fidelity)
    return _report_and_out(ast, cols, layer3, meta, u, backend, fidelity).md
end

# Same render, plus the pipeline outputs for batch drivers (`sweep_appends`)
# that need the posterior value and gradient verdict without a second run.
function _report_and_out(ast, cols, layer3, meta, u, backend, fidelity)
    out = _run_pipeline(ast, cols, u; backend = backend)
    val_note = isfinite(out.val) ? "finite" : "NON-FINITE"
    md = join([
        "# Transpile report",
        "",
        _show_meta(meta),
        "report_version = $(_REPORT_VERSION)",
        "",
        "## Layer 3 — `@rkppl` surface",
        "",
        "```julia",
        layer3,
        "```",
        "",
        "Fidelity: $fidelity.",
        "",
        "## Boundary — `lower_rkppl` → `bind_data`",
        "",
        "```",
        _show_plan(out.plan),
        "```",
        "",
        "## Layer 4 — emitted RK kernel (verbatim)",
        "",
        "```julia",
        sprint(Base.show_unquoted, out.kernel),
        "```",
        "",
        "## Verification",
        "",
        "- probe point: `u = $(repr(out.u))`",
        "- `posterior(u) = $(repr(out.val))` ($val_note)",
        "- $(out.grad_line)",
        "",
    ], "\n")
    return (; md, out)
end

# ------------------------------------------------------- v2 artifacts
#
# v2 shape (BRM-emitted, closeout pair): `(; case_id, ast, defs, plan, meta)`
# where `ast`/`defs` are the `_RKEmittedProgram` main block + submodel defs,
# `plan` is the BRM structural/kernel plan (data == `plan.columns`), and
# `meta` is a NamedTuple `(; case_id, provenance, brm_pin, ...)`.
# Binding a v2 plan MUST go through the BRM translate entry point below:
# production applies BRM-side patches between lowering and binding, so the
# bare `lower_rkppl` → `bind_data` route diverges on mi / ordinal-extras /
# kernel-dims models. The translate seam resolves the BRM function from the
# loaded modules (fusion worker env) and fails closed without it.

const _BRM_UUID = Base.UUID("cdd3e328-398d-47a6-a87b-6047aaf4b4bc")
const _REPORT_ARTIFACT_VERSION = 2

function _is_v2_artifact(x)
    x isa NamedTuple || return false
    ks = keys(x)
    return :case_id in ks && :defs in ks && :plan in ks && :ast in ks
end

function _validate_v2(artifact, what::String)
    artifact isa NamedTuple ||
        throw(ArgumentError("$what must be a NamedTuple `(; case_id, ast, " *
                            "defs, plan, meta)`, got $(typeof(artifact))"))
    for k in (:case_id, :ast, :defs, :plan, :meta)
        k in keys(artifact) || throw(ArgumentError(
            "$what is missing `$k` (v2 shape `(; case_id, ast, defs, plan, meta)`"))
    end
    artifact.case_id isa AbstractString ||
        throw(ArgumentError("$what field `case_id` must be a String, " *
                            "got $(typeof(artifact.case_id))"))
    artifact.ast isa Expr ||
        throw(ArgumentError("$what field `ast` must be an Expr, " *
                            "got $(typeof(artifact.ast))"))
    artifact.defs isa AbstractVector &&
        all(x -> x isa Expr, artifact.defs) ||
        throw(ArgumentError("$what field `defs` must be a Vector{Expr}, " *
                            "got $(typeof(artifact.defs))"))
    return artifact
end

function _v2_brm_translate()
    mod = get(Base.loaded_modules,
        Base.PkgId(_BRM_UUID, "BayesianRegressionModels"), nothing)
    mod === nothing && throw(ArgumentError(
        "v2 artifact needs BayesianRegressionModels loaded (run in the BRM " *
        "test env or the fusion worker env with BRM + ReactiveKernelsPPL dev'd)"))
    # isdefined, not hasproperty: the latter is false for non-exported
    # names, and the worker entry point must resolve either way (twin
    # recommendation on SB-numbers brief 66anzj; BRM now exports it too).
    isdefined(mod, :rk_translate_artifact) || throw(ArgumentError(
        "loaded BayesianRegressionModels has no rk_translate_artifact " *
        "(BRM pin predates the fusion worker API)"))
    return getproperty(mod, :rk_translate_artifact)
end

function _validate_report_probes(u_probes, what::String)
    u_probes === nothing && return [nothing]
    u_probes isa AbstractVector && !isempty(u_probes) ||
        throw(ArgumentError("$what u_probes must be a non-empty vector " *
                            "(or nothing for the origin probe)"))
    out = Union{Nothing,Vector{Float64}}[]
    for (i, up) in enumerate(u_probes)
        if up === nothing
            push!(out, nothing)
        elseif up isa AbstractVector && all(x -> x isa Real, up)
            uf = Float64.(up)
            all(isfinite, uf) ||
                throw(ArgumentError("$what probe $i must be finite"))
            push!(out, uf)
        else
            throw(ArgumentError("$what probe $i must be a vector of " *
                                "numbers (or nothing), got $(repr(up))"))
        end
    end
    return out
end

# Multi-probe section builders (shared by the v2 entry and multi-probe
# drivers). `_report_and_out` above keeps its exact single-probe render;
# these compose the same `_show_plan` / kernel sprint core underneath.
_layer3_block(layer3, fidelity) = [
    "## Layer 3 — `@rkppl` surface",
    "",
    "```julia",
    layer3,
    "```",
    "",
    "Fidelity: $fidelity.",
    "",
]

function _boundary_block(plan; title = "## Boundary — `lower_rkppl` → `bind_data`")
    return [
        title,
        "",
        "```",
        _show_plan(plan),
        "```",
        "",
    ]
end

_layer4_block(kernel) = [
    "## Layer 4 — emitted RK kernel (verbatim)",
    "",
    "```julia",
    sprint(Base.show_unquoted, kernel),
    "```",
    "",
]

function _verification_multi_block(probes)
    lines = ["## Verification", "", "- probes: $(length(probes))"]
    for (i, pr) in enumerate(probes)
        val_note = isfinite(pr.val) ? "finite" : "NON-FINITE"
        push!(lines, "- probe $i: `u = $(repr(pr.u))`")
        push!(lines, "- probe $i: `posterior(u) = $(repr(pr.val))` ($val_note)")
        push!(lines, "- probe $i: $(pr.grad_line)")
    end
    push!(lines, "")
    return lines
end

function _render_v2_layer3(defs, ast)
    main3 = _render_ast(ast)
    _assert_same_shape(_surface_block(main3), ast,
        "rendered v2 Layer 3 main")
    isempty(defs) && return main3, "rendered Layer 3 main re-parses to " *
        "the v2 input AST (modulo line numbers); no submodel defs"
    rendered = ["# submodel defs (v2, $(length(defs)) defs, shown verbatim)";
        [sprint(Base.show_unquoted, d) for d in defs]; ""; main3]
    return join(rendered, "\n"), "rendered Layer 3 main re-parses to the " *
        "v2 input AST (modulo line numbers); defs shown verbatim as emitted"
end

"""
    transpile_report_v2(artifact; u_probes=nothing, backend=nothing, meta_extra=nothing)

Render the machine Layer-3/Boundary/Layer-4/Verification sections for a v2
(BRM-emitted) artifact `(; case_id, ast, defs, plan, meta)`. Binding goes
through `BayesianRegressionModels.rk_translate_artifact` (resolved from the
loaded modules — fails closed without BRM), never the bare lower→bind route.
`u_probes` is a vector of probe points (`nothing` entries mean the origin);
`nothing` means a single origin probe. Returns
`(; md, probes, case_id)` where `probes` carries `(; u, val, grad_ok,
grad_maxdiff)` per probe for numbers files.
"""
function transpile_report_v2(artifact; u_probes = nothing, backend = nothing,
        meta_extra = nothing)
    _validate_v2(artifact, "v2 artifact")
    translate = _v2_brm_translate()
    bound = Base.invokelatest(translate, artifact)
    probes_in = _validate_report_probes(u_probes, "v2 artifact")
    prep = _prepare_bound_report(bound)
    prs = [_run_report_probe(prep, up; backend = backend) for up in probes_in]
    layer3, fidelity = _render_v2_layer3(artifact.defs, artifact.ast)
    meta = meta_extra === nothing ? artifact.meta :
        merge(_meta_nt(artifact.meta), meta_extra)
    md = join([
        "# Transpile report (v2 artifact)",
        "",
        _show_meta(meta),
        "report_version = $(_REPORT_VERSION)",
        "artifact_version = $(_REPORT_ARTIFACT_VERSION)",
        "",
        _layer3_block(layer3, fidelity)...,
        _boundary_block(bound;
            title = "## Boundary — `rk_translate_artifact` " *
                "(lower + BRM patches + bind)")...,
        _layer4_block(kernel_expr(bound, prep.built.layout))...,
        _verification_multi_block(prs)...,
    ], "\n")
    probes = [(; u = pr.u, val = pr.val, grad_ok = pr.grad_ok,
        grad_maxdiff = pr.grad_maxdiff) for pr in prs]
    return (; md, probes, case_id = String(artifact.case_id))
end

# ------------------------------------------------------------------- CLI

function load_artifact(path::AbstractString)
    payload = Serialization.deserialize(path)
    _is_v2_artifact(payload) &&
        return _validate_v2(payload, "artifact $path")
    keys_of(p) = p isa NamedTuple ? keys(p) : p isa AbstractDict ? keys(p) : ()
    get_of(p, k, d) = p isa NamedTuple ? get(p, k, d) :
        p isa AbstractDict ? get(p, k, d) : d
    ks = keys_of(payload)
    if !(:ast in ks && :data in ks)
        throw(ArgumentError("artifact $path must serialize `(; ast::Expr, data, meta)` " *
                            "or the v2 `(; case_id, ast, defs, plan, meta)`, got keys $ks"))
    end
    ast = get_of(payload, :ast, nothing)
    ast isa Expr || throw(ArgumentError(
        "artifact $path field `ast` must be an Expr, got $(typeof(ast))"))
    return (; ast, data = get_of(payload, :data, nothing),
        meta = get_of(payload, :meta, (; source = "artifact $path")))
end

function load_surface_files(model_path::AbstractString, data_path::AbstractString)
    surface = read(model_path, String)
    mod = Module(:ReportData)
    Base.include(mod, data_path)
    # The include defines `DATA` in a world newer than this call's. From
    # Julia 1.12 a global is visible only in worlds from its definition on,
    # so this call's own world sees no `DATA`: read it in the latest world.
    Base.invokelatest(isdefined, mod, :DATA) || throw(ArgumentError(
        "data file $data_path must define `DATA`"))
    return (; surface, data = Base.invokelatest(getglobal, mod, :DATA))
end

function _parse_u(s::AbstractString)
    return Float64[parse(Float64, strip(x)) for x in split(s, ",")]
end

function main(argv::Vector{String} = ARGS)
    artifact = nothing
    surface_path = nothing
    data_path = nothing
    out_path = nothing
    u = nothing
    model = nothing
    i = 1
    while i <= length(argv)
        flag = argv[i]
        _need() = i + 1 <= length(argv) ||
            throw(ArgumentError("flag $flag needs a value"))
        if flag == "--artifact"
            _need(); i += 1; artifact = argv[i]
        elseif flag == "--surface"
            _need(); i += 1; surface_path = argv[i]
        elseif flag == "--data"
            _need(); i += 1; data_path = argv[i]
        elseif flag == "--out"
            _need(); i += 1; out_path = argv[i]
        elseif flag == "--u"
            _need(); i += 1; u = _parse_u(argv[i])
        elseif flag == "--model"
            _need(); i += 1; model = argv[i]
        else
            throw(ArgumentError("unknown flag $flag (want --artifact | " *
                                "--surface/--data, [--out], [--u], [--model])"))
        end
        i += 1
    end
    if artifact !== nothing
        (surface_path === nothing && data_path === nothing) ||
            throw(ArgumentError("pass either --artifact or --surface/--data, not both"))
        art = load_artifact(artifact)
        if _is_v2_artifact(art)
            extra = model === nothing ? nothing : (; model)
            uprobes = u === nothing ? nothing : [u]
            md = transpile_report_v2(art; u_probes = uprobes, meta_extra = extra).md
        else
            meta = model === nothing ? art.meta : merge((; model), _meta_nt(art.meta))
            md = transpile_report(art.ast, art.data; meta = meta, u = u)
        end
    else
        (surface_path !== nothing && data_path !== nothing) ||
            throw(ArgumentError("surface mode needs --surface MODEL.jl --data DATA.jl"))
        sf = load_surface_files(surface_path, data_path)
        meta = (; source = "surface $(basename(surface_path))",
            model = model === nothing ? basename(surface_path) : model)
        md = transpile_report(sf.surface, sf.data; meta = meta, u = u)
    end
    if out_path === nothing
        print(md)
    else
        write(out_path, md)
    end
    return 0
end

_meta_nt(m::NamedTuple) = m
_meta_nt(m::AbstractDict) = NamedTuple{Tuple(Symbol.(keys(m)))}(Tuple(values(m)))
_meta_nt(m) = (; source = repr(m))

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main(copy(ARGS)))
end
