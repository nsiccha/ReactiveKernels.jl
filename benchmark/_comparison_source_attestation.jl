module ComparisonSourceAttestation

import SHA

export comparator_source_matches_current_delta, COMPARATOR_SOURCE_CURRENT_DELTA
export eight_schools_model_source_matches_recorded_current
export eight_schools_model_source_preserves_published_authority
export EIGHT_SCHOOLS_MODEL_SOURCE_CURRENT_DELTA
export historical_source_pin_errors, recorded_current_source_pin_errors
export mnist_model_source_preserves_published_authority
export mnist_model_source_matches_recorded_current
export MNIST_COMPARATOR_SOURCE_CURRENT_DELTA, MNIST_MODEL_SOURCE_CURRENT_DELTA
export sum_to_zero_model_source_preserves_published_authority
export SUM_TO_ZERO_MODEL_SOURCE_CURRENT_DELTA

const COMPARATOR_SOURCE_CURRENT_DELTA =
    "long-form native/bound/nonallocating matrix around byte-preserved Turing/manual baselines plus terminal definition-only guard"
const _SCALE_RECIPE_DELTA =
    "The forward scale transform precedes the inverse. The inverse and joint parameter producer use explicit @recipe declarations."
const EIGHT_SCHOOLS_MODEL_SOURCE_CURRENT_DELTA =
    "The centered hierarchy and public boundaries are preserved. A single-output Jacobian recipe enables nonallocating configurations. Automatic tuple-unpack edges replace the hand-written unpack. The centered half-Cauchy uses Stan's lower-bound kernel (bare Cauchy, no proper-half normalization). " * _SCALE_RECIPE_DELTA
const MNIST_COMPARATOR_SOURCE_CURRENT_DELTA =
    "additive two-model native/bound/nonallocating matrix; published Turing/manual AD baselines unchanged; documentation markers plus terminal definition-only include guard"
const MNIST_MODEL_SOURCE_CURRENT_DELTA =
    "The optimized model uses the same each-column plate with the reference-coded categorical object. Both models declare the W, b and unconstrained producers with @recipe, and W as an AbstractMatrix, since the packed producer hands on a reshaped view."
const SUM_TO_ZERO_MODEL_SOURCE_CURRENT_DELTA =
    "The model uses scalar-indexed packed extraction, the model_only evaluator/init path and automatic tuple-unpack edges. " * _SCALE_RECIPE_DELTA
const EIGHT_SCHOOLS_RECORDED_TO_CURRENT_MODEL_SOURCE_DELTA =
    "The model uses artifact-backed real data, scalar-indexed packed extraction, the model_only evaluator/init path, automatic tuple-unpack edges and Stan's lower-bound half-Cauchy kernel (bare Cauchy, no proper-half normalization). " * _SCALE_RECIPE_DELTA
const _DOCS_BASELINE_MARKERS = (
    "# DOCS-BASELINE-BEGIN: turing",
    "# DOCS-BASELINE-END: turing",
    "# DOCS-BASELINE-BEGIN: manual",
    "# DOCS-BASELINE-END: manual",
)
const _MNIST_DOCS_BASELINE_MARKERS = (
    "# DOCS-BASELINE-BEGIN: turing",
    "# DOCS-BASELINE-END: turing",
    "# DOCS-BASELINE-BEGIN: turing-optimized",
    "# DOCS-BASELINE-END: turing-optimized",
    "# DOCS-BASELINE-BEGIN: manual",
    "# DOCS-BASELINE-END: manual",
)

_normalized_text(text) =
    replace(String(text), "\r\n" => "\n", "\r" => "\n")

_normalized_sha256(text) = bytes2hex(SHA.sha256(_normalized_text(text)))

function _git_revision_blob(root, commit, path)
    object = string(commit, ":", path)
    try
        readchomp(`git -C $root rev-parse $object`)
    catch
        ""
    end
end

function _git_blob_text(root, blob)
    try
        read(`git -C $root cat-file blob $blob`, String)
    catch
        ""
    end
end

function historical_source_pin_errors(root, pin; label = "source",
        commit = get(pin, "commit", ""))
    errors = String[]
    require(condition, message) = condition || push!(errors, message)
    path = String(get(pin, "path", ""))
    commit = String(commit)
    published_blob = String(get(pin, "git_blob", ""))
    published_digest = String(get(pin, "text_sha256", ""))
    require(!isempty(path), "$label published path missing")
    require(occursin(r"^[0-9a-f]{40}$", commit),
            "$label published commit missing")
    require(occursin(r"^[0-9a-f]{40}$", published_blob),
            "$label published blob missing")
    require(occursin(r"^[0-9a-f]{64}$", published_digest),
            "$label published text digest missing")
    (isempty(path) || !occursin(r"^[0-9a-f]{40}$", commit)) && return errors

    git_blob = _git_revision_blob(root, commit, path)
    require(!isempty(git_blob), "$label published source commit is unavailable")
    isempty(git_blob) && return errors
    require(git_blob == published_blob, "$label published Git blob mismatch")
    git_blob == published_blob || return errors
    text = _git_blob_text(root, git_blob)
    require(_normalized_sha256(text) == published_digest,
            "$label published text digest mismatch")
    errors
end

function recorded_current_source_pin_errors(root, current; label = "source")
    errors = String[]
    require(condition, message) = condition || push!(errors, message)
    blob = String(get(current, "git_blob", ""))
    digest = String(get(current, "text_sha256", ""))
    require(occursin(r"^[0-9a-f]{40}$", blob),
            "$label recorded current blob missing")
    require(occursin(r"^[0-9a-f]{64}$", digest),
            "$label recorded current text digest missing")
    occursin(r"^[0-9a-f]{40}$", blob) || return errors
    text = _git_blob_text(root, blob)
    require(!isempty(text), "$label recorded current source blob is unavailable")
    isempty(text) && return errors
    require(_normalized_sha256(text) == digest,
            "$label recorded current text digest mismatch")
    errors
end

function _replace_once(text, replacement, original)
    length(findall(replacement, text)) == 1 || return nothing
    replace(text, replacement => original; count = 1)
end

function _replace_exactly(text, replacement, original, expected_count)
    length(findall(replacement, text)) == expected_count || return nothing
    replace(text, replacement => original; count = expected_count)
end

const _EIGHT_SCHOOLS_ARTIFACT_DATA =
    "using ..ReactiveKernelsPPLExamples: _evaluate_ppl_source, _posteriordb_data\n\nexport EIGHT_SCHOOLS_Y, EIGHT_SCHOOLS_SIGMA\nexport build_eight_schools_graph, demo\nexport EIGHT_SCHOOLS_SOURCE, evaluate_eight_schools_source\n\n# Real data from posteriordb `eight_schools-eight_schools_centered`, loaded from the\n# bundled artifact via PosteriorDB.jl (no hand-inlined arrays).\nlet d = _posteriordb_data(\"eight_schools-eight_schools_centered\")\n    global const NSCHOOLS = Int(d[\"J\"])\n    global const EIGHT_SCHOOLS_Y = Float64.(d[\"y\"])\n    global const EIGHT_SCHOOLS_SIGMA = Float64.(d[\"sigma\"])\nend\n"
const _EIGHT_SCHOOLS_PUBLISHED_DATA =
    "using ..ReactiveKernelsPPLExamples: _evaluate_ppl_source\n\nexport EIGHT_SCHOOLS_Y, EIGHT_SCHOOLS_SIGMA\nexport build_eight_schools_graph, demo\nexport EIGHT_SCHOOLS_SOURCE, evaluate_eight_schools_source\n\nconst NSCHOOLS = 8\n\nconst EIGHT_SCHOOLS_Y = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0]\nconst EIGHT_SCHOOLS_SIGMA = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]\n"

function _single_marked_body(text, name)
    begin_marker = "# DOCS-BASELINE-BEGIN: $name\n"
    end_marker = "# DOCS-BASELINE-END: $name\n"
    length(findall(begin_marker, text)) == 1 || return nothing
    length(findall(end_marker, text)) == 1 || return nothing
    after_begin = split(text, begin_marker; limit = 2)[2]
    split(after_begin, end_marker; limit = 2)[1]
end

function _single_delimited_section(text, begin_marker, end_marker)
    length(findall(begin_marker, text)) == 1 || return nothing
    after_begin = split(text, begin_marker; limit = 2)[2]
    isempty(findall(end_marker, after_begin)) && return nothing
    begin_marker * split(after_begin, end_marker; limit = 2)[1] * end_marker
end

function _single_raw_body(text, begin_marker)
    length(findall(begin_marker, text)) == 1 || return nothing
    after_begin = split(text, begin_marker; limit = 2)[2]
    end_marker = "\n\"\"\""
    isempty(findall(end_marker, after_begin)) && return nothing
    split(after_begin, end_marker; limit = 2)[1]
end

# Reconstruct only the specific pre-0.1.674 producer spellings. The rest of
# each statement, including the joint producer's RHS, must still match.
const _SCALE_PRODUCERS = (
    ("    τ::Float64 = exp(log_τ)\n    @recipe log_τ::Float64 = log(τ)\n",
     "    log_τ::Float64 = log(τ)\n    τ::Float64 = exp(log_τ)\n"),
    ("    @recipe (parameters, log_jacobian::Float64) =",
     "    (parameters, log_jacobian::Float64) ="),
)

function eight_schools_model_source_preserves_published_authority(current, published)
    current = _normalized_text(current)
    published = _normalized_text(published)
    replacements = (
        _SCALE_PRODUCERS...,
        (
            _EIGHT_SCHOOLS_ARTIFACT_DATA,
            _EIGHT_SCHOOLS_PUBLISHED_DATA,
        ),
        (
            "    # The Jacobian is also available alone. That single-output path lets scalar\n" *
            "    # packed-density queries use the public nonallocating preparation pass,\n" *
            "    # whose recipes are deliberately single-output. Asking for BOTH parameters\n" *
            "    # and the Jacobian can still select the joint producer below.\n" *
            "    log_jacobian::Float64 = log_τ\n\n",
            "",
        ),
        (
            "    # first for a constrain-only query and the joint producer when both outputs\n" *
            "    # are requested together.\n",
            "    # first for a constrain-only query and the second whenever the Jacobian —\n" *
            "    # hence the unconstrained posterior — is wanted.\n",
        ),
        (
            "function evaluate_eight_schools_source(; model_only::Bool = false)",
            "function evaluate_eight_schools_source()",
        ),
        (
            "    ), model_only)\n",
            "    ))\n",
        ),
        (
            "    _EIGHT_SCHOOLS_GRAPH_TEMPLATE[] = evaluate_eight_schools_source(; model_only = true).model\n",
            "    _EIGHT_SCHOOLS_GRAPH_TEMPLATE[] = evaluate_eight_schools_source().model\n",
        ),
        # The centered half-Cauchy spelling follows Stan's lower-bound
        # kernel (bare Cauchy, no proper-half `+log(2)`); the constraint
        # and Jacobian are unchanged, so the measured benchmark is the
        # same program up to an additive constant.
        (
            "    # Log prior: μ ~ Normal(0, 5), τ constrained positive with Stan's\n" *
            "    # lower-bound kernel (bare Cauchy, no proper-half `+log(2)`), and\n" *
            "    # θⱼ ~ Normal(μ, τ). The scale keeps its fixed 5. Supplying both τ and\n" *
            "    # log_τ to each effects Normal makes both graph values authoritative HAVE\n" *
            "    # inputs: neither is recomputed or checked.\n" *
            "    μ_prior::Float64 = normal(0.0, 5.0).logpdf(μ)\n" *
            "    τ_prior::Float64 = cauchy(0.0, 5.0).logpdf(τ)\n",
            "    # Log prior: μ ~ Normal(0, 5), τ ~ HalfCauchy(0, 5),\n" *
            "    # and θⱼ ~ Normal(μ, τ). The half-Cauchy keeps its fixed scale 5. Supplying\n" *
            "    # both τ and log_τ to each effects Normal makes both graph values\n" *
            "    # authoritative HAVE inputs: neither is recomputed or checked.\n" *
            "    μ_prior::Float64 = normal(0.0, 5.0).logpdf(μ)\n" *
            "    τ_cauchy::Float64 = cauchy(0.0, 5.0).logpdf(τ)\n" *
            "    τ_prior::Float64 = log(2.0) + τ_cauchy\n",
        ),
        # The hand-written `parameters` unpack is gone from the authored
        # source: automatic tuple-unpack edges reproduce it exactly, so the
        # prepared graph — and the measured benchmark — is unchanged.
        (
            "    # HAVE authority cuts the inverse edges.\n" *
            "\n" *
            "    # Log prior: μ ~ Normal(0, 5), τ ~ HalfCauchy(0, 5),\n",
            "    # HAVE authority cuts the inverse edges.\n" *
            "    (μ::Float64, τ::Float64, θ::AbstractVector{Float64}) =\n" *
            "        (parameters.μ, parameters.τ, parameters.θ)\n" *
            "\n" *
            "    # Log prior: μ ~ Normal(0, 5), τ ~ HalfCauchy(0, 5),\n",
        ),
    )
    transformed = current
    for (replacement, original) in replacements
        transformed = _replace_once(transformed, replacement, original)
        transformed === nothing && return false
    end
    transformed == published
end

function eight_schools_model_source_matches_recorded_current(current, recorded)
    current = _normalized_text(current)
    recorded = _normalized_text(recorded)
    replacements = (
        _SCALE_PRODUCERS...,
        (
            _EIGHT_SCHOOLS_ARTIFACT_DATA,
            _EIGHT_SCHOOLS_PUBLISHED_DATA,
        ),
        (
            "    μ::Float64 = unconstrained[1]\n" *
            "    log_τ::Float64 = unconstrained[2]\n",
            "    # One-element reductions retain the ordinary packed-vector boundary while\n" *
            "    # avoiding scalar indexing when the same prepared kernel is traced as a\n" *
            "    # Reactant tensor program. Native Julia specializes these constant slices.\n" *
            "    μ::Float64 = sum(view(unconstrained, 1:1))\n" *
            "    log_τ::Float64 = sum(view(unconstrained, 2:2))\n",
        ),
        (
            "function evaluate_eight_schools_source(; model_only::Bool = false)",
            "function evaluate_eight_schools_source()",
        ),
        (
            "    ), model_only)\n",
            "    ))\n",
        ),
        (
            "    _EIGHT_SCHOOLS_GRAPH_TEMPLATE[] = evaluate_eight_schools_source(; model_only = true).model\n",
            "    _EIGHT_SCHOOLS_GRAPH_TEMPLATE[] = evaluate_eight_schools_source().model\n",
        ),
        # The centered half-Cauchy spelling follows Stan's lower-bound
        # kernel (bare Cauchy, no proper-half `+log(2)`); the constraint
        # and Jacobian are unchanged, so the measured benchmark is the
        # same program up to an additive constant.
        (
            "    # Log prior: μ ~ Normal(0, 5), τ constrained positive with Stan's\n" *
            "    # lower-bound kernel (bare Cauchy, no proper-half `+log(2)`), and\n" *
            "    # θⱼ ~ Normal(μ, τ). The scale keeps its fixed 5. Supplying both τ and\n" *
            "    # log_τ to each effects Normal makes both graph values authoritative HAVE\n" *
            "    # inputs: neither is recomputed or checked.\n" *
            "    μ_prior::Float64 = normal(0.0, 5.0).logpdf(μ)\n" *
            "    τ_prior::Float64 = cauchy(0.0, 5.0).logpdf(τ)\n",
            "    # Log prior: μ ~ Normal(0, 5), τ ~ HalfCauchy(0, 5),\n" *
            "    # and θⱼ ~ Normal(μ, τ). The half-Cauchy keeps its fixed scale 5. Supplying\n" *
            "    # both τ and log_τ to each effects Normal makes both graph values\n" *
            "    # authoritative HAVE inputs: neither is recomputed or checked.\n" *
            "    μ_prior::Float64 = normal(0.0, 5.0).logpdf(μ)\n" *
            "    τ_cauchy::Float64 = cauchy(0.0, 5.0).logpdf(τ)\n" *
            "    τ_prior::Float64 = log(2.0) + τ_cauchy\n",
        ),
        # The hand-written `parameters` unpack is gone from the authored
        # source: automatic tuple-unpack edges reproduce it exactly, so the
        # prepared graph — and the measured benchmark — is unchanged.
        (
            "    # HAVE authority cuts the inverse edges.\n" *
            "\n" *
            "    # Log prior: μ ~ Normal(0, 5), τ ~ HalfCauchy(0, 5),\n",
            "    # HAVE authority cuts the inverse edges.\n" *
            "    (μ::Float64, τ::Float64, θ::AbstractVector{Float64}) =\n" *
            "        (parameters.μ, parameters.τ, parameters.θ)\n" *
            "\n" *
            "    # Log prior: μ ~ Normal(0, 5), τ ~ HalfCauchy(0, 5),\n",
        ),
    )
    transformed = current
    for (replacement, original) in replacements
        transformed = _replace_once(transformed, replacement, original)
        transformed === nothing && return false
    end
    transformed == recorded
end

# The two MNIST kernels have identical packed/structured coefficient edges. The
# published source declared `W::Matrix{Float64}` when a declared input was not
# checked yet, so it ran on the same reshaped view. Both are undone once in the
# text of each kernel, so a line elsewhere in the file does not count for it.
function _mnist_before_recipes(current)
    text = _normalized_text(current)
    for name in ("MNIST_LOGISTIC_SOURCE", "MNIST_LOGISTIC_OPTIMIZED_SOURCE")
        opening = "\nconst $name = raw\"\"\"\n"
        parts = split(text, opening)
        length(parts) == 2 || return nothing
        before, rest = parts
        closing = findfirst("\n\"\"\"\n", rest)
        closing === nothing && return nothing
        kernel = _mnist_kernel_before_recipes(rest[1:first(closing)])
        kernel === nothing && return nothing
        text = before * opening * kernel * rest[(first(closing) + 1):end]
    end
    text
end
function _mnist_kernel_before_recipes(kernel)
    signature = "\n" * """
    @kernel model(unconstrained::Vector{Float64},
                  W::AbstractMatrix{Float64}, b::Vector{Float64},
    """
    recipes = "\n" * """
        @recipe W::AbstractMatrix{Float64} =
            reshape(view(unconstrained, 1:(nonreference * feature_count)),
                    nonreference, feature_count)
        @recipe b::Vector{Float64} =
            unconstrained[(nonreference * feature_count + 1):length(unconstrained)]
        @recipe unconstrained::Vector{Float64} = vcat(vec(W), b)
    """
    for block in (signature, recipes)
        published = replace(block, "@recipe " => "", "W::AbstractMatrix" => "W::Matrix")
        kernel = _replace_exactly(kernel, block, published, 1)
        kernel === nothing && return nothing
    end
    kernel
end

function mnist_model_source_preserves_published_authority(current, published)
    current = _mnist_before_recipes(current)
    current === nothing && return false
    published = _normalized_text(published)
    current_source = _single_raw_body(
        current, "const MNIST_LOGISTIC_SOURCE = raw\"\"\"\n")
    published_source = _single_raw_body(
        published, "const MNIST_LOGISTIC_SOURCE = raw\"\"\"\n")
    current_source !== nothing && published_source !== nothing || return false
    current_source == published_source || return false
    current_optimized = _single_raw_body(
        current, "const MNIST_LOGISTIC_OPTIMIZED_SOURCE = raw\"\"\"\n")
    published_optimized = _single_raw_body(
        published, "const MNIST_LOGISTIC_OPTIMIZED_SOURCE = raw\"\"\"\n")
    if published_optimized !== nothing
        current_optimized !== nothing || return false
        current_optimized == published_optimized || return false
    end

    for optimized_anchor in (
            "const MNIST_LOGISTIC_OPTIMIZED_SOURCE = raw\"\"\"",
            "plate(eachcol(nonreference_logits), y)",
            "categorical_logit_ref(observation_logits).logpdf(observed_class)",
            "build_mnist_logistic_optimized_graph() =",
        )
        length(findall(optimized_anchor, current)) == 1 || return false
    end
    for removed_anchor in (
            "_kernel_tensorized_pair",
            "_categorical_logit_columns_kernel",
            "_categorical_logit_ref_columns_kernel",
        )
        isempty(findall(removed_anchor, current)) || return false
    end

    for authority in (
            "_evaluate_ppl_source(MNIST_LOGISTIC_SOURCE, @__MODULE__; bindings = (\n        :MNIST_LOGISTIC_X, :MNIST_LOGISTIC_Y, :NUM_CLASSES,",
            "build_mnist_logistic_graph() = compose(_MNIST_LOGISTIC_GRAPH_TEMPLATE[])",
        )
        length(findall(authority, current)) == 1 || return false
        length(findall(authority, published)) == 1 || return false
    end
    for (model_only_authority, expected_count) in (
            ("function evaluate_mnist_logistic_source(; model_only::Bool = false)", 1),
            ("    ), model_only)\n", 2),
            ("    _MNIST_LOGISTIC_GRAPH_TEMPLATE[] = evaluate_mnist_logistic_source(; model_only = true).model\n", 1),
            ("function evaluate_mnist_logistic_optimized_source(; model_only::Bool = false)", 1),
            ("        evaluate_mnist_logistic_optimized_source(; model_only = true).model\n", 1),
        )
        length(findall(model_only_authority, current)) == expected_count ||
            return false
    end
    true
end

function sum_to_zero_model_source_preserves_published_authority(current, published)
    current = _normalized_text(current)
    published = _normalized_text(published)
    replacements = (
        _SCALE_PRODUCERS...,
        (
            "    α_s2z::Float64 = unconstrained[1]\n" *
            "    log_τ::Float64 = unconstrained[2]\n",
            "    α_s2z::Float64 = sum(view(unconstrained, 1:1))\n" *
            "    log_τ::Float64 = sum(view(unconstrained, 2:2))\n",
        ),
        (
            "function evaluate_sum_to_zero_source(; model_only::Bool = false)",
            "function evaluate_sum_to_zero_source()",
        ),
        (
            "    ), model_only)\n",
            "    ))\n",
        ),
        (
            "    _SUM_TO_ZERO_GRAPH_TEMPLATE[] = evaluate_sum_to_zero_source(; model_only = true).model\n",
            "    _SUM_TO_ZERO_GRAPH_TEMPLATE[] = evaluate_sum_to_zero_source().model\n",
        ),
        # The hand-written `parameters` unpack is gone from the authored
        # source: automatic tuple-unpack edges reproduce it exactly, so the
        # prepared graph — and the measured benchmark — is unchanged.
        (
            "         log_τ + sum_to_zero_log_jacobian)\n" *
            "\n" *
            "    K::Int = length(effects_s2z)\n",
            "         log_τ + sum_to_zero_log_jacobian)\n" *
            "    (α_s2z::Float64,\n" *
            "     τ::Float64,\n" *
            "     effects_s2z::AbstractVector{Float64}) =\n" *
            "        (parameters.α_s2z, parameters.τ, parameters.effects_s2z)\n" *
            "\n" *
            "    K::Int = length(effects_s2z)\n",
        ),
        # The pivot-coordinate transform is vectorized (`w`, suffix sum via
        # `cumsum`, tail rule); the values are identical.  The prepared graph
        # differs from the one the published v1 measurements ran, so those
        # measurements stay attributed to the pinned blob and this delta stays
        # explicit here.
        (
            "    # Vectorized: `w[i] = y[i] / sqrt(i (i + 1))`, the running sum from the\n" *
            "    # top is the suffix sum `sum(w) - cumsum(w) + w`, and each\n" *
            "    # `constrained[i + 1]` is the running sum at `i` minus `(i + 1) w[i]`;\n" *
            "    # the last entry is the tail of that rule and the first is the full sum.\n" *
            "    effects_s2z::AbstractVector{Float64} = let\n" *
            "        nfree = length(effects_free)\n" *
            "        index = 1:nfree\n" *
            "        w = effects_free ./ sqrt.(index .* (index .+ 1))\n" *
            "        running = sum(w) .- cumsum(w) .+ w\n" *
            "        tail = running .- (index .+ 1) .* w\n" *
            "        vcat(running[1], tail)\n" *
            "    end\n" *
            "\n",
            "    effects_s2z::AbstractVector{Float64} = let\n" *
            "        nfree = length(effects_free)\n" *
            "        constrained = Vector{Float64}(undef, nfree + 1)\n" *
            "        running_sum = 0.0\n" *
            "        for offset in 1:nfree\n" *
            "            i = nfree - offset + 1\n" *
            "            w = effects_free[i] / sqrt(i * (i + 1))\n" *
            "            running_sum += w\n" *
            "            constrained[i] = running_sum\n" *
            "            constrained[i + 1] = running_sum - (i + 1) * w\n" *
            "        end\n" *
            "        constrained\n" *
            "    end\n" *
            "\n",
        ),
    )
    transformed = current
    for (replacement, original) in replacements
        transformed = _replace_once(transformed, replacement, original)
        transformed === nothing && return false
    end
    transformed == published
end

function mnist_model_source_matches_recorded_current(current, recorded)
    current = _mnist_before_recipes(current)
    current === nothing && return false
    recorded = _normalized_text(recorded)
    transformations = (
        ("function evaluate_mnist_logistic_source(; model_only::Bool = false)",
         "function evaluate_mnist_logistic_source()", 1),
        ("    ), model_only)\n", "    ))\n", 2),
        ("    _MNIST_LOGISTIC_GRAPH_TEMPLATE[] = evaluate_mnist_logistic_source(; model_only = true).model\n",
         "    _MNIST_LOGISTIC_GRAPH_TEMPLATE[] = evaluate_mnist_logistic_source().model\n", 1),
        ("function evaluate_mnist_logistic_optimized_source(; model_only::Bool = false)",
         "function evaluate_mnist_logistic_optimized_source()", 1),
        ("        evaluate_mnist_logistic_optimized_source(; model_only = true).model\n",
         "        evaluate_mnist_logistic_optimized_source().model\n", 1),
    )
    transformed = current
    for (replacement, original, expected_count) in transformations
        transformed = _replace_exactly(
            transformed, replacement, original, expected_count)
        transformed === nothing && return false
    end
    transformed == recorded
end

function comparator_source_matches_current_delta(
        current, published, definition_only_guard)
    current = _normalized_text(current)
    marker_lines = filter(
        line -> startswith(line, "# DOCS-BASELINE-"), split(current, '\n'))
    marker_lines in (collect(_DOCS_BASELINE_MARKERS),
                     collect(_MNIST_DOCS_BASELINE_MARKERS)) || return false
    endswith(current, definition_only_guard) || return false
    length(findall(definition_only_guard, current)) == 1 || return false
    published = _normalized_text(published)
    for name in ("turing", "manual")
        body = _single_marked_body(current, name)
        body !== nothing && !isempty(body) || return false
        length(findall(body, published)) == 1 || return false
    end
    if marker_lines == collect(_MNIST_DOCS_BASELINE_MARKERS)
        optimized = _single_marked_body(current, "turing-optimized")
        optimized !== nothing && !isempty(optimized) || return false
    end
    true
end

end # module ComparisonSourceAttestation
