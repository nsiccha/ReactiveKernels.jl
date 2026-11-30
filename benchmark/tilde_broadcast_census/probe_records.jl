# Shared, dependency-free evidence reader for the census. A partial run is
# missing evidence, never a refusal or a successful density comparison.
function read_probe(io::IO)
    out = Dict{String,Any}()
    id = ""
    for line in eachline(io)
        m = match(r"^### (\S+) \|", line)
        if m !== nothing
            id = String(m.captures[1])
            haskey(out, id) && error("duplicate probe record for $id")
            out[id] = Dict{Symbol,Any}(:status => "INCOMPLETE", :matches => String[])
            continue
        end
        isempty(id) && continue
        d = out[id]
        if (m = match(r"^    REFUSED \(lowering\) (.*)$", line)) !== nothing
            d[:status], d[:message] = "REFUSED", String(m.captures[1])
        elseif (m = match(r"^    LOWERED, REFUSED \(validation\) (.*)$", line)) !== nothing
            d[:status], d[:message] = "REFUSED", String(m.captures[1])
        elseif startswith(line, "    LOWERED (validated;")
            d[:status] = "LOWERED ONLY"
        elseif (m = match(r"^    ACCEPTED coords=(\d+) names=(.*)$", line)) !== nothing
            d[:status] = "ACCEPTED"
            d[:coords] = parse(Int, m.captures[1])
            d[:names] = String(m.captures[2])
        elseif (m = match(r"^    ACCEPTED at lowering, FAILED at build/evaluation (.*)$", line)) !== nothing
            d[:status], d[:message] = "BUILD/EVALUATION FAILED", String(m.captures[1])
        elseif (m = match(r"^    REFUSED \(runtime sampling argument; query=(prior|likelihood)\) (ContractValidationError: .*)$", line)) !== nothing
            d[:status], d[:message] = "RUNTIME REFUSED", String(m.captures[2])
            d[:query] = Symbol(m.captures[1])
        elseif (m = match(r"^    VALUES (\S+) (.*)$", line)) !== nothing
            m.captures[1] == id || error("values for $(m.captures[1]) inside $id")
            d[:values] = String(m.captures[2])
        elseif (m = match(r"^    prior=(\S+) likelihood=(\S+) total=(\S+)$", line)) !== nothing
            d[:prior] = parse(Float64, m.captures[1])
            d[:likelihood] = parse(Float64, m.captures[2])
            d[:total] = parse(Float64, m.captures[3])
        elseif (m = match(r"^    ref\[(.*)\] = .*<== MATCH$", line)) !== nothing
            push!(d[:matches], String(m.captures[1]))
        end
    end
    return out
end
read_probe(path::AbstractString) = open(read_probe, path)

# An exception type shared by many contract failures is not sufficient.
# Require the exact throwing Method, not a matching message or a guard
# somewhere above an unrelated failure in the stack. Missing provenance
# fails closed. The caller supplies the package's dedicated noinline guard.
function runtime_argument_refusal(e, bt, error_type::Type, rejection_method)
    e isa error_type && rejection_method isa Method || return false
    frames = stacktrace(bt)
    isempty(frames) && return false
    origin = first(frames).linfo
    return origin isa Core.MethodInstance && origin.def === rejection_method
end

# These strings are produced by this trusted local probe, not user input.
function parse_probe_values(text, mod::Module)
    values = Core.eval(mod, Meta.parse(text))
    values isa NamedTuple || error("probe values must be a NamedTuple")
    return values
end

tsvrow(fields) = join((replace(string(f), '\t' => ' ', '\n' => ' ')
    for f in fields), '\t')

function selected_case_ids(cases, selection = get(ENV, "CENSUS_CASES", ""))
    ids = Set(args[1] for (args, _) in cases)
    selected = Set(filter(!isempty, split(selection, ',')))
    unknown = setdiff(selected, ids)
    isempty(unknown) || error("unknown case ids: $(join(sort!(collect(unknown)), ", "))")
    return isempty(selected) ? ids : selected
end

function comparison(p, jstatus, jtotal; julia_argument_refusal::Bool = false)
    status = p[:status]
    status == "not run" && return "NOT RUN"
    status == "INCOMPLETE" && return "INCOMPLETE PROBE"
    status == "LOWERED ONLY" && return "DENSITY NOT RUN"
    status == "BUILD/EVALUATION FAILED" && return status
    jstatus == "REFERENCE FAILED" && return jstatus
    jstatus == "n/a" && return "NO JULIA REFERENCE"
    if status == "RUNTIME REFUSED"
        haskey(p, :values) && get(p, :query, nothing) in (:prior, :likelihood) ||
            return "INCOMPLETE PROBE"
        jstatus == "VALID" && return "RKPPL REFUSES VALID JULIA"
        jstatus == "ERROR" || error("unknown Julia status: $jstatus")
        return julia_argument_refusal ? "both refuse (runtime sampling argument)" :
            "RUNTIME REFUSAL NOT VERIFIED"
    end
    if status == "ACCEPTED"
        # Successful construction alone is insufficient, and a comparison at
        # the reference's default coordinates is not the same experiment.
        all(k -> haskey(p, k), (:values, :prior, :likelihood, :total)) ||
            return "INCOMPLETE PROBE"
        jstatus == "ERROR" && return "RKPPL ACCEPTS WHAT JULIA REJECTS"
        jstatus == "VALID" || error("unknown Julia status: $jstatus")
        return isapprox(p[:total], jtotal; rtol = 1e-8, atol = 1e-8) ?
            "agree" : "DIFFERENT VALUE"
    end
    status == "REFUSED" || error("unknown RKPPL status: $status")
    jstatus == "VALID" && return "RKPPL REFUSES VALID JULIA"
    jstatus == "ERROR" && return "both refuse"
    error("unknown Julia status: $jstatus")
end

comparison_passed(verdict) = verdict in
    ("agree", "both refuse", "both refuse (runtime sampling argument)")
