# First view of a new model: prepare, vectorize and first call of a reader cut
# from a composed RKPPL graph, as a simulation application prepares one
# (todo 181xtys; snag a-new-model-s-rk-0f45951b). Several structurally
# distinct models run in one process, so every model after the first measures
# only what compiles again per model: methods specialized on that model's
# kernel, table and boundary types.
#
#   julia --project=<env with ReactiveKernels, ReactiveKernelsPPL> probe.jl [K] [models] [outdir]
#
# K is the number of regression coefficients (each its own prior and covariate
# read in the plate cell), so the prepared tables grow with it. LLVM
# optimization time is recorded per emitted method instance for the last model
# (`jl_dump_llvm_opt` and `jl_dump_emitted_mi_name`, the hooks SnoopCompile's
# `@snoop_llvm` reads); a module's time is shared among its functions by
# instruction count.

using ReactiveKernels, ReactiveKernelsPPL, Random, Printf
const RK = ReactiveKernels
const RKPPL = ReactiveKernelsPPL

const K = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 40
const MODELS = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 3
const OUT = length(ARGS) >= 3 ? ARGS[3] : mktempdir()
mkpath(OUT)

# Model `m`: its own coefficient and covariate names, so its sources are new
# runtime-generated functions (new types) and nothing specialized on an
# earlier model's types serves it.
function model_source(K, m)
    a = [Symbol(:a_, k, :_m, m) for k in 1:K]
    x = [Symbol(:x_, k, :_m, m) for k in 1:K]
    stmts = Any[:(s ~ Exponential(1)), :(tau ~ Exponential(1)),
                :(z[levels(g)] .~ Normal.(0, 1))]
    for k in 1:K
        push!(stmts, :($(a[k]) ~ Normal(0, 1)))
    end
    lin = foldl((e, k) -> :($e + $(a[k]) * $(x[k])[i]), 1:K; init = :(tau * z[g[i]]))
    plate = quote
        @plate for i in eachindex(y)
            r[i] = $lin
            y[i] ~ Normal(r[i], s)
        end
    end
    push!(stmts, only(filter(e -> Meta.isexpr(e, :macrocall), plate.args)))
    Expr(:block, stmts...), x
end

function model_data(K, xnames; n = 60, groups = 6)
    rng = Xoshiro(11)
    data = Dict{Symbol,Any}(:g => [mod1(i, groups) for i in 1:n], :y => randn(rng, n))
    for name in xnames
        data[name] = randn(rng, n)
    end
    data
end

summary_kernel = @kernel _first_view_summary(r) = begin
    r_mean = sum(r) / length(r)
    return r_mean
end

Base.cumulative_compile_timing(true)
compile_s() = Base.cumulative_compile_time_ns()[1] / 1e9

function timed(f)
    c0 = compile_s()
    t = @elapsed value = f()
    value, t, compile_s() - c0
end

# ── LLVM optimization timing ────────────────────────────────────────────────
function start_llvm(prefix)
    files = (open("$prefix-llvm-names.tsv", "w"), open("$prefix-llvm-opt.yaml", "w"))
    ccall(:jl_dump_emitted_mi_name, Cvoid, (Ptr{Cvoid},), files[1].handle)
    ccall(:jl_dump_llvm_opt, Cvoid, (Ptr{Cvoid},), files[2].handle)
    files
end
function stop_llvm(files)
    ccall(:jl_dump_llvm_opt, Cvoid, (Ptr{Cvoid},), C_NULL)
    ccall(:jl_dump_emitted_mi_name, Cvoid, (Ptr{Cvoid},), C_NULL)
    foreach(close, files)
end
function called(sig::AbstractString)
    startswith(sig, "Tuple{") || return sig
    depth = 0; stop = lastindex(sig)
    for (i, c) in pairs(sig)
        i <= 6 && continue
        c in ('{', '(') && (depth += 1)
        c in ('}', ')') && (depth -= 1; depth < 0 && (stop = prevind(sig, i); break))
        c == ',' && depth == 0 && (stop = prevind(sig, i); break)
    end
    head = sig[7:stop]
    m = match(r"^typeof\((.*)\)$", head)
    m === nothing || return String(m[1])
    k = findfirst('{', head)
    k === nothing ? String(head) : String(head[1:k-1]) * "{…}"
end
# Time per emitted function (a module's time shared by instruction count).
function analyse_llvm(prefix)
    names = Dict{String,String}()
    for line in eachline("$prefix-llvm-names.tsv")
        i = findfirst('\t', line); i === nothing && continue
        names[line[1:prevind(line, i)]] = line[nextind(line, i):end]
    end
    modules = Any[]; section = :none; fname = ""
    for line in eachline("$prefix-llvm-opt.yaml")
        if startswith(line, "-")
            push!(modules, Any[0, Pair{String,Int}[]]); section = :none
        elseif isempty(modules)
            continue
        elseif startswith(line, "  before:")
            section = :before
        elseif startswith(line, "  after:")
            section = :after
        elseif startswith(line, "  time_ns:")
            modules[end][1] = parse(Int, strip(split(line, ':')[2]))
        elseif section === :before && startswith(line, "    \"")
            fname = String(strip(line)[2:end-2])
        elseif section === :before && startswith(strip(line), "instructions:")
            push!(modules[end][2], fname => parse(Int, strip(split(line, ':')[2])))
        end
    end
    rows = Tuple{Float64,Int,String}[]
    for (ns, fs) in modules
        n = sum(last, fs; init = 0)
        for (f, k) in fs
            share = n == 0 ? ns / length(fs) : ns * k / n
            push!(rows, (share / 1e9, k, get(names, f, f)))
        end
    end
    sort!(rows; by = first, rev = true)
end

function report_llvm(io, label, rows)
    total = sum(first, rows; init = 0.0)
    large = filter(r -> length(r[3]) > 2000, rows)
    tables = filter(r -> occursin("_KernelSource", r[3]) || occursin("PreparedKernel", r[3]), rows)
    @printf(io, "LLVM\t%s\ttotal %.3f s, %d functions; signatures over 2000 characters %.3f s (%d); naming _KernelSource or PreparedKernel %.3f s (%d)\n",
            label, total, length(rows), sum(first, large; init = 0.0), length(large),
            sum(first, tables; init = 0.0), length(tables))
    byfunc = Dict{String,Vector{Float64}}()
    for (t, k, sig) in rows
        occursin("ReactiveKernels", sig) || continue
        v = get!(() -> [0.0, 0.0, 0.0], byfunc, called(sig))
        v[1] += t; v[2] += 1; v[3] = max(v[3], length(sig))
    end
    for (f, v) in sort!(collect(byfunc); by = x -> x[2][1], rev = true)[1:min(25, end)]
        @printf(io, "LLVM_RK\t%s\t%.3f\t%d\t%d\t%s\n", label, v[1], Int(v[2]), Int(v[3]), f)
    end
end

# ── one model's first view ─────────────────────────────────────────────────
function first_view(m; llvm = false)
    src, xnames = model_source(K, m)
    data = model_data(K, xnames)
    (fit, built, graph), tbuild, cbuild = timed() do
        fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
        built = build_kernel(fit)
        fit, built, RK.compose(built.spec, summary_kernel)
    end
    ports = RKPPL._query_columns(fit)
    columns = Tuple(fit.columns[k] for k in ports)
    node = predictive_node(built)
    have = (:unconstrained, ports...)
    U = 0.1 .* randn(Xoshiro(m), built.layout.total, 8)
    files = llvm ? start_llvm(joinpath(OUT, "model$m")) : nothing
    cut, tprep, cprep = timed(() -> Base.invokelatest(RK.prepare, graph; have, want = (node, :r_mean)))
    reader, tvec, cvec = timed(() -> Base.invokelatest(RK.vectorize, cut; batched = :unconstrained,
        reuse = true, schedule = RK.NativeScheduling(; chunk_size = 2)))
    value, tcall, ccall_ = timed(() -> Base.invokelatest(reader, U, columns...))
    files === nothing || stop_llvm(files)
    _, tagain, cagain = timed(() -> Base.invokelatest(reader, U, columns...))
    # The cut's results, to compare between source trees.
    digest = hash(map(x -> x isa AbstractArray ? collect(x) : x, (value[2],)))
    ntable = cut isa RK.PreparedKernel ? length(getfield(cut, :callables)) : -1
    @printf("MODEL\t%d\tK=%d\ttable=%d\tbuild %.2f s (compile %.2f)\tprepare %.2f s (compile %.2f)\tvectorize %.2f s (compile %.2f)\tfirst call %.2f s (compile %.2f)\tagain %.3f s\tview %.2f s (compile %.2f)\tdigest %s\n",
            m, K, ntable, tbuild, cbuild, tprep, cprep, tvec, cvec, tcall, ccall_, tagain,
            tprep + tvec + tcall, cprep + cvec + ccall_, string(digest; base = 16))
    if llvm
        rows = analyse_llvm(joinpath(OUT, "model$m"))
        report_llvm(stdout, "model$m", rows)
        open(joinpath(OUT, "model$m-llvm-top.tsv"), "w") do io
            println(io, "optimization s\tinstructions before\tsignature characters\tcalled")
            for (t, k, sig) in rows[1:min(200, end)]
                @printf(io, "%.4f\t%d\t%d\t%s\n", t, k, length(sig), called(sig))
            end
        end
    end
    flush(stdout)
end

println("PROBE\tjulia $(VERSION)\tthreads $(Threads.nthreads())\tRK $(pkgversion(RK))\t$(pathof(RK))")
for m in 1:MODELS
    first_view(m; llvm = m == MODELS)
end
