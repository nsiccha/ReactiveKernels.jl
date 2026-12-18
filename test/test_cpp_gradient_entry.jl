module CppGradientEntryTests
# `cpp_source(...; gradient = ports)`: the value-and-gradient entry that asks
# static Enzyme for the ordinary reverse derivative (src/cpp_gradient.jl).
# Gradients are checked against their closed forms, an independent reference.
# The compiled checks run only when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21
# Enzyme plugin, of libEnzyme `8c0a239e` or later; `RK_CPP_BOOST_INCLUDE`
# names Boost's headers if the compiler does not find them (the internal
# `digamma` uses Boost.Math).
using ReactiveKernels, SpecialFunctions, Test, Libdl
import Eigen_jll

@kernel ge_model(q::Vector{Float64}, w::Float64, n::Int64, on::Bool) = begin
    lp = begin
        s = 0.0
        for i in 1:length(q)
            s += w * loggamma(q[i] + 3.0)
        end
        on ? s - n * q[1] * q[1] : s
    end
end
@kernel ge_model32(q::Vector{Float32}, w::Float32) = begin
    lp = begin
        s = 0.0f0
        for i in 1:length(q)
            s += w * loggamma(q[i] + 3.0f0)
        end
        s
    end
end
@kernel ge_plain(q::Vector{Float64}, s::Float64) = begin
    lp = begin
        v = 0.0
        for i in 1:length(q)
            v += s * q[i] * q[i]
        end
        v
    end
end
@kernel ge_vector(q::Vector{Float64}) = begin
    r = q .* 2.0
end
@kernel ge_tuple(t::Tuple{Float64,Float64}) = begin
    y = t[1] * t[2]
end
# Record-ABI entries (a matrix or tuple input): a data matrix times the active
# vector, as an `@rkppl` program's GP basis times its coefficients (snag
# cpp-source-gradi-ca37cee2), and an active vector beside a tuple.
@kernel ge_basis(q::Vector{Float64}, basis::Matrix{Float64}, s::Float64) = begin
    lp = begin
        noise = basis * q
        t = 0.0
        for i in 1:length(noise)
            t += noise[i] * noise[i]
        end
        -0.5 * s * t
    end
end
@kernel ge_pair(pair::Tuple{Float64,Vector{Float64}}, q::Vector{Float64}, on::Bool) = begin
    lp = begin
        t = 0.0
        for i in 1:length(q)
            t += pair[2][i] * q[i] * q[i]
        end
        on ? pair[1] * t : t
    end
end
@kernel ge_two(q::Vector{Float64}, basis::Matrix{Float64}) = begin
    a = sum(q)
    b = sum(basis * q)
end
# A record of 134 leaves, the active vector's two beside constant data, as an
# `@rkppl` sampler entry's record of data has (EpiNow2's: 137). Its primal is
# not inlined into the gradient helper. When the helper rebuilt the record,
# static Enzyme could not prove the record's constant slots constant and
# stopped with a mixed-activity error, with the landed plugin (dogfood
# `cb5597b1`) and the candidate one alike (snag `record-gradient-709eb418`).
@kernel ge_wide(q::Vector{Float64}, data::Vector{Float64}, t::NTuple{130,Float64}) = begin
    lp = begin
        v = 0.0
        for i in 1:length(q)
            v += data[i] * q[i] * q[i]
        end
        v * t[1] + t[130]
    end
end
# A `Float64` array and an `Int64` one allocated through one call context, as
# EpiNow2's `@rkppl` sampler entry allocates them (snag
# `rkppl-cpp-gradie-4fefe0bf`). The runtime links the call's blocks through
# one `void*` list; with the allocation kept out of line, static Enzyme's
# type analysis merged both blocks' element types and stopped with `Illegal
# updateAnalysis` in `rk_cpp::filled<long>` before libEnzyme `8d0630fb`. Its
# arrays are `rk_cpp::uninitialized` since 0.2.115, which the same layout
# reaches.
@kernel ge_index(q::Vector{Float64}, idx::Vector{Int64}, w::Float64) = begin
    lp = begin
        v = q .* w
        k = length(q) .- idx .+ 1
        s = 0.0
        for i in 1:length(q)
            s += v[k[i]] * q[i]
        end
        s
    end
end
# A called kernel that allocates an array, fills it in a loop and reads the
# previous element only past the first iteration, as EpiNow2's secondary
# reports helper does (snag `static-enzyme-ca-6f6f1ba1`). The source emits the
# called body as a function of its own (ReactiveKernels 0.1.578 and later).
# Compiled in a translation unit of its own, clang inlines
# `rk_cpp::filled<double>`, so the elements sit at a constant offset behind
# their block's header. Static Enzyme's type analysis typed the guarded read
# at the loop's first index, the header's `next` pointer, and stopped with
# `Illegal updateAnalysis` before libEnzyme `2011d7dd` (Enzyme snag
# `static-enzyme-ty-b199f209`). With the gradient entry ReactiveKernels emits
# now, libEnzyme `2011d7dd` through `9dcddc17` stop on this unit instead with
# `Erased value with a use` in the augmented forward pass of `gg_ws`, the
# workspace entry; `8c0a239e` (Enzyme snag `static-c-dgemv-r-f67bf85d`)
# differentiates it (todo `1p1itvk`).
@kernel ge_running(x::AbstractVector{Float64}, cumulative::Bool) = begin
    running = begin
        out = zeros(length(x))
        for i in eachindex(out)
            if cumulative && i > 1
                out[i] = out[i - 1]
            end
            out[i] = out[i] + x[i]
        end
        out
    end
end
@kernel ge_guarded(q::Vector{Float64}, cumulative::Bool) = begin
    lp = begin
        a = ge_running(q, cumulative)
        s = 0.0
        for i in eachindex(a)
            s += a[i] * a[i]
        end
        s
    end
end

# The C layouts of the record entries' inputs and outputs (cpp_header).
struct GeVector
    data::Ptr{Float64}
    length::Int64
end
struct GeMatrix
    data::Ptr{Float64}
    rows::Int64
    cols::Int64
end
struct GeBasisInputs
    q::GeVector
    basis::GeMatrix
    s::Float64
end
struct GePair
    item_1::Float64
    item_2::GeVector
end
struct GePairInputs
    pair::GePair
    q::GeVector
    on::Bool
end
struct GeWideInputs
    q::GeVector
    data::GeVector
    t::NTuple{130,Float64}
end

const GE_PREPARED = Dict{Any,Any}()
native(spec, args...) = get!(() -> prepare(spec; want = :lp), GE_PREPARED, spec)(args...)

ge_value(q, w, n, on) = sum(w * loggamma(x + 3) for x in q; init = 0.0) - (on ? n * q[1]^2 : 0.0)
ge_dq(q, w, n, on) = [w * digamma(q[i] + 3) - (on && i == 1 ? 2n * q[1] : 0.0) for i in eachindex(q)]
# lp = w Σᵢ q[kᵢ] qᵢ, so ∂lp/∂qⱼ = w (q[kⱼ] + Σ_{i: kᵢ = j} qᵢ).
function ge_index_dq(q, idx, w)
    k = length(q) .- idx .+ 1
    dq = w .* q[k]
    for i in eachindex(q)
        dq[k[i]] += w * q[i]
    end
    return dq
end
# lp = Σᵢ aᵢ² with a = cumsum(q) when cumulative, else a = q, so
# ∂lp/∂qⱼ = 2 Σ_{i ≥ j} aᵢ, or 2qⱼ.
ge_guarded_value(q, cumulative) = sum(abs2, cumulative ? cumsum(q) : q; init = 0.0)
ge_guarded_dq(q, cumulative) = cumulative ? 2 .* reverse(cumsum(reverse(cumsum(q)))) : 2 .* q

@testset "cpp_source gradient entries" begin
    model = cpp_source(ge_model; want = :lp, name = :ge, runtime = :portable, gradient = :q)
    header = cpp_header(model)
    @test occursin("int ge(const double* rk_q_data, int64_t rk_q_size, double rk_w, int64_t rk_n, bool rk_on, double* rk_result_data);", header)
    @test occursin("int ge_gradient(const double* rk_q_data, int64_t rk_q_size, double rk_w, int64_t rk_n, bool rk_on, double* rk_result_data, double* rk_q_gradient);", header)
    # Ordinary static activity: the active port is duplicated, all else constant.
    @test occursin("enzyme_dup, rk_q_data, rk_q_gradient, enzyme_const, rk_q_size, enzyme_const, &rk_w_input", model)
    @test occursin("__enzyme_autodiff_rk_gradient(", model)
    # The helper's value pointer is `__restrict`: the entry passes its own
    # local and copies it out on success, so that is true of every caller.
    @test occursin(r"static void rk_ge_gradient_call\([^)]*, double\* __restrict rk_result_data, int\* rk_gradient_status\) \{", model)
    @test occursin("enzyme_dup, &rk_gradient_value, &rk_gradient_seed, ", model)
    @test occursin("if (rk_gradient_status == 0) *rk_result_data = rk_gradient_value;", model)
    # Enzyme's derivative of `lgamma` calls `digamma`; the source keeps an
    # internal one, and no `digammaf` without a Float32 log-gamma.
    @test occursin("__attribute__((used)) static double digamma(double x) { return rk_cpp::digamma(x); }", model)
    @test !occursin("digammaf", model)
    @test model == cpp_source(ge_model; want = :lp, name = :ge, runtime = :portable, gradient = :q)
    # Without `gradient` the source is the primal alone. Its runtime still
    # tells static Enzyme what the workspace functions are, for a caller who
    # differentiates the primal itself (test_cpp_scalar_rule_adapters.jl):
    # one registration, the allocator with its deallocator.
    primal = cpp_source(ge_model; want = :lp, name = :ge, runtime = :portable)
    @test !occursin("_gradient", primal) && !occursin("__enzyme_autodiff", primal)
    @test count("enzyme", primal) == 1
    @test occursin("__enzyme_allocation_like_rk_cpp_workspace_take", primal)
    @test !occursin("digamma", primal)
    # Derivatives follow the order `gradient` names the ports in.
    ordered = cpp_source(ge_model; want = :lp, name = :gw, runtime = :portable, gradient = (:w, :q))
    @test occursin("double* rk_result_data, double* rk_w_gradient, double* rk_q_gradient);", cpp_header(ordered))
    model32 = cpp_source(ge_model32; want = :lp, name = :ge32, runtime = :portable, gradient = :q)
    @test occursin("int ge32_gradient(const float* rk_q_data, int64_t rk_q_size, float rk_w, float* rk_result_data, float* rk_q_gradient);", cpp_header(model32))
    @test occursin("static float digammaf(float x)", model32)
    plain = cpp_source(ge_plain; want = :lp, name = :gp, runtime = :portable, gradient = (:q, :s))
    @test !occursin("digamma", plain) && !occursin("boost", plain)

    @test_throws ArgumentError cpp_source(ge_model; want = :lp, runtime = :exceptions, gradient = :q)
    @test_throws ArgumentError cpp_source(ge_model; want = :lp, runtime = :portable, gradient = :zz)
    @test_throws ArgumentError cpp_source(ge_model; want = :lp, runtime = :portable, gradient = (:q, :q))
    @test_throws ArgumentError cpp_source(ge_model; want = :lp, runtime = :portable, gradient = ("q",))
    @test_throws CppEmissionError cpp_source(ge_model; want = :lp, runtime = :portable, gradient = :n)
    @test_throws CppEmissionError cpp_source(ge_vector; want = :r, runtime = :portable, gradient = :q)
    @test_throws CppEmissionError cpp_source(ge_tuple; want = :y, runtime = :portable, gradient = :t)

    # Record inputs: the gradient entry takes the primal's input record, and
    # the helper Enzyme differentiates takes each field of it as its own
    # argument, the matrix constant.
    basis = cpp_source(ge_basis; want = :lp, name = :geb, runtime = :portable, gradient = (:q, :s))
    gradient_line = "int geb_gradient(const geb_inputs* rk_inputs, double* rk_result_data, double* rk_q_gradient, double* rk_s_gradient);"
    gradient_ws_line = "int geb_gradient_ws(rk_cpp_workspace* rk_workspace, const geb_inputs* rk_inputs, " *
        "double* rk_result_data, double* rk_q_gradient, double* rk_s_gradient);"
    @test occursin("int geb(const geb_inputs* rk_inputs, geb_outputs* rk_outputs);\n" *
        "int geb_ws(rk_cpp_workspace* rk_workspace, const geb_inputs* rk_inputs, geb_outputs* rk_outputs);\n" *
        "rk_cpp_workspace* geb_workspace_new(void);\nvoid geb_workspace_free(rk_cpp_workspace* rk_workspace);\n" *
        gradient_line * "\n" * gradient_ws_line, cpp_header(basis))
    @test occursin("enzyme_dup, rk_inputs->rk_q.data, rk_q_gradient, enzyme_const, rk_inputs->rk_q.length, " *
        "enzyme_const, rk_inputs->rk_basis.data, enzyme_const, rk_inputs->rk_basis.rows, " *
        "enzyme_const, rk_inputs->rk_basis.cols, enzyme_dup, &rk_s_input, rk_s_gradient, ", basis)
    @test occursin("if (rk_inputs == nullptr) return 1;", basis)
    # The primal's body takes the caller's workspace and each leaf of the
    # record as a parameter of its own. The public entry passes it the
    # caller's record fields and the helper Enzyme differentiates its own
    # arguments, so the differentiated code builds no input record.
    @test occursin("static int rk_geb_body(rk_cpp_workspace* rk_workspace, const double* rk_q_data, int64_t rk_q_length, " *
        "const double* rk_basis_data, int64_t rk_basis_rows, int64_t rk_basis_cols, double rk_s_value, geb_outputs* __restrict rk_outputs) {", basis)
    # The overlap check walks the input record through one helper per record
    # type, which reaches every array field (and, nested, every row).
    @test occursin("template<class R> bool rk_abi_overlap_geb_inputs(const R* output, const geb_inputs& input) {\n" *
        "  if (rk_abi_overlap_geb_inputs_rk_q(output, input.rk_q)) return true;\n" *
        "  if (rk_abi_overlap_geb_inputs_rk_basis(output, input.rk_basis)) return true;\n" *
        "  return false;\n}\n", basis)
    @test occursin("  if (rk_cpp::abi_input_overlap(output, input.data, input.rows, input.cols)) return true;\n", basis)
    @test occursin("extern \"C\" int geb_ws(rk_cpp_workspace* rk_workspace, const geb_inputs* rk_inputs, geb_outputs* rk_outputs) {\n" *
        "  if (rk_inputs == nullptr || rk_outputs == nullptr) return 1;\n" *
        "  if (rk_abi_overlap_geb_inputs(rk_outputs, *rk_inputs)) return 1;\n" *
        "  return rk_geb_body(rk_workspace, rk_inputs->rk_q.data, rk_inputs->rk_q.length, rk_inputs->rk_basis.data, " *
        "rk_inputs->rk_basis.rows, rk_inputs->rk_basis.cols, rk_inputs->rk_s, rk_outputs);\n}\n", basis)
    @test occursin("extern \"C\" int geb(const geb_inputs* rk_inputs, geb_outputs* rk_outputs) {\n" *
        "  return geb_ws(nullptr, rk_inputs, rk_outputs);\n}\n", basis)
    @test occursin(" = rk_geb_body(rk_workspace, rk_q_data, rk_q_length, rk_basis_data, rk_basis_rows, rk_basis_cols, *rk_s_value, &", basis)
    # Both output pointers the differentiated code stores through, the body's
    # output record and the helper's value, are `__restrict`. Every caller
    # makes that true: the helper passes the body its own record, the entry
    # passes the helper its own value, and the public value entry above
    # refuses an input array that overlaps the caller's output record.
    @test occursin("const double* rk_s_value, double* __restrict rk_result_data, int* rk_gradient_status) {", basis)
    @test occursin("if (rk_gradient_status == 0) *rk_result_data = rk_gradient_value;", basis)
    @test !occursin("geb_inputs rk_", basis)
    # The primal is the value-only source's, unchanged.
    primal = cpp_source(ge_basis; want = :lp, name = :geb, runtime = :portable)
    k = findfirst("#ifndef RK_CPP_ENZYME_GRADIENT_DECLARATIONS", basis)
    @test replace(basis[1:(first(k) - 1)], gradient_line * "\n" => "", gradient_ws_line * "\n" => "") == primal
    @test basis == cpp_source(ge_basis; want = :lp, name = :geb, runtime = :portable, gradient = (:q, :s))
    e = cpp_entry(ge_basis; want = :lp, name = :geb, gradient = (:q, :s))
    @test e.source == basis && sprint(show, e) == "CppEntry(:geb, record ABI, gradient = (q, s))"
    @test e.gradient == [:q => "rk_q_gradient", :s => "rk_s_gradient"]
    pair = cpp_source(ge_pair; want = :lp, name = :gpair, runtime = :portable, gradient = :q)
    @test occursin("int gpair_gradient(const gpair_inputs* rk_inputs, double* rk_result_data, double* rk_q_gradient);", cpp_header(pair))
    @test occursin("enzyme_const, &rk_pair_item_1_input, enzyme_const, rk_inputs->rk_pair.item_2.data, " *
        "enzyme_const, rk_inputs->rk_pair.item_2.length, enzyme_dup, rk_inputs->rk_q.data, rk_q_gradient, ", pair)
    @test occursin("return rk_gpair_body(rk_workspace, rk_inputs->rk_pair.item_1, rk_inputs->rk_pair.item_2.data, " *
        "rk_inputs->rk_pair.item_2.length, rk_inputs->rk_q.data, rk_inputs->rk_q.length, rk_inputs->rk_on, rk_outputs);", pair)
    wide = cpp_source(ge_wide; want = :lp, name = :gwide, runtime = :portable, gradient = :q)
    @test !occursin("gwide_inputs rk_", wide)
    # Both arrays of `ge_index` are blocks on the call's owner list, one of
    # `double` and one of `int64_t`.
    index = cpp_source(ge_index; want = :lp, name = :gi, runtime = :portable, gradient = :q)
    @test occursin("rk_cpp::uninitialized<double>(", index) && occursin("rk_cpp::uninitialized<int64_t>(", index)
    # `ge_running`'s body is a function of its own, which `ge_guarded` calls.
    guarded = cpp_source(ge_guarded; want = :lp, name = :gg, runtime = :portable, gradient = :q)
    @test occursin(r"^static rk_cpp::array<double> rk_shared_\w+\(rk_cpp::context& rk_context, rk_cpp::view<double> rk_x, bool rk_\w+\) \{"m, guarded)
    # An active matrix or tuple, several WANTs and a matrix WANT are refused.
    @test_throws CppEmissionError cpp_source(ge_basis; want = :lp, runtime = :portable, gradient = :basis)
    @test_throws CppEmissionError cpp_source(ge_pair; want = :lp, runtime = :portable, gradient = :pair)
    @test_throws CppEmissionError cpp_source(ge_two; want = (:a, :b), runtime = :portable, gradient = :q)
    @test_throws CppEmissionError cpp_source(ge_pair; want = :lp, runtime = :portable, gradient = :on)

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
    flags = isempty(boost) ? String[] : ["-isystem", boost]
    append!(flags, ["-isystem", joinpath(Eigen_jll.artifact_dir, "include", "eigen3")])
    # Compiles `source` as one translation unit, runs static Enzyme on it and
    # links the result into a library `name` in `dir`. The unit's IR before
    # and after Enzyme stays at `name.ll` and `name.e.ll`.
    function compile_entries(dir, name, source)
        file, ll, ell = (joinpath(dir, name * ext) for ext in (".cpp", ".ll", ".e.ll"))
        write(file, source)
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions $flags -S -emit-llvm $file -o $ll`)
        log = joinpath(dir, name * ".enzyme.log")
        ok = success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`;
            stderr = log))
        ok || error("static Enzyme failed:\n" * read(log, String))
        run(`$opt -passes=default\<O2\> $ell -o $(joinpath(dir, name * ".bc"))`)
        library = joinpath(dir, name * "." * Libdl.dlext)
        run(`$clang -shared -fPIC $(joinpath(dir, name * ".bc")) -o $library`)
        return library
    end
    # A `double` and an `int64_t` array of one call, against the closed form,
    # without and with a workspace, and the bounds error.
    function check_index(handle)
        gi, gi_gradient = Libdl.dlsym(handle, :gi), Libdl.dlsym(handle, :gi_gradient)
        gi_gradient_ws = Libdl.dlsym(handle, :gi_gradient_ws)
        workspace = ccall(Libdl.dlsym(handle, :gi_workspace_new), Ptr{Cvoid}, ())
        for (q, idx, w) in (([0.5, 1.5, -2.0, 3.0], [1, 2, 3, 4], 2.0), ([0.25, -1.0, 2.0], [3, 1, 3], -0.5),
                            ([1.5], [1], 3.0))
            value, dq, primal = Ref(NaN), fill(NaN, length(q)), Ref(NaN)
            @test ccall(gi_gradient, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Float64, Ref{Float64}, Ptr{Float64}),
                q, length(q), idx, length(idx), w, value, dq) == 0
            @test ccall(gi, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Float64, Ref{Float64}),
                q, length(q), idx, length(idx), w, primal) == 0
            @test value[] === primal[]
            @test value[] ≈ native(ge_index, q, idx, w) rtol = 1e-15
            @test dq ≈ ge_index_dq(q, idx, w) rtol = 1e-15
            # Twice through one workspace: the second call takes its
            # blocks from the workspace's lists.
            for _ in 1:2
                value_ws, dq_ws = Ref(NaN), fill(NaN, length(q))
                @test ccall(gi_gradient_ws, Cint,
                    (Ptr{Cvoid}, Ptr{Float64}, Int64, Ptr{Int64}, Int64, Float64, Ref{Float64}, Ptr{Float64}),
                    workspace, q, length(q), idx, length(idx), w, value_ws, dq_ws) == 0
                @test value_ws[] === value[] && dq_ws == dq
            end
        end
        # An index past the vector: the bounds error, the value kept and
        # the gradient zero.
        value, dq = Ref(-1.0), fill(7.0, 2)
        @test ccall(gi_gradient, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Float64, Ref{Float64}, Ptr{Float64}),
            [1.0, 2.0], 2, [0, 1], 2, 1.0, value, dq) == 3
        @test value[] == -1.0 && dq == zeros(2)
        ccall(Libdl.dlsym(handle, :gi_workspace_free), Cvoid, (Ptr{Cvoid},), workspace)
    end
    mktempdir() do dir
        # The sources are one translation unit, as a consumer includes them.
        library = compile_entries(dir, "entries", model * ordered * model32 * plain * basis * pair * wide * index)
        ir = read(joinpath(dir, "entries.e.ll"), String)
        # Enzyme resolved its derivative's `digamma` to the internal definitions.
        @test !occursin(r"declare [^\n]*@digamma\(", ir)
        @test !occursin(r"declare [^\n]*@digammaf\(", ir)
        @test !occursin(r"call [^\n]*@__enzyme_autodiff", ir)
        # Nothing but the entries is exported: the `digamma`s and the
        # workspace functions stay internal (Enzyme's `preserve-nvvm-end`
        # gives the registered workspace functions back their linkage).
        exported = filter(l -> occursin(r" T ", l), readlines(`nm -D --defined-only $library`))
        @test sort!([split(l)[end] for l in exported]) ==
            sort!(vec([n * suffix for n in ("ge", "ge32", "geb", "gi", "gp", "gpair", "gw", "gwide"),
                       suffix in ("", "_ws", "_workspace_new", "_workspace_free", "_gradient", "_gradient_ws")]))
        handle = Libdl.dlopen(library)
        try
            ge, ge_gradient = Libdl.dlsym(handle, :ge), Libdl.dlsym(handle, :ge_gradient)
            for (q, w, n, on) in (([0.5, 1.5, 2.5], 2.0, 4, true), ([0.5, 1.5, 2.5], 2.0, 4, false),
                                  ([-0.25], 0.5, 3, true), (Float64[], 1.0, 2, false),
                                  (collect(range(-2.5, 7.0; length = 17)), 1.25, 1, true))
                on && isempty(q) && continue
                value, dq = Ref(NaN), fill(NaN, length(q))
                status = ccall(ge_gradient, Cint, (Ptr{Float64}, Int64, Float64, Int64, Bool, Ref{Float64}, Ptr{Float64}),
                    q, length(q), w, n, on, value, dq)
                @test status == 0
                primal = Ref(NaN)
                @test ccall(ge, Cint, (Ptr{Float64}, Int64, Float64, Int64, Bool, Ref{Float64}),
                    q, length(q), w, n, on, primal) == 0
                # The entry's value is the primal's, bit for bit; C's `lgamma`
                # and Julia's `loggamma` may differ in the last bit.
                @test value[] === primal[]
                @test value[] ≈ native(ge_model, q, w, n, on) rtol = 1e-14
                @test value[] ≈ ge_value(q, w, n, on) rtol = 1e-14
                @test dq ≈ ge_dq(q, w, n, on) rtol = 1e-13 atol = 1e-14
            end
            # An error: the status comes back, the value is unchanged and the
            # gradient is exactly zero (log-gamma of -0.5 has a negative gamma).
            q, value, dq = [-3.5, 1.0], Ref(-1.0), fill(7.0, 2)
            @test ccall(ge_gradient, Cint, (Ptr{Float64}, Int64, Float64, Int64, Bool, Ref{Float64}, Ptr{Float64}),
                q, 2, 2.0, 4, true, value, dq) == 4
            @test value[] == -1.0 && dq == [0.0, 0.0]
            @test ccall(ge_gradient, Cint, (Ptr{Float64}, Int64, Float64, Int64, Bool, Ptr{Float64}, Ptr{Float64}),
                [1.0], 1, 2.0, 4, true, C_NULL, [0.0]) == 1
            @test ccall(ge_gradient, Cint, (Ptr{Float64}, Int64, Float64, Int64, Bool, Ref{Float64}, Ptr{Float64}),
                [1.0], 1, 2.0, 4, true, Ref(0.0), C_NULL) == 1

            q, w = [0.5, 1.5, 2.5], 2.0
            value, dw, dq = Ref(NaN), Ref(NaN), fill(NaN, 3)
            @test ccall(Libdl.dlsym(handle, :gw_gradient), Cint,
                (Ptr{Float64}, Int64, Float64, Int64, Bool, Ref{Float64}, Ref{Float64}, Ptr{Float64}),
                q, 3, w, 4, true, value, dw, dq) == 0
            @test dw[] ≈ sum(loggamma.(q .+ 3)) rtol = 1e-14
            @test dq ≈ ge_dq(q, w, 4, true) rtol = 1e-13

            q32, w32 = Float32[0.5, 1.5, 2.5], 2.0f0
            value32, dq32 = Ref(NaN32), fill(NaN32, 3)
            @test ccall(Libdl.dlsym(handle, :ge32_gradient), Cint,
                (Ptr{Float32}, Int64, Float32, Ref{Float32}, Ptr{Float32}), q32, 3, w32, value32, dq32) == 0
            @test value32[] ≈ native(ge_model32, q32, w32) rtol = 1e-6
            @test dq32 ≈ w32 .* digamma.(q32 .+ 3.0f0) rtol = 1e-6

            q, s = [1.0, -2.0, 0.5], 1.5
            value, dq, ds = Ref(NaN), fill(NaN, 3), Ref(NaN)
            @test ccall(Libdl.dlsym(handle, :gp_gradient), Cint,
                (Ptr{Float64}, Int64, Float64, Ref{Float64}, Ptr{Float64}, Ref{Float64}),
                q, 3, s, value, dq, ds) == 0
            @test value[] == native(ge_plain, q, s)
            @test dq == 2s .* q
            @test ds[] ≈ sum(abs2, q) rtol = 1e-15

            # Record inputs, against the closed forms and the primal.
            geb, geb_gradient = Libdl.dlsym(handle, :geb), Libdl.dlsym(handle, :geb_gradient)
            B = [0.5 -1.0 2.0; 1.5 0.25 -0.5; -2.0 1.0 0.75; 0.1 0.2 0.3]
            for (q, s) in (([0.3, -1.2, 0.8], 1.5), ([1.0, 2.0, -3.0], 0.25))
                inputs = GC.@preserve q B Ref(GeBasisInputs(GeVector(pointer(q), 3), GeMatrix(pointer(B), 4, 3), s))
                value, dq, ds, out = Ref(NaN), fill(NaN, 3), Ref(NaN), Ref(NaN)
                GC.@preserve q B begin
                    @test ccall(geb_gradient, Cint, (Ref{GeBasisInputs}, Ref{Float64}, Ptr{Float64}, Ref{Float64}),
                        inputs, value, dq, ds) == 0
                    @test ccall(geb, Cint, (Ref{GeBasisInputs}, Ref{Float64}), inputs, out) == 0
                end
                @test value[] === out[]
                @test value[] ≈ native(ge_basis, q, B, s) rtol = 1e-14
                @test dq ≈ -s .* (B' * (B * q)) rtol = 1e-13
                @test ds[] ≈ -0.5 * sum(abs2, B * q) rtol = 1e-14
            end
            # Empty extents: no rows, then no coefficients.
            for (q, E) in ((Float64[1.0, 2.0], zeros(0, 2)), (Float64[], zeros(3, 0)))
                inputs = GC.@preserve q E Ref(GeBasisInputs(GeVector(pointer(q), length(q)), GeMatrix(pointer(E), size(E)...), 2.0))
                value, dq, ds = Ref(NaN), fill(NaN, length(q)), Ref(NaN)
                GC.@preserve q E @test ccall(geb_gradient, Cint, (Ref{GeBasisInputs}, Ref{Float64}, Ptr{Float64}, Ref{Float64}),
                    inputs, value, dq, ds) == 0
                @test value[] == 0.0 && all(iszero, dq) && ds[] == 0.0
            end
            # A product of mismatched sizes: the shape error, the value kept,
            # the derivatives zero; a null input record or value: status 1.
            q = [1.0, 2.0]
            inputs = GC.@preserve q B Ref(GeBasisInputs(GeVector(pointer(q), 2), GeMatrix(pointer(B), 4, 3), 1.0))
            value, dq, ds = Ref(-1.0), fill(7.0, 2), Ref(7.0)
            status = GC.@preserve q B ccall(geb_gradient, Cint, (Ref{GeBasisInputs}, Ref{Float64}, Ptr{Float64}, Ref{Float64}),
                inputs, value, dq, ds)
            @test status != 0 && value[] == -1.0 && dq == [0.0, 0.0] && ds[] == 0.0
            @test ccall(geb_gradient, Cint, (Ptr{Cvoid}, Ref{Float64}, Ptr{Float64}, Ref{Float64}),
                C_NULL, value, dq, ds) == 1
            @test GC.@preserve q B ccall(geb_gradient, Cint, (Ref{GeBasisInputs}, Ptr{Float64}, Ptr{Float64}, Ref{Float64}),
                inputs, C_NULL, dq, ds) == 1

            gpair_gradient = Libdl.dlsym(handle, :gpair_gradient)
            p2, q = [0.5, -1.0, 2.0], [1.5, 0.25, -0.75]
            for on in (true, false)
                inputs = GC.@preserve p2 q Ref(GePairInputs(GePair(3.0, GeVector(pointer(p2), 3)), GeVector(pointer(q), 3), on))
                value, dq = Ref(NaN), fill(NaN, 3)
                GC.@preserve p2 q @test ccall(gpair_gradient, Cint, (Ref{GePairInputs}, Ref{Float64}, Ptr{Float64}),
                    inputs, value, dq) == 0
                @test value[] ≈ native(ge_pair, (3.0, p2), q, on) rtol = 1e-15
                @test dq ≈ (on ? 3.0 : 1.0) .* 2 .* p2 .* q rtol = 1e-15
            end
            # Past the tuple's vector: the bounds error.
            inputs = GC.@preserve p2 q Ref(GePairInputs(GePair(3.0, GeVector(pointer(p2), 2)), GeVector(pointer(q), 3), true))
            value, dq = Ref(-1.0), fill(7.0, 3)
            GC.@preserve p2 q @test ccall(gpair_gradient, Cint, (Ref{GePairInputs}, Ref{Float64}, Ptr{Float64}),
                inputs, value, dq) == 3
            @test value[] == -1.0 && dq == zeros(3)

            # A record of many leaves: the gradient against its closed form,
            # and every input as it was.
            gwide, gwide_gradient = Libdl.dlsym(handle, :gwide), Libdl.dlsym(handle, :gwide_gradient)
            q, d, t = [0.5, -1.25, 2.0], [1.5, 0.25, -0.75], ntuple(i -> 0.01 * i, 130)
            q0, d0 = copy(q), copy(d)
            inputs = GC.@preserve q d Ref(GeWideInputs(GeVector(pointer(q), 3), GeVector(pointer(d), 3), t))
            value, dq, out = Ref(NaN), fill(NaN, 3), Ref(NaN)
            GC.@preserve q d begin
                @test ccall(gwide_gradient, Cint, (Ref{GeWideInputs}, Ref{Float64}, Ptr{Float64}), inputs, value, dq) == 0
                @test ccall(gwide, Cint, (Ref{GeWideInputs}, Ref{Float64}), inputs, out) == 0
            end
            @test value[] === out[]
            @test value[] ≈ native(ge_wide, q, d, t) rtol = 1e-15
            @test dq ≈ 2 .* d .* q .* t[1] rtol = 1e-15
            @test q == q0 && d == d0 && inputs[].t === t

            check_index(handle)
        finally
            Libdl.dlclose(handle)
        end

        # `ge_index` alone, with `rk_cpp::uninitialized` kept out of line, as
        # a compiler may keep it in a large kernel (GCC's growth limits, or a
        # call it counts as cold): static Enzyme's type analysis then reads
        # both blocks' layout through the call.
        allocator = "template<class T> array<T> uninitialized(context& ctx, int64_t n) {"
        @test occursin(allocator, index)
        outlined = replace(index, allocator => "template<class T> RK_CPP_NOINLINE array<T> uninitialized(context& ctx, int64_t n) {")
        library = compile_entries(dir, "index", outlined)
        @test occursin(r"define [^\n]*@_ZN6rk_cpp13uninitializedIlEE", read(joinpath(dir, "index.ll"), String))
        handle = Libdl.dlopen(library)
        try
            check_index(handle)
        finally
            Libdl.dlclose(handle)
        end

        # The guarded previous-element read, in a translation unit of its own,
        # where clang inlines `rk_cpp::filled<double>`: against the closed
        # form, without and with a workspace.
        handle = Libdl.dlopen(compile_entries(dir, "guarded", guarded))
        try
            gg, gg_gradient = Libdl.dlsym(handle, :gg), Libdl.dlsym(handle, :gg_gradient)
            gg_gradient_ws = Libdl.dlsym(handle, :gg_gradient_ws)
            workspace = ccall(Libdl.dlsym(handle, :gg_workspace_new), Ptr{Cvoid}, ())
            for q in (Float64[], [1.5], [0.5, -1.0, 2.0, 0.25], collect(range(-1.5, 2.0; length = 11))),
                cumulative in (true, false)
                value, dq, primal = Ref(NaN), fill(NaN, length(q)), Ref(NaN)
                @test ccall(gg_gradient, Cint, (Ptr{Float64}, Int64, Bool, Ref{Float64}, Ptr{Float64}),
                    q, length(q), cumulative, value, dq) == 0
                @test ccall(gg, Cint, (Ptr{Float64}, Int64, Bool, Ref{Float64}), q, length(q), cumulative, primal) == 0
                @test value[] === primal[]
                @test value[] ≈ native(ge_guarded, q, cumulative) rtol = 1e-15
                @test value[] ≈ ge_guarded_value(q, cumulative) rtol = 1e-14
                @test dq ≈ ge_guarded_dq(q, cumulative) rtol = 1e-14
                for _ in 1:2
                    value_ws, dq_ws = Ref(NaN), fill(NaN, length(q))
                    @test ccall(gg_gradient_ws, Cint, (Ptr{Cvoid}, Ptr{Float64}, Int64, Bool, Ref{Float64}, Ptr{Float64}),
                        workspace, q, length(q), cumulative, value_ws, dq_ws) == 0
                    @test value_ws[] === value[] && dq_ws == dq
                end
            end
            ccall(Libdl.dlsym(handle, :gg_workspace_free), Cvoid, (Ptr{Cvoid},), workspace)
        finally
            Libdl.dlclose(handle)
        end
    end
end
end
