using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsCpp, ReactiveKernelsPPL
using Enzyme, ADTypes, LogDensityProblems, Test, Libdl, SHA
import Eigen_jll

const CHECK = isempty(ARGS) ? mktempdir() : abspath(only(ARGS))
const PLUGIN = ENV["RK_CPP_ENZYME_PLUGIN"]
const BOOST = get(ENV, "RK_CPP_BOOST_INCLUDE", "")

# Test-only bridge from the emitter's recorded C ABI to a uniform pointer
# call. Model data are packed at each invocation, never placed in the source.
function bridge(entry, values)
    arrays, sizes, floats, integers = Any[], Int64[], Float64[], Int64[]
    function field(T, v)
        if T <: AbstractArray
            push!(arrays, v)
            a = "static_cast<const $(ReactiveKernelsCpp._cpp_type(eltype(T)))*>(arrays[$(length(arrays)-1)])"
            ns = String[]
            for n in size(v)
                push!(sizes, n); push!(ns, "sizes[$(length(sizes)-1)]")
            end
            return [a; ns]
        elseif T <: Union{Tuple,NamedTuple}
            return ["{" * join((only(field(fieldtype(T, i), v[i])) for i in 1:fieldcount(T)), ", ") * "}"]
        elseif T <: AbstractFloat
            push!(floats, v)
            return ["static_cast<$(ReactiveKernelsCpp._cpp_type(T))>(floats[$(length(floats)-1)])"]
        elseif T <: Integer
            push!(integers, v)
            return ["static_cast<$(ReactiveKernelsCpp._cpp_type(T))>(integers[$(length(integers)-1)])"]
        end
        error("unsupported fixture field $T")
    end
    function record(layout, v)
        if layout.T <: Union{Tuple,NamedTuple}
            return "{" * join((record(last(f), v[i]) for (i, f) in enumerate(layout.fields)), ", ") * "}"
        end
        parts = field(layout.T, v)
        layout.T <: AbstractArray ? "{" * join(parts, ", ") * "}" : only(parts)
    end
    if entry.record === nothing
        args = reduce(vcat, (field(i.T, values[i.port]) for i in entry.inputs); init=String[])
        setup = ""
        value_call = "$(entry.name)(" * join([args; "value"], ", ") * ")"
        gradient_call = "$(entry.name)_gradient(" * join([args; "value"; "gradient"], ", ") * ")"
    else
        layout = entry.record.inputs
        vs = Tuple(values[p] for p in entry.record.have)
        setup = "$(layout.cname) inputs = $(record(layout, vs));"
        output = entry.record.outputs
        value_call = "$(entry.name)(&inputs, &outputs)"
        gradient_call = "$(entry.name)_gradient(&inputs, value, gradient)"
        setup *= "\n$(output.cname) outputs = {};"
    end
    params = "const void** arrays, const int64_t* sizes, const double* floats, const int64_t* integers, double* value, double* gradient"
    result = entry.record === nothing ? "" : "if (!status) *value = outputs.$(first(only(entry.record.outputs.fields)));"
    code = """
    extern "C" int fixture_value($params) {
      $setup
      (void)gradient;
      int status = $value_call;
      $result
      return status;
    }
    extern "C" int fixture_gradient($params) {
      $setup
      return $gradient_call;
    }
    """
    (; code, arrays, sizes, floats, integers)
end

function compile_fixture(dir, entry, packed)
    mkpath(dir)
    file, ll, ell, bc, so = (joinpath(dir, "kernel" * ext) for ext in (".cpp", ".ll", ".e.ll", ".bc", ".so"))
    write(file, entry.source * "\n" * packed.code)
    write(joinpath(dir, "kernel.h"), cpp_header(entry))
    eigen = joinpath(Eigen_jll.artifact_dir,"include","eigen3")
    boost_flags = isempty(BOOST) ? `` : `-isystem $BOOST`
    run(`clang++-21 -std=c++17 -O2 -fPIC -fno-exceptions $boost_flags -isystem $eigen -S -emit-llvm $file -o $ll`)
    run(pipeline(`opt-21 -load-pass-plugin=$PLUGIN -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`;
        stderr=joinpath(dir, "enzyme.log")))
    run(`opt-21 -passes=default\<O2\> $ell -o $bc`)
    run(`clang++-21 -shared -fPIC $bc -o $so`)
    so
end

function compiled_call(handle, name, packed, u)
    pointers = Ptr{Cvoid}[pointer(a) for a in packed.arrays]
    value, gradient = Ref(NaN), fill(NaN, length(u))
    status = GC.@preserve packed pointers u ccall(Libdl.dlsym(handle, name), Cint,
        (Ptr{Ptr{Cvoid}}, Ptr{Int64}, Ptr{Float64}, Ptr{Int64}, Ref{Float64}, Ptr{Float64}),
        pointers, packed.sizes, packed.floats, packed.integers, value, gradient)
    status, value[], gradient
end

function validate_fixture(entry, handle, rk)
    data = entry_data(rk_bound_plan(rk))
    prob = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    for scale in (0.03, -0.07)
        u = [scale * (1 + mod(i, 5)) for i in 1:rk.model.layout.total]
        values = merge(data, (; unconstrained=u))
        packed = bridge(entry, values)
        before = deepcopy(values)
        expected, expected_gradient = LogDensityProblems.logdensity_and_gradient(prob, u)
        status, actual, _ = compiled_call(handle, :fixture_value, packed, u)
        @test status == 0
        @test actual ≈ expected rtol=2e-10 atol=2e-10
        gradient = zeros(length(u))
        for repeat in 1:2
            status, actual, gradient = compiled_call(handle, :fixture_gradient, packed, u)
            @test status == 0
            @test actual ≈ expected rtol=2e-10 atol=2e-10
            @test gradient ≈ expected_gradient rtol=2e-8 atol=2e-8
            @test isequal(values, before)
        end
        println("PARITY ncoords=", length(u), " value=", actual,
            " maximum_gradient_error=", maximum(abs.(gradient .- expected_gradient); init=0.0))
    end
end

function build_nonperiodic(cov, fixed, ngp, k, setting)
    nt, nc = ngp + 1, max(1, ngp - 3)
    d = (; step=collect(1.0:ngp), day=collect(1:nt), n_gp=ngp, n_centre=nc,
        hold_pos=min.(1:nt,ngp+1), centre_pos=collect(1:nc), k_gp=k, c_gp=setting,
        dom_lo=-setting, dom_hi=ngp+setting, y=0.3 .* sin.((1:nt)./5) .+ 0.1)
    interval = fixed ? Expr(:kw,:domain,:( (dom_lo,dom_hi) )) : Expr(:kw,:c,:c_gp)
    declaration = quote
        @brm d begin
            gp_step ~ 0 + hsgp(step; k=k_gp, $interval, cov=$(QuoteNode(cov)))
            gp_level = vcat(0.0,cumsum(gp_step))
            gp_path = gp_level[hold_pos]
            gp_rt = gp_path .- sum(gp_path[centre_pos])/n_centre
            sigma ~ Exponential(1)
            mu ~ 1 + offset(gp_rt)
            y .~ Normal.(mu,sigma)
        end
    end
    # Only the covariance family and fitted-vs-fixed model form vary in the
    # declaration. Every size and numerical setting is still a data field.
    f = Core.eval(@__MODULE__, :(d -> $declaration))
    RKBRMI(Base.invokelatest(f, d))
end

function run_integration()
    println("native Enzyme: ", Enzyme.dogfood_libenzyme())
    println("static plugin sha256: ", bytes2hex(sha256(read(PLUGIN))))
    for cov in (:exp_quad,:matern12,:matern32,:matern52), fixed in (false,true)
        name = string(cov, fixed ? "_domain" : "_fitted")
        println("CASE ", name); flush(stdout)
        first_rk = build_nonperiodic(cov,fixed,24,8,1.5)
        entry = cpp_entry(first_rk.model,rk_bound_plan(first_rk); want=:sampler,name=:hsgp_repro,gradient=:unconstrained)
        values = merge(entry_data(rk_bound_plan(first_rk)), (; unconstrained=zeros(first_rk.model.layout.total)))
        packed = bridge(entry,values)
        library = compile_fixture(joinpath(CHECK,"integration",name),entry,packed)
        handle = Libdl.dlopen(library)
        try
            validate_fixture(entry,handle,first_rk)
            for (n,k,setting) in ((7,3,2.1),(35,11,1.7))
                rk = build_nonperiodic(cov,fixed,n,k,setting)
                changed = cpp_entry(rk.model,rk_bound_plan(rk); want=:sampler,name=:hsgp_repro,gradient=:unconstrained)
                @test changed.source == entry.source
                @test bridge(changed,merge(entry_data(rk_bound_plan(rk)),(;unconstrained=zeros(rk.model.layout.total)))).code == packed.code
                validate_fixture(entry,handle,rk)
            end
        finally
            Libdl.dlclose(handle)
        end
        println("DONE ",name," source_bytes=",sizeof(entry.source)); flush(stdout)
    end
    # models.jl retains the reporter's three original declarations, including
    # the periodic positive control. Only the observation law is respelled, as
    # BRM 0.3.0 requires: `y .~ Normal.(mu, sigma)`.
    for (name,rk) in sort!(collect(HSGP_BUILDS); by=first)
        entry = cpp_entry(rk.model,rk_bound_plan(rk);want=:sampler,name=:hsgp_repro,gradient=:unconstrained)
        values = merge(entry_data(rk_bound_plan(rk)),(;unconstrained=zeros(rk.model.layout.total)))
        library = compile_fixture(joinpath(CHECK,"integration",name),entry,bridge(entry,values))
        handle = Libdl.dlopen(library)
        try
            validate_fixture(entry,handle,rk)
        finally
            Libdl.dlclose(handle)
        end
        println("ORIGINAL DONE ",name); flush(stdout)
    end
end

include("models.jl")
@testset "BRM HSGP C++ values, ordinary gradients and runtime inputs" run_integration()
