# The kernels with a log density that the census goes through: those this
# repository already has, and the ones of `written_models.jl`.

using ReactiveKernels, ReactiveKernelsDistributionKernels
isdefined(@__MODULE__, :ReactiveKernelsPPLExamples) || @eval import ReactiveKernelsPPLExamples

struct Model
    group::String
    name::String
    kernel::KernelSpec
    want::Symbol
    active::Tuple{Vararg{Symbol}}
    types::NamedTuple
end

module TestDensities
const T = Float64
include("../test/densities.jl")
end

module Written
include("written_models.jl")
end

# The result to differentiate: the posterior where a model has several results.
# The empty name stands for "cannot tell".
function density_of(kernel::KernelSpec)
    for name in (:posterior, :lp, :density, :logdensity, :log_posterior)
        try
            plan(kernel; want = (name,))
            return name
        catch e
            e isa InterruptException && rethrow()
        end
    end
    length(kernel.want_names) == 1 ? only(kernel.want_names) : Symbol("")
end
# The parameters by their usual names, else the first input whose declared type is
# one of floating-point numbers.
const USUAL_NAMES = (:unconstrained, :q)
function position_of(kernel::KernelSpec)
    for name in USUAL_NAMES
        name in kernel.have_names && return (name,)
    end
    p = plan(kernel; want = (density_of(kernel),))
    T(v) = ReactiveKernels.valtype(v)
    at = findfirst(v -> T(v) <: AbstractFloat || T(v) <: AbstractArray{<:AbstractFloat}, collect(p.have))
    at === nothing ? () : (kernel.have_names[at],)
end

# The examples may be loaded without their package, so their files say where they are.
function examples_commit()
    for name in names(ReactiveKernelsPPLExamples; all = true)
        isdefined(ReactiveKernelsPPLExamples, name) && endswith(string(name), "Example") || continue
        example = getglobal(ReactiveKernelsPPLExamples, name)
        example isa Module || continue
        for build in filter(n -> startswith(string(n), "build_"), names(example; all = true))
            return commit_at(dirname(string(first(methods(getglobal(example, build))).file)))
        end
    end
    "no examples"
end

"All models, and the names of those that could not be built with the reason."
function example_models()
    models, not_built = Model[], Tuple{String,String}[]
    for d in TestDensities.DENSITIES
        push!(models, Model("test/densities.jl", string(d.name), d.kernel, :lp, (:q,), (;)))
    end
    for (name, kernel) in pairs(TestDensities.BRANCHING)
        push!(models, Model("test/densities.jl", string(name), kernel, :lp, (:q,), (;)))
    end
    for m in Written.WRITTEN, (spelling, kernel) in pairs(m.spellings)
        push!(models, Model("written_models.jl", string(m.name, " (", spelling, ")"), kernel, :lp, (:q,), (;)))
    end
    for name in sort!(names(ReactiveKernelsPPLExamples; all = true); by = string)
        isdefined(ReactiveKernelsPPLExamples, name) || continue
        example = getglobal(ReactiveKernelsPPLExamples, name)
        example isa Module && example !== ReactiveKernelsPPLExamples && endswith(string(name), "Example") || continue
        # Marked "not reviewed, do not build on this" where it is included.
        name === :PPLEightSchoolsExample && continue
        for build in filter(n -> occursin(r"^build_\w+$", string(n)), names(example; all = true))
            label = replace(string(build), r"^build_|_graph$" => "")
            try
                kernel = Base.invokelatest(getglobal(example, build))
                want = density_of(kernel)
                active = want === Symbol("") ? () : position_of(kernel)
                push!(models, Model("ReactiveKernelsPPLExamples", label, kernel, want, active, (;)))
            catch e
                e isa InterruptException && rethrow()
                push!(not_built, (label, first(sprint(showerror, e), 200)))
            end
        end
    end
    models, not_built
end
