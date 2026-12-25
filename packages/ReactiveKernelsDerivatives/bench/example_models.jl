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
function density_of(kernel::KernelSpec)
    for name in (:posterior, :lp, :density, :logdensity, :log_posterior)
        try
            plan(kernel; want = (name,))
            return name
        catch
        end
    end
    only(kernel.want_names)
end
position_of(kernel::KernelSpec) = :unconstrained in kernel.have_names ? (:unconstrained,) :
    :q in kernel.have_names ? (:q,) : (first(kernel.have_names),)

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
        for build in filter(n -> occursin(r"^build_\w+$", string(n)), names(example; all = true))
            label = replace(string(build), r"^build_|_graph$" => "")
            try
                kernel = Base.invokelatest(getglobal(example, build))
                push!(models, Model("ReactiveKernelsPPLExamples", label, kernel, density_of(kernel), position_of(kernel), (;)))
            catch e
                push!(not_built, (label, first(sprint(showerror, e), 200)))
            end
        end
    end
    models, not_built
end
