# Usage: julia --project=<env with ReactiveKernels> tape_timing.jl <dir>
# Writes <dir>/l1pe.cpp, the `cpp_source` export of a sum of `rk_log1pexp`
# over a vector: one registered scalar rule call per element, whose reverse
# reads one scalar residual (the partial). tape_timing.sh times its gradient.
using ReactiveKernels
@kernel tape_l1pe(q::Vector{Float64}) = begin
    y = begin
        v = 0.0
        for i in 1:length(q)
            v += ReactiveKernels.rk_log1pexp(q[i])
        end
        v
    end
end
write(joinpath(only(ARGS), "l1pe.cpp"), cpp_source(tape_l1pe; want = :y, name = :l1pe))
