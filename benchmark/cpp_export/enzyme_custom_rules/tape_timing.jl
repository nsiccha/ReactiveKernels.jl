# Usage: julia --project=<env with ReactiveKernels> tape_timing.jl <dir>
# Writes the `cpp_source` exports that tape_timing.sh times, one registered
# scalar rule call per vector element:
# - <dir>/l1pe.cpp, a sum of `rk_log1pexp`, whose reverse reads one scalar
#   residual (the partial);
# - <dir>/affl.cpp, a sum of `rk_affine_logistic(lo, hi, q[i])`, whose reverse
#   reads three (the partials in lo, hi and u).
using ReactiveKernels, ReactiveKernelsCpp
@kernel tape_l1pe(q::Vector{Float64}) = begin
    y = begin
        v = 0.0
        for i in 1:length(q)
            v += ReactiveKernels.rk_log1pexp(q[i])
        end
        v
    end
end
@kernel tape_affl(q::Vector{Float64}, lo::Float64, hi::Float64) = begin
    y = begin
        v = 0.0
        for i in 1:length(q)
            v += ReactiveKernels.rk_affine_logistic(lo, hi, q[i])
        end
        v
    end
end
write(joinpath(only(ARGS), "l1pe.cpp"), cpp_source(tape_l1pe; want = :y, name = :l1pe))
write(joinpath(only(ARGS), "affl.cpp"), cpp_source(tape_affl; want = :y, name = :affl))
