# Julia 1.10.12, Enzyme cba2113d, libEnzyme 80686675 (LLVM 15).
# Ordinary reverse of sum over a concrete tuple of Float64 and Bool
# succeeds at 32 terms, then throws IllegalTypeAnalysisException in
# _foldl_impl at 33. No ReactiveKernels or DifferentiationInterface calls.
import Enzyme

function mixed_sum(x, ::Val{N}) where {N}
    terms = ntuple(i -> i == 2 || i == 6 ? false : i * x[1], Val(N))
    sum(terms)
end

for n in (32, 33, 42)
    x = [0.2]
    dx = zero(x)
    @show n mixed_sum(x, Val(n)) Base.promote_op(mixed_sum, typeof(x), Val{n})
    Enzyme.autodiff(Enzyme.Reverse, mixed_sum, Enzyme.Active,
                    Enzyme.Duplicated(x, dx), Enzyme.Const(Val(n)))
    @show dx
    @assert dx == [sum(1:n) - 2 - 6]
end
