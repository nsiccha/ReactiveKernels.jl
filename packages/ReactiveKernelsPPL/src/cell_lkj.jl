# LKJ factors are joint cell latents: one matrix and one triangular coordinate
# block per index. Reuse the joint-geometry lowering, retained vine transform,
# and RK distribution graph; data-sized iterations remain runtime loops.
struct _CellLKJ{K,E,U}
    K::K
    eta::E
    uplo::U
end

@traceable function _cell_lkj_extent(K, uplo)
    K isa Integer && !(K isa Bool) && K >= 1 || throw(ArgumentError(
        "LKJCholesky dimension must be a positive integer, got $(repr(K))"))
    uplo in ('L', 'U') || throw(ArgumentError(
        "LKJCholesky uplo must be 'L' or 'U', got $(repr(uplo))"))
    return Int(K)
end

@kernel _cell_lkj_constrain(u, shape, K, eta, uplo) = begin
    width = shape[1]
    count = length(u)
    z = u
    diagonal = _ppl_lkj_logdiagonal(z, width, count)
    value = if uplo == 'U'
        _ppl_lkj_upper(z, diagonal, width, count)
    else
        _ppl_lkj_lower(z, diagonal, width, count)
    end
    return value
end

function _cell_lkj_unconstrain(value, shape, K, eta, uplo)
    return lkj_chol_unconstrain(uplo == 'U' ? permutedims(value) : value, shape[1])
end

@kernel _cell_lkj_logjac(u, shape, K, eta, uplo) = begin
    z = u
    weights = _ppl_lkj_weights(shape[1], length(u))
    return _ppl_lkj_logjac(z, weights)
end

@kernel _cell_lkj_density(value, K, eta, uplo) = begin
    # The LKJ density depends on the diagonal, the same for either triangle.
    # K=1 is the point mass at [1], with no free coordinates.
    lp = if isfinite(eta) && eta > 0
        if K == 1
            0.0
        else
            DistributionKernelSources.lkj_corr_cholesky(Float64(eta)).logpdf(value)
        end
    else
        -Inf
    end
    return lp
end

# The latent prior has the original coordinates available. Reading log(diag(L))
# would discard their finite log scale once a factor entry underflows.
@kernel _cell_lkj_coordinate_density(u, K, eta, uplo) = begin
    lp = if isfinite(eta) && eta > 0
        if K == 1
            0.0
        else
            diagonal = _ppl_lkj_logdiagonal(u, K, length(u))
            normalizer = _ppl_lkj_normalizer(K, Float64(eta))
            normalizer + _ppl_lkj_logdiagonal_logprior(diagonal, K, Float64(eta))
        end
    else
        -Inf
    end
    return lp
end

function sampling_geometry(::Type{_CellLKJ}, args, shape)
    width = Expr(:call, GlobalRef(@__MODULE__, :_cell_lkj_extent), args[1], args[3])
    return ParameterGeometry((width, width), :($width * ($width - 1) ÷ 2);
        support = :cholesky_corr, constrain = _cell_lkj_constrain,
        unconstrain = _cell_lkj_unconstrain, logjac = _cell_lkj_logjac)
end
sampling_distribution_graph(::Type{_CellLKJ}, args::Tuple) = _cell_lkj_density
