# Native Enzyme Reverse through a product of a bound `SparseMatrixCSC` and a
# model vector (snag `bound-sparse-fac-e7696401`). Runs only through
# `test/run_nonallocating_integration.jl`, beside `test_nonallocating_ad.jl`,
# because it needs the unregistered MutatingFunctions weak dependency.
#
# The non-allocating product step calls `mul!(cache, A, x)` with the bound
# matrix as a hidden constant operand, so the call reaches Enzyme's sparse
# `mul!` rule. RK keeps that call (the primal has no defect): how the rule is
# handed the matrix is Enzyme's to get right, and these checks pin the result.
using ReactiveKernels
using MutatingFunctions
using DifferentiationInterface
using LinearAlgebra
using SparseArrays
import Enzyme
using Test

const NASP_AD_BACKEND = AutoEnzyme(mode = Enzyme.Reverse)

@kernel nasp_window_poisson(theta::Vector{Float64}, t, M, y) = begin
    daily = exp.(theta[1] .+ theta[2] .* t)
    rate = M * daily .+ 0.1
    score = sum(y .* log.(rate) .- rate)
end

@testset "reverse through a bound sparse factor times a model vector" begin
    # The reported shape: a 170 x 295 window matrix, seven stored entries a row.
    T, N = 295, 170
    t = collect(range(0.0, 1.0; length = T))
    dense = [k <= d < k + 7 ? 1.0 : 0.0 for k in 1:N, d in 1:T]
    stored = sparse(dense)
    y = Float64[mod(17 * i, 61) for i in 1:N]
    theta = [0.3, 0.2]
    reference(th) = sum(y .* log.(dense * exp.(th[1] .+ th[2] .* t) .+ 0.1) .-
                        (dense * exp.(th[1] .+ th[2] .* t) .+ 0.1))
    function program(M; nonallocating)
        plain = prepare(nasp_window_poisson; have = (:theta, :t, :M, :y),
                        want = :score, bound = (; t, M, y))
        nonallocating ? prepare_nonallocating(plain, theta) : plain
    end
    differentiated(kernel) = prepare_ad(kernel, NASP_AD_BACKEND, theta; active = :theta)
    na_dense = program(dense; nonallocating = true)
    na_sparse = program(stored; nonallocating = true)
    df_sparse = program(stored; nonallocating = false)
    ad_na_dense, ad_df_sparse = differentiated(na_dense), differentiated(df_sparse)
    # Vacuity guard: the sparse program multiplies in a product step.
    @test any(op -> op isa ReactiveKernels._MatMulStep, na_sparse.callables)
    # In the non-allocating program the matrix reaches the product step in one
    # tuple with the step's active cache. Registered Enzyme (0.13.221) rejects
    # that shape with an `EnzymeRuntimeActivityError`; Enzyme dogfood
    # differentiates it, and from repair `constant_rule_arguments` on hands the
    # sparse `mul!` rule the matrix as `Const`.
    repaired = isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:constant_rule_arguments)
    ad_na_sparse = repaired ? differentiated(na_sparse) : nothing
    g_dense, g_sparse, g_dataflow = similar(theta), similar(theta), similar(theta)
    for th in (theta, [-0.4, 1.1], theta)
        v_dense, _ = ad_value_and_gradient!(ad_na_dense, g_dense, th)
        v_dataflow, _ = ad_value_and_gradient!(ad_df_sparse, g_dataflow, th)
        @test na_dense(th) ≈ reference(th) rtol = 1e-13
        @test na_sparse(th) ≈ reference(th) rtol = 1e-13
        @test df_sparse(th) ≈ reference(th) rtol = 1e-13
        @test v_dense ≈ reference(th) rtol = 1e-13
        @test v_dataflow ≈ v_dense rtol = 1e-13
        @test g_dataflow ≈ g_dense rtol = 1e-12
        if repaired
            v_sparse, _ = ad_value_and_gradient!(ad_na_sparse, g_sparse, th)
            # (a) the sparse spelling has the dense spelling's value and
            # gradient, and (c) the non-allocating and dataflow programs agree.
            @test v_sparse ≈ v_dense rtol = 1e-13
            @test g_sparse ≈ g_dense rtol = 1e-12
            @test v_sparse ≈ v_dataflow rtol = 1e-13
            @test g_sparse ≈ g_dataflow rtol = 1e-12
        else
            @test_skip false # needs Enzyme's repair :constant_rule_arguments
        end
    end
    dense_bytes = @allocated ad_value_and_gradient!(ad_na_dense, g_dense, theta)
    println("NONALLOCATING_AD_ALLOC\tsparse_product_dense\t", dense_bytes)
    @test dense_bytes <= 64
    if repaired
        sparse_bytes = @allocated ad_value_and_gradient!(ad_na_sparse, g_sparse, theta)
        println("NONALLOCATING_AD_ALLOC\tsparse_product_sparse\t", sparse_bytes)
        # (b) The sparse gradient allocates no more than the dense one. From
        # `constant_rule_arguments` on the rule no longer gets a zero shadow
        # of the matrix per gradient. Without repair
        # `const_origin_rule_arguments` it still copies the matrix in its
        # forward pass (`copy(A)`, 21,824 B here), because a later write into
        # the program's caches sets the rule's `overwritten` flag for it; the
        # repair keeps that flag clear for the `Const` matrix.
        if Enzyme.has_dogfood_repair(:const_origin_rule_arguments)
            @test sparse_bytes <= dense_bytes
        else
            @test_broken sparse_bytes <= dense_bytes
        end
    else
        @test_skip false # needs Enzyme's repair :constant_rule_arguments
    end
end
