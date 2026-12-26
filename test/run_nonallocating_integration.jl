using Pkg
include(joinpath(@__DIR__, "..", "deps", "source_dependencies.jl"))

# MutatingFunctions comes from the PPL examples' source pin
# (`rk_source_dependencies`), the revision every setup entrypoint uses.
const MUTATING_FUNCTIONS_REV = rk_source_pins()["MutatingFunctions"]["rev"]

root = normpath(joinpath(@__DIR__, ".."))
testfiles = [joinpath(@__DIR__, "test_nonallocating.jl"),
             joinpath(@__DIR__, "test_nonallocating_dense_arithmetic.jl"),
             joinpath(@__DIR__, "test_nonallocating_fresh_kernels.jl"),
             joinpath(@__DIR__, "test_nonallocating_module_literals.jl"),
             joinpath(@__DIR__, "test_nonallocating_symbol_invalidation.jl"),
             joinpath(@__DIR__, "test_unbound_names_nonallocating.jl"),
             joinpath(@__DIR__, "test_nonallocating_image_invalidation.jl"),
             joinpath(@__DIR__, "test_nonallocating_reduced_broadcasts.jl"),
             joinpath(@__DIR__, "test_nonallocating_gradient_lengths.jl"),
             joinpath(@__DIR__, "test_literal_broadcast_nonallocating.jl"),
             joinpath(@__DIR__, "test_literal_broadcast_nonallocating_ad.jl"),
             joinpath(@__DIR__, "test_declared_type_nonallocating.jl"),
             joinpath(@__DIR__, "test_zero_axis_plate_nonallocating.jl"),
             joinpath(@__DIR__, "test_nonallocating_init.jl"),
             joinpath(@__DIR__, "test_nonallocating_init_ad.jl"),
             joinpath(@__DIR__, "test_nonallocating_nested_products.jl"),
             joinpath(@__DIR__, "test_nonallocating_outer_products.jl"),
             joinpath(@__DIR__, "test_nonallocating_triangular_solves.jl"),
             joinpath(@__DIR__, "test_nonallocating_nested_buffers.jl"),
             joinpath(@__DIR__, "test_nonallocating_array_readers.jl"),
             joinpath(@__DIR__, "test_nonallocating_authored_forms.jl"),
             joinpath(@__DIR__, "test_nonallocating_scalar_products.jl"),
             joinpath(@__DIR__, "test_nonallocating_readonly_cells.jl"),
             joinpath(@__DIR__, "test_nonallocating_plate_lanes.jl"),
             joinpath(@__DIR__, "test_nonallocating_gathered_row_sums.jl"),
             joinpath(@__DIR__, "test_nonallocating_vec.jl"),
             joinpath(@__DIR__, "test_nonallocating_reshaped_columns.jl"),
             joinpath(@__DIR__, "test_nonallocating_nested_ownership.jl"),
             joinpath(@__DIR__, "test_nonallocating_immutable_cells.jl"),
             joinpath(@__DIR__, "test_nonallocating_mnist.jl"),
             joinpath(@__DIR__, "test_nonallocating_ad.jl"),
             joinpath(@__DIR__, "test_kernel_transform_table.jl"),
             joinpath(@__DIR__, "test_ad_workers.jl"),
             joinpath(@__DIR__, "test_nonallocating_retained_outputs.jl"),
             joinpath(@__DIR__, "test_nonallocating_inactive_plate_ad.jl"),
             joinpath(@__DIR__, "test_nonallocating_sweep_order.jl"),
             joinpath(@__DIR__, "test_nonallocating_sparse_product_ad.jl"),
             joinpath(@__DIR__, "test_nonallocating_nonfinite_ad.jl"),
             joinpath(@__DIR__, "test_nonallocating_repeated.jl"),
             joinpath(@__DIR__, "test_nonallocating_ownership.jl"),
             joinpath(@__DIR__, "test_nonallocating_wrapped_arrays.jl"),
             joinpath(@__DIR__, "test_owned_inputs.jl"),
             joinpath(@__DIR__, "test_nonallocating_helper_arrays.jl"),
             joinpath(@__DIR__, "test_nonallocating_kept_values.jl"),
             joinpath(@__DIR__, "test_nonallocating_loop_order.jl"),
             joinpath(@__DIR__, "test_nonallocating_loop_sizes.jl"),
             joinpath(@__DIR__, "test_nonallocating_plate_steps.jl"),
             joinpath(@__DIR__, "test_nonallocating_shared_cells.jl"),
             joinpath(@__DIR__, "test_nonallocating_throwing_exemplar.jl"),
             joinpath(@__DIR__, "test_nonallocating_exemplar_run.jl"),
             joinpath(@__DIR__, "test_nonallocating_plate_record.jl"),
             joinpath(@__DIR__, "test_nonallocating_plate_reverse.jl"),
             joinpath(@__DIR__, "test_scan_plate_nonallocating.jl"),
             joinpath(@__DIR__, "test_branch_regions_nonallocating.jl"),
             joinpath(@__DIR__, "test_scan_history_columns_nonallocating.jl"),
             joinpath(@__DIR__, "test_reductions_along_dimension.jl"),
             joinpath(@__DIR__, "test_reactive_nonallocating.jl"),
             joinpath(root, "packages", "ReactiveKernelsBatchingExamples",
                      "test", "test_batched_nonallocating.jl"),
             joinpath(@__DIR__, "test_joined_loops.jl"),
             joinpath(@__DIR__, "test_plate_direct_reads_nonallocating.jl"),
             # Last: it reruns all of test_stable_rewrites.jl, whose literal
             # negative controls fail on registered Enzyme (todo 0f0a3be),
             # and a failing file ends this loop.
             joinpath(@__DIR__, "test_stable_rewrites_nonallocating.jl")]

mktempdir() do env
    Pkg.activate(env)
    # test_batched_nonallocating.jl exercises the reverse-mode gradient path, so
    # the integration environment also needs the AD and benchmarking stack.
    # test_nonallocating_throwing_exemplar.jl and
    # test_nonallocating_plate_reverse.jl write `@rkppl` models.
    # test_stable_rewrites_nonallocating.jl runs test_stable_rewrites.jl, whose
    # BigFloat oracles call SpecialFunctions.
    Pkg.add(["DifferentiationInterface", "Enzyme", "BenchmarkTools",
             "StaticArrays", "SpecialFunctions"])
    Pkg.develop([PackageSpec(path = root); rk_source_dependencies()])
    # test_nonallocating_mnist.jl runs the real MNIST example graph. Julia 1.10
    # ignores [sources], so the nested example packages are developed by path,
    # and ReactiveKernelsPPL from an exact checkout of the commit
    # packages/Project.toml pins.
    Pkg.develop(path = joinpath(root, "packages",
                                "ReactiveKernelsDistributionKernels"))
    # test_kernel_transform_table.jl prints C++.
    Pkg.develop(path = joinpath(root, "packages", "ReactiveKernelsCpp"))
    Pkg.develop([rk_ppl_dependency()])
    Pkg.develop(path = joinpath(root, "packages", "ReactiveKernelsPPLExamples"))
    Pkg.instantiate()

    println("NONALLOCATING_DEP\tMutatingFunctions\t", MUTATING_FUNCTIONS_REV)
    julia = Base.julia_cmd()
    for testfile in testfiles
        run(`$julia --startup-file=no --check-bounds=yes --project=$env $testfile`)
    end
end
