# The tests that need the optional MutatingFunctions extension, in an
# environment of their own that has it:
#
#     julia packages/ReactiveKernels/test/run_nonallocating_integration.jl [files, parts and options]
#
# `run_files.jl` explains the arguments. If the active project already has
# MutatingFunctions, the files run in it and nothing is installed. With `--here`
# they run in this process, without the forced bounds checks of the full run.
include("run_files.jl")

const FILES = [
    "test_nonallocating.jl",
    "test_nonallocating_dense_arithmetic.jl",
    "test_nonallocating_throwing_arms.jl",
    "test_nonallocating_fresh_kernels.jl",
    "test_nonallocating_module_literals.jl",
    "test_nonallocating_symbol_invalidation.jl",
    "test_unbound_names_nonallocating.jl",
    "test_nonallocating_image_invalidation.jl",
    "test_nonallocating_reduced_broadcasts.jl",
    "test_nonallocating_gradient_lengths.jl",
    "test_nonallocating_new_arrays.jl",
    "test_nonallocating_new_array_types.jl",
    "test_literal_broadcast_nonallocating.jl",
    "test_literal_broadcast_nonallocating_ad.jl",
    "test_declared_type_nonallocating.jl",
    "test_zero_axis_plate_nonallocating.jl",
    "test_nonallocating_init.jl",
    "test_nonallocating_init_ad.jl",
    "test_nonallocating_nested_products.jl",
    "test_nonallocating_outer_products.jl",
    "test_nonallocating_triangular_solves.jl",
    "test_nonallocating_nested_buffers.jl",
    "test_nonallocating_array_readers.jl",
    "test_nonallocating_matrix_hcat.jl",
    "test_nonallocating_scan_readers.jl",
    "test_nonallocating_authored_forms.jl",
    "test_nonallocating_scalar_products.jl",
    "test_nonallocating_readonly_cells.jl",
    "test_nonallocating_plate_lanes.jl",
    "test_nonallocating_shared_plate_programs.jl",
    "test_nonallocating_gathered_row_sums.jl",
    "test_nonallocating_grouped_sums.jl",
    "test_nonallocating_single_element.jl",
    "test_nonallocating_vec.jl",
    "test_nonallocating_reshaped_columns.jl",
    "test_nonallocating_nested_ownership.jl",
    "test_nonallocating_immutable_cells.jl",
    "test_nonallocating_mnist.jl",
    "test_nonallocating_ad.jl",
    "test_kernel_transform_table.jl",
    "test_ad_workers.jl",
    "test_nonallocating_retained_outputs.jl",
    "test_nonallocating_inactive_plate_ad.jl",
    "test_nonallocating_sweep_order.jl",
    "test_nonallocating_sparse_product_ad.jl",
    "test_nonallocating_array_kinds.jl",
    "test_nonallocating_nonfinite_ad.jl",
    "test_nonallocating_repeated.jl",
    "test_nonallocating_ownership.jl",
    "test_nonallocating_wrapped_arrays.jl",
    "test_owned_inputs.jl",
    "test_nonallocating_helper_arrays.jl",
    "test_nonallocating_kept_values.jl",
    "test_nonallocating_loop_order.jl",
    "test_nonallocating_loop_sizes.jl",
    "test_nonallocating_let_blocks.jl",
    "test_nonallocating_comprehension_calls.jl",
    "test_nonallocating_dotted_stores.jl",
    "test_nonallocating_marked_loops.jl",
    "test_nonallocating_plate_steps.jl",
    "test_nonallocating_shared_cells.jl",
    "test_cell_dotted_sums.jl",
    "test_fit_slopes.jl",
    "test_nonallocating_throwing_exemplar.jl",
    "test_nonallocating_exemplar_run.jl",
    "test_nonallocating_plate_record.jl",
    "test_nonallocating_plate_reverse.jl",
    "test_scan_plate_nonallocating.jl",
    "test_branch_regions_nonallocating.jl",
    "test_scan_history_columns_nonallocating.jl",
    "test_nonallocating_scan_elements.jl",
    "test_reductions_along_dimension.jl",
    "test_reactive_nonallocating.jl",
    "../../ReactiveKernelsBatchingExamples/test/test_batched_nonallocating.jl",
    "test_joined_loops.jl",
    "test_nonallocating_bound_loops.jl",
    "test_plate_direct_reads_nonallocating.jl",
    "test_stable_rewrites_nonallocating.jl",
]
# These count the methods a first call compiles, so no other file runs before them. The last one
# calls gradients at new lengths, where registered Enzyme can write outside of an array
# (`fixtures/enzyme_new_lengths.jl`), so no other file runs after it.
const OWN_PROCESS = ("test_nonallocating_fresh_kernels.jl", "test_nonallocating_exemplar_run.jl",
                     "test_nonallocating_sweep_order.jl", "test_nonallocating_gradient_lengths.jl")
@assert OWN_PROCESS ⊆ basename.(FILES)
const TEST_FLAGS = `--check-bounds=yes`
const DEFAULT_FLAGS = `--check-bounds=auto`
const FILES_PER_PROCESS = 8
# Forced bounds checks keep every loop scalar, so the check for vector code
# needs a run without them.
const VECTOR_CHECK = "test_nonallocating.jl:a materialize step reads unextruded operands"
# These run without them only: what registered Enzyme does to a loop can depend on them.
const WITHOUT_FORCED_CHECKS = ("test_fit_slopes.jl",)
@assert WITHOUT_FORCED_CHECKS ⊆ basename.(FILES)

const HERE = "--here" in ARGS
const ARGUMENTS = filter(!=("--here"), ARGS)
const OPTIONS = RunFiles.options(ARGUMENTS)
choose(arguments) = RunFiles.choose(arguments, FILES; dir = @__DIR__)
const CHOSEN = RunFiles.shard(choose(ARGUMENTS), OPTIONS.shard)

if HERE
    @eval using MutatingFunctions, ReactiveKernels
    RunFiles.run("non-allocating", CHOSEN; into = RunFiles.own_module, OPTIONS.stop)
    exit()
end

using Pkg
include(joinpath(@__DIR__, "..", "..", "..", "deps", "source_dependencies.jl"))

const PACKAGES = ("DifferentiationInterface", "Enzyme", "BenchmarkTools", "StaticArrays", "SpecialFunctions",
                  "LogExpFunctions")
function install()
    root = normpath(joinpath(@__DIR__, "..", "..", ".."))
    # test_batched_nonallocating.jl exercises the reverse-mode gradient path, so
    # the integration environment also needs the AD and benchmarking stack.
    # test_nonallocating_throwing_exemplar.jl and
    # test_nonallocating_plate_reverse.jl write `@rkppl` models.
    # test_stable_rewrites_nonallocating.jl runs test_stable_rewrites.jl, whose
    # BigFloat oracles call SpecialFunctions.
    # test_nonallocating_scan_elements.jl loads LogExpFunctions by its own name.
    Pkg.add(collect(PACKAGES))
    # MutatingFunctions comes from the PPL examples' source pin, the revision
    # every setup entrypoint uses.
    Pkg.develop([PackageSpec(path = joinpath(root, "packages", "ReactiveKernels")); rk_source_dependencies()])
    # test_nonallocating_mnist.jl runs the real MNIST example graph. Julia 1.10
    # ignores [sources], so the nested example packages are developed by path,
    # and ReactiveKernelsPPL from an exact checkout of the commit
    # packages/Project.toml pins.
    Pkg.develop(path = joinpath(root, "packages",
                                "ReactiveKernelsDistributionKernels"))
    # test_kernel_transform_table.jl prints C++.
    Pkg.develop(path = joinpath(root, "packages", "ReactiveKernelsCpp"))
    # test_nonallocating_nested_products.jl writes a JAX module.
    Pkg.develop(path = joinpath(root, "packages", "ReactiveKernelsJAX"))
    Pkg.develop([rk_ppl_dependency()])
    Pkg.develop(path = joinpath(root, "packages", "ReactiveKernelsPPLExamples"))
    Pkg.instantiate()
    println("NONALLOCATING_DEP\tMutatingFunctions\t", rk_source_pins()["MutatingFunctions"]["rev"])
end

julia(flags) = `$(Base.julia_cmd()) --startup-file=no $flags --project=$(Base.active_project())`

function run_all()
    alone(c) = basename(c.path) in OWN_PROCESS
    unforced(c) = basename(c.path) in WITHOUT_FORCED_CHECKS
    processes = [[([c], TEST_FLAGS) for c in CHOSEN if alone(c)];
                 [(collect(part), TEST_FLAGS) for part in Iterators.partition(filter(c -> !alone(c) && !unforced(c), CHOSEN), FILES_PER_PROCESS)];
                 [([c], DEFAULT_FLAGS) for c in CHOSEN if unforced(c)]]
    vector = only(choose([VECTOR_CHECK]))
    runs_it(c) = c.path == vector.path && (isempty(c.words) || RunFiles.matches(c.words, only(vector.words)))
    any(runs_it, CHOSEN) && push!(processes, ([vector], DEFAULT_FLAGS))
    foreach(((chosen, _),) -> RunFiles.report("queued", chosen), processes)

    # The tests need the packages built for `--check-bounds=yes`.
    run(`$(julia(TEST_FLAGS)) -e 'using Pkg; Pkg.precompile()'`)
    bad = String[]
    for (i, (chosen, flags)) in enumerate(processes)
        names = RunFiles.failures(chosen; OPTIONS.stop) do arguments
            `$(julia(flags)) $(@__FILE__) --here $arguments`
        end
        append!(bad, flags == DEFAULT_FLAGS ? names .* " without forced bounds checks" : names)
        if !isempty(bad) && OPTIONS.stop
            foreach(((chosen, _),) -> RunFiles.report("skipped", chosen), processes[i+1:end])
            break
        end
    end
    isempty(bad) || error("failed files: " * join(bad, ", "))
end

# An environment that already has what these files load is used as it is.
if all(name -> haskey(Pkg.project().dependencies, name),
       ("MutatingFunctions", "ReactiveKernelsPPL", "ReactiveKernelsPPLExamples", PACKAGES...))
    run_all()
else
    mktempdir() do env
        # Installing would also build every package without those flags.
        withenv("JULIA_PKG_PRECOMPILE_AUTO" => "0") do
            Pkg.activate(env)
            install()
        end
        run_all()
    end
end
