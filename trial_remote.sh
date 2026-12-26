# The test files that both sides of the trial merge can affect. $1: core or nonallocating. Runs in the root of the checkout.
set -u
export OPENBLAS_NUM_THREADS=1
echo "host $(hostname) commit $(git rev-parse HEAD) $(julia --version) core $(grep -m1 '^version' Project.toml)"
case $1 in
core)
  julia --startup-file=no --project=. deps/source_dependencies.jl &&
  julia --startup-file=no --project=. -e 'using Pkg; Pkg.instantiate()' &&
  julia --startup-file=no --project=. -e 'using Pkg; Pkg.test(; test_args = ["test_prepare_into", "test_batched_destinations", "test_precompiled_type_queries", "test_bound_statistics", "test_bound_statistics_narrow_rows", "test_guarded_bound_statistics"], julia_args = ["--check-bounds=yes"])'
  ;;
nonallocating)
  julia --startup-file=no test/run_nonallocating_integration.jl test_nonallocating test_nonallocating_single_element test_nonallocating_throwing_arms test_nonallocating_marked_loops test_nonallocating_gathered_row_sums test_nonallocating_vec test_joined_loops test_nonallocating_ownership test_declared_type_nonallocating
  ;;
esac
code=$?
echo "tests of $1 ended with exit code $code"
exit $code
