module CppGatheredRowSumsTests

# `cpp_source` lowers the gathered row sum `vec(sum(A .* table[k, :]; dims=2))`
# that the plan rewrite recognizes for every target (`_lane_fuse_gathered_sums`,
# src/lane_sources.jl) as one loop over the rows that reads each table row in
# place (`_cpp_call` of a `_GatheredRowSum`, src/cpp_arrays.jl). Each kernel is
# compiled with the portable runtime, whose aggregate records take matrices,
# and compared with the native `prepare` of the same kernel on toy data: an
# empty index, one row, ragged groups, sizes that broadcast, sizes that do not
# (a DimensionMismatch, status 1) and entries outside the table (a bounds
# error, status 3). The static Enzyme gradient of the exported loop matches
# Enzyme's of the native kernel.

using ReactiveKernels, Test, Libdl, Enzyme

# Each row reads its group's coefficients: the `vec`, n-by-1 matrix and
# `dropdims` forms, the gathered rows first, the product on its own line and
# a Float32 operand. Gathered rows that another value also reads stay a
# matrix gather `table[k, :]`, which C++ does not translate yet.
@kernel gathered_vec(A::Matrix{Float64}, table::Matrix{Float64}, k::Vector{Int64}) = begin
    rows = table[k, :]
    result = vec(sum(A .* rows; dims=2))
end
@kernel gathered_matrix(A::Matrix{Float64}, table::Matrix{Float64}, k::Vector{Int64}) = begin
    rows = table[k, :]
    result = sum(rows .* A; dims=2)
end
@kernel gathered_dropdims(A::Matrix{Float64}, table::Matrix{Float64}, k::Vector{Int64}) = begin
    rows = table[k, :]
    product = A .* rows
    result = dropdims(sum(product; dims=2); dims=2)
end
@kernel gathered_mixed(A::Matrix{Float32}, table::Matrix{Float64}, k::Vector{Int32}) = begin
    rows = table[k, :]
    result = vec(sum(A .* rows; dims=2))
end
# A density over the field, as BayesianRegressionModels' grouped HSGP term
# feeds one: a scalar result.
@kernel gathered_total(A::Matrix{Float64}, table::Matrix{Float64}, k::Vector{Int64},
                       w::Vector{Float64}) = begin
    rows = table[k, :]
    value = vec(sum(A .* rows; dims=2))
    result = sum(w .* value)
end
# Integer operands: Julia's products wrap, where C++'s signed overflow is
# undefined, so the loop translates only the native loop's float types.
@kernel gathered_integer(A::Matrix{Int64}, table::Matrix{Int64}, k::Vector{Int64}) = begin
    rows = table[k, :]
    result = vec(sum(A .* rows; dims=2))
end

const KERNELS = ((gathered_vec, :gathered_vec), (gathered_matrix, :gathered_matrix),
                 (gathered_dropdims, :gathered_dropdims), (gathered_mixed, :gathered_mixed),
                 (gathered_total, :gathered_total))

# Aggregate records of the portable runtime (`cpp_header`).
struct VectorIn{T}; data::Ptr{T}; length::Int64; end
struct MatrixIn{T}; data::Ptr{T}; rows::Int64; cols::Int64; end
struct VectorOut{T}; data::Ptr{T}; capacity::Int64; length::Int64; end
struct MatrixOut{T}; data::Ptr{T}; capacity::Int64; rows::Int64; cols::Int64; end
struct Record1{A}; a::A; end
struct Record3{A,B,C}; a::A; b::B; c::C; end
struct Record4{A,B,C,D}; a::A; b::B; c::C; d::D; end
matrix_in(a) = MatrixIn(pointer(a), size(a)...)
vector_in(v) = VectorIn(pointer(v), length(v))
function aggregate(fn, inputs, outputs)
    ri, ro = Ref(inputs), Ref(outputs)
    status = ccall(fn, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), ri, ro)
    status, ro[].a
end

const PREPARED = IdDict{Any,Any}()
native(spec, args...) = get!(() -> prepare(spec; want = :result), PREPARED, spec)(args...)
status_of(err) = err isa BoundsError ? 3 : err isa DimensionMismatch ? 1 : rethrow(err)
# The C++ loop adds a row's products in order from zero, as the native loop
# does; Base may reassociate the sum of a one-row product.
agrees(actual, expected) = size(actual) == size(expected) && typeof(actual) === typeof(expected) &&
    isapprox(actual, expected; rtol = 8eps(eltype(expected)), atol = 0)

# `A`, `table` and `k` for a table of `groups` rows and `columns` columns.
operand(n, columns, T = Float64) = T.(reshape(sin.(1:n * columns) .+ 0.1, n, columns))
table_of(groups, columns) = reshape(collect(0.5 .+ 0.1 .* (1:groups * columns)), groups, columns)
function cases()
    G, K = 4, 3
    table = table_of(G, K)
    ragged = [3, 1, 3, 3, 2, 1, 3, 4, 3]
    list = Any[
        ("no rows", operand(0, K), table, Int64[]),
        ("one row", operand(1, K), table, [2]),
        ("ragged groups", operand(9, K), table, ragged),
        ("one group", operand(5, K), table, fill(4, 5)),
        ("one entry for every row", operand(5, K), table, [3]),
        ("one operand row for every entry", operand(1, K), table, ragged),
        ("one table column", operand(9, K), table_of(G, 1), ragged),
        ("one operand column", operand(9, 1), table, ragged),
        ("no columns", operand(9, 0), table_of(G, 0), ragged),
        ("an empty table", operand(0, K), table_of(0, K), Int64[]),
        ("more rows than entries", operand(10, K), table, ragged),
        ("fewer rows than entries", operand(8, K), table, ragged),
        ("other columns", operand(9, K + 1), table, ragged),
        ("an entry past the table", operand(9, K), table, [ragged[1:end-1]; G + 1]),
        ("an entry before the table", operand(9, K), table, [0; ragged[2:end]]),
        ("an entry past an empty table", operand(1, K), table_of(0, K), [1]),
        ("an entry past a table without columns", operand(1, 0), table_of(G, 0), [G + 1]),
        ("an entry past the table at sizes that differ", operand(3, K), table, [1, G + 1]),
    ]
    list
end

function call(handle, name, A, table, k, w)
    fn = Libdl.dlsym(handle, name)
    buffer = fill(-99.0, 64)
    GC.@preserve A table k w buffer begin
        if name === :gathered_total
            status, value = aggregate(fn, Record4(matrix_in(A), matrix_in(table), vector_in(k), vector_in(w)),
                                      Record1(0.0))
            return status, value
        elseif name === :gathered_matrix
            status, out = aggregate(fn, Record3(matrix_in(A), matrix_in(table), vector_in(k)),
                                    Record1(MatrixOut(pointer(buffer), 64, -1, -1)))
            return status, status == 0 ? reshape(buffer[1:out.rows * out.cols], out.rows, out.cols) : nothing
        else
            status, out = aggregate(fn, Record3(matrix_in(A), matrix_in(table), vector_in(k)),
                                    Record1(VectorOut(pointer(buffer), 64, -1)))
            return status, status == 0 ? buffer[1:out.length] : nothing
        end
    end
end

@testset "C++ reads gathered rows in place for a row sum" begin
    sources = Dict(name => cpp_source(spec; want = :result, name, runtime = :portable) for (spec, name) in KERNELS)
    # One loop over the table's rows: no gather, slice or broadcast copies them.
    for (name, src) in sources
        @test occursin("row_sum_table_row", src)
        @test !occursin("gather_positions", src)
        @test !occursin("slice_extent", src)
    end
    @test_throws CppEmissionError cpp_source(gathered_integer; want = :result, runtime = :portable)

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        mktempdir() do dir
            source = joinpath(dir, "gathered_row_sums.cpp")
            library = joinpath(dir, "gathered_row_sums." * Libdl.dlext)
            write(source, join(values(sources), "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $source -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (label, A, table, k) in cases(), (spec, name) in KERNELS
                    w = cos.(1:size(A, 1))
                    args = spec === gathered_mixed ? (Float32.(A), table, Int32.(k)) :
                           spec === gathered_total ? (A, table, k, w) : (A, table, k)
                    expected = try
                        native(spec, args...)
                    catch err
                        err isa Union{BoundsError,DimensionMismatch} || rethrow()
                        err
                    end
                    status, value = call(handle, name, args[1], args[2], args[3], w)
                    ok = expected isa Exception ? status == status_of(expected) :
                         status == 0 && agrees(value, expected)
                    ok || @info "C++ and native differ" label name expected status value
                    @test ok
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# Ordinary reverse through the loop: the static Enzyme gradient of the
# portable export matches Enzyme's of the native kernel, which reads the same
# rows in place (`_lane_gathered_sum`). Each row's cotangent goes into the
# table row it read.
@testset "Ordinary reverse through a gathered row sum" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
    else
        source = cpp_source(gathered_total; want = :result, name = :gathered_total, runtime = :portable)
        driver = raw"""
        extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
        static double total_loss(const double* A, const double* W, const int64_t* k, const double* w,
                                 int64_t n, int64_t columns, int64_t groups, int64_t m) {
          gathered_total_inputs in = {{A, n, columns}, {W, groups, columns}, {k, m}, {w, n}};
          gathered_total_outputs out = {};
          return gathered_total(&in, &out) ? 1e300 : out.rk_result;
        }
        extern "C" void total_reverse(const double* A, double* dA, const double* W, double* dW,
                                      const int64_t* k, const double* w, int64_t n, int64_t columns,
                                      int64_t groups, int64_t m) {
          __enzyme_autodiff((void*)total_loss, enzyme_dup, A, dA, enzyme_dup, W, dW, enzyme_const, k,
                            enzyme_const, w, enzyme_const, n, enzyme_const, columns, enzyme_const, groups,
                            enzyme_const, m);
        }
        """
        mktempdir() do dir
            file, primal, reverse, library = (joinpath(dir, name) for name in
                ("driver.cpp", "primal.ll", "reverse.bc", "reverse." * Libdl.dlext))
            write(file, source * "\n" * driver)
            run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $file -o $primal`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme $primal -o $reverse`)
            run(`$clang -O2 -shared -fPIC $reverse -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (label, A, table, k) in cases()
                    size(A, 1) == length(k) && size(A, 2) == size(table, 2) &&
                        all(in(axes(table, 1)), k) || continue
                    w = cos.(1:size(A, 1))
                    dA, dtable = zero(A), zero(table)
                    Enzyme.autodiff(Enzyme.Reverse, prepare(gathered_total; want = :result), Enzyme.Active,
                                    Enzyme.Duplicated(A, dA), Enzyme.Duplicated(table, dtable),
                                    Enzyme.Const(k), Enzyme.Const(w))
                    cA, ctable = zero(A), zero(table)
                    ccall(Libdl.dlsym(handle, :total_reverse), Cvoid,
                          (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Int64}, Ptr{Float64},
                           Int64, Int64, Int64, Int64),
                          A, cA, table, ctable, k, w, size(A, 1), size(A, 2), size(table, 1), length(k))
                    ok = cA ≈ dA && ctable ≈ dtable
                    ok || @info "C++ and native gradients differ" label cA dA ctable dtable
                    @test ok
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
