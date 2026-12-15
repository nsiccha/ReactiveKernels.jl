module CppMatrixBroadcastTests

using ReactiveKernels, Test, Libdl, Enzyme

@kernel matrix_sum(A, B) = result = A .+ B
@kernel matrix_fused(A, B) = result = (A .+ B) .* (A .- 2 .* B)
@kernel matrix_checked(A, B) = result = log.(A) .+ sqrt.(B)
@kernel matrix_mask(A, B) = result = A .> B
@traceable matrix_recorded_sum(A, B) = A .+ B
@kernel matrix_recorded(A, B) = result = matrix_recorded_sum(A, B)
@traceable matrix_shared_element(x, A) = x + sum(A)
@kernel matrix_shared(A, B) = result = matrix_shared_element.(A, Ref(B))
@traceable matrix_read_element(i, A) = A[i]
@kernel matrix_ordered(A, B, values) = result = matrix_read_element.(A, Ref(values)) .+ log.(B)
@kernel matrix_loss(A, B, active::Bool) = result = active ? sum((A .+ B) .^ 2) : 7.0
@kernel matrix_ragged(lengths::Vector{Int64}, x::Float64) = begin
    result = begin
        total = 0.0
        for n in lengths
            A = zeros(n, 2)
            total += sum(A .+ x)
        end
        total
    end
end

# Authored plates follow the same axes and visit cells in the same order as
# dotted calls, including when a shared array has unrelated dimensions.
@kernel plate_checked(A, B) = begin
    result = plate(A, B) do a, b
        log(a) + sqrt(b)
    end
end
@kernel plate_shared(A, B) = begin
    result = plate(A, Ref(B)) do a, table
        a + table[1, 1]
    end
end
@kernel plate_ordered(A, B, values) = begin
    result = plate(A, B, Ref(values)) do i, b, v
        v[i] + log(b)
    end
end
@kernel plate_squared_sum(A, B) = begin
    squares = plate(A, B) do a, b
        (a + b)^2
    end
    result = sum(squares)
end
@kernel plate_loss(A, B, active::Bool) = result = active ? plate_squared_sum(A, B) : 7.0
@kernel plate_squares(A) = begin
    pieces = plate(A) do a
        a * a
    end
    result = sum(pieces)
end
@kernel plate_ragged(lengths::Vector{Int64}, x::Float64) = begin
    result = begin
        total = 0.0
        for n in lengths
            total += plate_squares(fill(x, n, 2))
        end
        total
    end
end

# C layouts from cpp_header: matrix results retain both runtime extents.
struct MatrixInput{T}
    data::Ptr{T}
    rows::Int64
    cols::Int64
end
struct VectorInput{T}
    data::Ptr{T}
    length::Int64
end
struct PairInputs{A,B}
    A::A
    B::B
end
struct MatrixOutput{T}
    data::Ptr{T}
    capacity::Int64
    rows::Int64
    cols::Int64
end
abi(x::Matrix) = MatrixInput(pointer(x), size(x)...)
abi(x::Vector) = VectorInput(pointer(x), length(x))
abi(x::Number) = x
function call_entry(pointer, input::I, output::O) where {I,O}
    result = Ref(output)
    status = ccall(pointer, Cint, (Ref{I}, Ref{O}), input, result)
    status, result[]
end
function matrix_call(pointer, A, B, output; capacity=length(output), query=false)
    GC.@preserve A B output begin
        call_entry(pointer, PairInputs(abi(A), abi(B)),
               MatrixOutput(query ? Ptr{eltype(output)}(C_NULL) : Base.pointer(output), capacity, -7, -9))
    end
end

const CASES = (
    (:mm, matrix_sum, Matrix{Float64}, Matrix{Float64}),
    (:mv, matrix_sum, Matrix{Float64}, Vector{Float64}),
    (:vm, matrix_sum, Vector{Float64}, Matrix{Float64}),
    (:ms, matrix_sum, Matrix{Float64}, Float64),
    (:sm, matrix_sum, Float64, Matrix{Float64}),
    (:mixed, matrix_sum, Matrix{Float32}, Matrix{Float64}),
    (:integers, matrix_sum, Matrix{Int64}, Matrix{Int64}),
    (:fused, matrix_fused, Matrix{Float64}, Matrix{Float64}),
    (:checked, matrix_checked, Matrix{Float64}, Matrix{Float64}),
    (:mask, matrix_mask, Matrix{Float64}, Matrix{Float64}),
    (:shared, matrix_shared, Matrix{Float64}, Matrix{Float64}),
    (:recorded, matrix_recorded, Matrix{Float64}, Matrix{Float64}),
    (:plate, plate_checked, Matrix{Float64}, Matrix{Float64}),
    (:plate_shared, plate_shared, Matrix{Float64}, Matrix{Float64}),
)

@testset "Matrix broadcast shapes and fused evaluation" begin
    sources = [cpp_source(spec; want=:result, name=Symbol(:mb_, name),
                          types=(; A=TA, B=TB), runtime=:portable)
               for (name, spec, TA, TB) in CASES]
    # Rank fixes the number of loops; data extents never replicate their bodies.
    @test count(r"for \(int64_t rk_broadcast_index", sources[8]) == 2
    @test count(r"auto rk_broadcast_output[^=]*= rk_cpp::filled_matrix", sources[8]) == 1
    plate_source = sources[findfirst(c -> first(c) === :plate, CASES)]
    @test count(r"for \(int64_t rk_plate_index", plate_source) == 2
    @test count(r"auto rk_plate_output[^=]*= rk_cpp::filled_matrix", plate_source) == 1
    @test all(s -> !occursin("throw ", s), sources)

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for compiled matrix broadcasts"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "matrix.cpp"), joinpath(dir, "matrix." * Libdl.dlext)
            write(file, join(sources, "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                ptrs = Dict(name => Libdl.dlsym(handle, Symbol(:mb_, name)) for (name, _, _, _) in CASES)
                shapes = (((2, 3), (2, 3)), ((3, 4), (1, 4)), ((3, 4), (3, 1)),
                          ((3, 1), (1, 4)), ((1, 4), (3, 1)), ((1, 1), (4, 3)),
                          ((0, 3), (1, 3)), ((1, 3), (0, 3)), ((3, 0), (3, 1)),
                          ((3, 1), (3, 0)), ((0, 0), (1, 1)), ((1, 1), (0, 0)),
                          ((17, 29), (1, 29)))
                for (sa, sb) in shapes
                    A = reshape(collect(1.0:prod(sa)), sa)
                    B = reshape(collect(2.0:(prod(sb) + 1)), sb)
                    for (name, spec) in ((:mm, matrix_sum), (:fused, matrix_fused),
                                         (:checked, matrix_checked), (:mask, matrix_mask),
                                         (:recorded, matrix_recorded), (:plate, plate_checked))
                        expected = prepare(spec; want=:result)(A, B)
                        out = zeros(eltype(expected), length(expected))
                        before_A, before_B = copy(A), copy(B)
                        status, result = matrix_call(ptrs[name], A, B, out)
                        @test status == 0
                        @test (result.rows, result.cols) == size(expected)
                        @test reshape(out, size(expected)) ≈ expected
                        @test A == before_A && B == before_B
                        status, result = matrix_call(ptrs[name], A, B, out; query=true, capacity=0)
                        @test status == 0
                        @test (result.rows, result.cols) == size(expected)
                        if !isempty(out)
                            fill!(out, 1)
                            status, result = matrix_call(ptrs[name], A, B, out; capacity=length(out)-1)
                            @test status == 6
                            @test all(==(1), out) && (result.rows, result.cols) == (-7, -9)
                        end
                    end
                    @test cpp_source(matrix_sum; want=:result, name=:mb_mm, runtime=:portable,
                                     types=(; A=typeof(A), B=typeof(B))) == sources[1]
                end
                for (name, A, B) in ((:mv, ones(3, 4), [2.0, 3.0, 4.0]),
                                    (:mv, ones(1, 4), [2.0, 3.0, 4.0]),
                                    (:vm, [2.0, 3.0, 4.0], ones(1, 4)),
                                    (:mv, ones(0, 4), [2.0]),
                                    (:vm, Float64[], ones(1, 4)),
                                    (:ms, ones(3, 4), 2.0), (:sm, 2.0, ones(3, 0)),
                                    (:mixed, ones(Float32, 3, 1), fill(2.0, 1, 4)),
                                    (:integers, fill(typemax(Int64), 3, 1), ones(Int64, 1, 4)))
                    expected = A .+ B
                    out = zeros(eltype(expected), length(expected))
                    status, result = matrix_call(ptrs[name], A, B, out)
                    @test status == 0
                    @test (result.rows, result.cols) == size(expected)
                    @test reshape(out, size(expected)) == expected
                end
                A, B = ones(2, 3), fill(2.0, 4, 5)
                out = zeros(6)
                status, result = matrix_call(ptrs[:shared], A, B, out)
                @test status == 0 && (result.rows, result.cols) == size(A)
                @test reshape(out, size(A)) == A .+ sum(B)
                status, result = matrix_call(ptrs[:plate_shared], A, B, out)
                @test status == 0 && (result.rows, result.cols) == size(A)
                @test reshape(out, size(A)) == A .+ B[1, 1]
                # Julia checks axes before element calls, including empty axes.
                for (sa, sb) in (((2, 3), (3, 2)), ((2, 3), (2, 4)),
                                 ((0, 3), (2, 3)), ((0, 3), (1, 4)))
                    A, B = fill(-1.0, sa), fill(-1.0, sb)
                    @test_throws DimensionMismatch A .+ B
                    out = fill(-99.0, 12)
                    for name in (:checked, :plate)
                        status, result = matrix_call(ptrs[name], A, B, out)
                        @test status == 1
                        @test all(==(-99.0), out) && (result.rows, result.cols) == (-7, -9)
                    end
                end
                A, B = [1.0 -1.0; 2.0 3.0], ones(2, 2)
                out = fill(-99.0, 4)
                status, result = matrix_call(ptrs[:checked], A, B, out)
                @test status == 4
                @test all(==(-99.0), out) && (result.rows, result.cols) == (-7, -9)
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

const FORMS = ((name="broadcast", loss=matrix_loss, ordered=matrix_ordered, ragged=matrix_ragged),
               (name="plate", loss=plate_loss, ordered=plate_ordered, ragged=plate_ragged))

@testset "Matrix $(form.name) errors, ragged calls and ordinary reverse" for form in FORMS
    native = prepare(form.loss; want=:result)
    fixtures = [(reshape(collect(1.0:(m*n)), m, n), collect(1.0:k), active)
                for (m, n, k) in ((0, 3, 1), (3, 0, 3), (3, 1, 3), (3, 4, 3), (3, 4, 1), (1, 4, 3))
                for active in (false, true)]
    # The inactive arm must not even validate the unselected broadcast axes.
    push!(fixtures, (ones(2, 3), ones(4), false))
    derivatives = map(fixtures) do (A, B, active)
        dA, dB = zero(A), zero(B)
        Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                        Enzyme.Duplicated(A, dA), Enzyme.Duplicated(B, dB), Enzyme.Const(active))
        if active
            terms = 2 .* (A .+ B)
            @test dA ≈ (size(A, 1) == 1 ? sum(terms; dims=1) : terms)
            @test dB ≈ (length(B) == 1 ? [sum(terms)] : vec(sum(terms; dims=2)))
        else
            @test iszero(dA) && iszero(dB)
        end
        (dA, dB)
    end

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for compiled matrix broadcasts"
    else
        source = cpp_source(form.loss; want=:result, name=:mb_loss, runtime=:portable,
                            types=(; A=Matrix{Float64}, B=Vector{Float64}, active=Bool))
        source *= cpp_source(form.ordered; want=:result, name=:mb_ordered, runtime=:portable,
                             types=(; A=Matrix{Int64}, B=Matrix{Float64}, values=Vector{Float64}))
        source *= cpp_source(form.ragged; want=:result, name=:mb_ragged, runtime=:portable)
        driver = raw"""
        extern "C" double mb_objective(double* A, int64_t m, int64_t n, double* B, int64_t k, bool active) {
          mb_loss_inputs in = {{A, m, n}, {B, k}, active};
          mb_loss_outputs out = {-99.0};
          return mb_loss(&in, &out) == 0 ? out.rk_result : -99.0;
        }
        extern "C" int mb_error_order(int64_t* A, double* B, double* values, double* out) {
          mb_ordered_inputs in = {{A, 2, 2}, {B, 2, 2}, {values, 1}};
          mb_ordered_outputs result = {{out, 4, -7, -9}};
          return mb_ordered(&in, &result);
        }
        """
        mktempdir() do dir
            file, library = joinpath(dir, "matrix.cpp"), joinpath(dir, "matrix." * Libdl.dlext)
            write(file, source * driver)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                objective = Libdl.dlsym(handle, :mb_objective)
                for (A, B, active) in fixtures
                    before_A, before_B = copy(A), copy(B)
                    @test ccall(objective, Cdouble, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64, Bool),
                                A, size(A, 1), size(A, 2), B, length(B), active) ≈ native(A, B, active)
                    @test A == before_A && B == before_B
                end
                order = Libdl.dlsym(handle, :mb_error_order)
                # Element fusion and column order determine which error occurs first.
                for (A, B) in (([1 1; 1 99], [1.0 -1.0; 1.0 1.0]),
                               ([1 99; 1 1], [1.0 1.0; -1.0 1.0]))
                    @test_throws DomainError prepare(form.ordered; want=:result)(A, B, [1.0])
                    out = fill(-99.0, 4)
                    @test ccall(order, Cint, (Ptr{Int64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
                                A, B, [1.0], out) == 4
                    @test all(==(-99.0), out)
                end
                ragged = Libdl.dlsym(handle, :mb_ragged)
                for lengths in (Int64[], [0, 1, 0, 7], [3, 0, 101])
                    result = Ref(-99.0)
                    @test ccall(ragged, Cint, (Ptr{Int64}, Int64, Cdouble, Ref{Cdouble}),
                                lengths, length(lengths), 2.0, result) == 0
                    @test result[] == prepare(form.ragged; want=:result)(lengths, 2.0)
                end
            finally
                Libdl.dlclose(handle)
            end

            plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
            clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
            opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
            if isempty(plugin) || clang === nothing || opt === nothing
                @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
            else
                reverse_driver = raw"""
                extern "C" { extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*, ...); }
                extern "C" void mb_reverse(double* A, double* dA, int64_t m, int64_t n,
                                           double* B, double* dB, int64_t k, bool active) {
                  __enzyme_autodiff((void*)mb_objective, enzyme_dup, A, dA, enzyme_const, m,
                                    enzyme_const, n, enzyme_dup, B, dB, enzyme_const, k, enzyme_const, active);
                }
                """
                write(file, source * driver * reverse_driver)
                primal, reverse = joinpath(dir, "primal.ll"), joinpath(dir, "reverse.bc")
                run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $file -o $primal`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme $primal -o $reverse`)
                run(`$clang -O2 -shared -fPIC $reverse -o $library`)
                handle = Libdl.dlopen(library)
                try
                    reverse_ptr = Libdl.dlsym(handle, :mb_reverse)
                    for ((A, B, active), (expected_A, expected_B)) in zip(fixtures, derivatives)
                        before_A, before_B, dA, dB = copy(A), copy(B), zero(A), zero(B)
                        ccall(reverse_ptr, Cvoid,
                              (Ptr{Float64}, Ptr{Float64}, Int64, Int64, Ptr{Float64}, Ptr{Float64}, Int64, Bool),
                              A, dA, size(A, 1), size(A, 2), B, dB, length(B), active)
                        @test dA ≈ expected_A && dB ≈ expected_B
                        @test A == before_A && B == before_B
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

@testset "Matrix $(form.name) inside the exception runtime" for form in FORMS
    source = cpp_source(form.ragged; want=:result, name=:mb_ragged_exceptions,
                        runtime=:exceptions)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for compiled matrix broadcasts"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "matrix.cpp"), joinpath(dir, "matrix." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                ragged = Libdl.dlsym(handle, :mb_ragged_exceptions)
                for lengths in (Int64[], [0, 1, 0, 7], [3, 0, 101])
                    @test ccall(ragged, Cdouble, (Ptr{Int64}, Int64, Cdouble),
                                lengths, length(lengths), 2.0) ==
                          prepare(form.ragged; want=:result)(lengths, 2.0)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end # module
