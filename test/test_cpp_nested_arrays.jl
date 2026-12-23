module CppNestedArraysTests

using ReactiveKernels, Test, Libdl, Enzyme
using ReactiveKernels: cpp_source

@kernel packed_arrays(q::Vector{Float64}) = begin
    shifted = q .+ 1.0
    squared = q .* q
    return shifted, squared
end
@kernel nested_packed(q::Vector{Float64}) = begin
    pair = packed_arrays(q)
    result = sum(pair[1]) + sum(pair[2])
end

# The vector has singleton trailing axes, including in a slice. Both indices
# and extents remain runtime inputs to the same compiled source.
@kernel nested_column(q::Vector{Float64}, j::Int64) = begin
    result = sum(q[:, j])
end
@kernel nested_at(q::Vector{Float64}, i::Int64, j::Int64) = begin
    result = q[i, j]
end
@kernel nested_write(q::Vector{Float64}, j::Int64) = begin
    result = begin
        y = copy(q)
        y[end, j] = 4.0
        sum(y)
    end
end

@kernel nested_stack(q::Vector{Float64}, n::Int64, d::Int64) = begin
    rows = plate(1:n, Ref(q)) do i, q
        return q .* i
    end
    result = begin
        a = stack(rows; dims=d)
        # Position-sensitive checks of the row/column ordering, including
        # a whole column slice after stack.
        sum(a[:, 1]) + 3.0 * a[1, end]
    end
end
# A generator is collected first: vectors that a record holds, one per element.
@kernel nested_stack_generator(q::Vector{Float64}, n::Int64, d::Int64) = begin
    result = begin
        cells = [(; scale = 1.0 * i, row = q .* i) for i in 1:n]
        a = stack((c.row for c in cells); dims=d)
        sum(a[:, 1]) + 3.0 * a[1, end] + sum(c.scale for c in cells) +
            sum(stack(q .+ i for i in 1:n)[:, end])
    end
end
@kernel nested_ragged(n::Int64) = begin
    rows = plate(1:n) do i
        return fill(Float64(i), i)
    end
    result = sum(stack(rows))
end
@kernel nested_empty_width(n::Int64) = begin
    rows = plate(1:n) do i
        return zeros(0)
    end
    result = sum(stack(rows; dims=1))
end
@kernel nested_inactive(q::Vector{Float64}, n::Int64) = begin
    rows = plate(1:n, Ref(q)) do i, q
        return q .* i
    end
    result = isempty(rows) ? 0.0 : sum(stack(rows; dims=1))
end

# A cell can retain another nested array and records of arrays. Its scratch
# allocations must go away without freeing anything reachable from its result.
@kernel nested_records(q::Vector{Float64}, n::Int64) = begin
    records = plate(1:n, Ref(q)) do i, q
        scratch = q .* (i + 1)
        return (scratch .- q, q .* i .* i)
    end
    result = sum(sum(records[i][1]) + sum(records[i][2]) for i in 1:n; init=0.0)
end
@kernel nested_depth(q::Vector{Float64}, n::Int64) = begin
    groups = plate(1:n, Ref(q)) do i, q
        rows = plate(1:i, Ref(q)) do j, q
            return q .* j
        end
        return rows
    end
    result = sum(sum(stack(groups[i])) for i in 1:n; init=0.0)
end
@kernel nested_comprehension(q::Vector{Float64}, n::Int64) = begin
    result = begin
        rows = [q .* i for i in 1:n]
        isempty(rows) ? 0.0 : sum(stack(rows; dims=2))
    end
end
@kernel nested_views(q::Vector{Float64}, n::Int64) = begin
    rows = plate(1:n, Ref(q)) do i, q
        y = q .* i
        return view(y, 2:length(y))
    end
    result = isempty(rows) ? 0.0 : sum(stack(rows))
end
@kernel nested_alias(q::Vector{Float64}) = begin
    result = begin
        y = q .+ 1.0
        rows = [y]
        independent = copy(y)
        y[1] = 100.0
        rows[1][1] + independent[1]
    end
end
@kernel nested_view_rows(q::Vector{Float64}, n::Int64) = begin
    rows = plate(1:n, Ref(q)) do i, q
        return q .* i
    end
    result = begin
        tail = view(copy(rows), 2:n)
        sum(sum(tail[i]) for i in 1:length(tail); init=0.0)
    end
end
@kernel nested_array_sum(q::Vector{Float64}) = begin
    rows = [q, q]
    result = sum(sum(rows))
end
@kernel nested_vec(q::Vector{Float64}, n::Int64) = begin
    rows = plate(1:n, Ref(q)) do i, q
        return q .* i
    end
    result = isempty(rows) ? 0.0 : begin
        flat = vec(stack(rows; dims=1))
        sum(i * flat[i] for i in 1:length(flat); init=0.0)
    end
end
@kernel nested_vec_alias(q::Vector{Float64}) = begin
    result = begin
        a = stack([q, q])
        flat = vec(a)
        independent = copy(flat)
        flat[1] = 100.0
        a[1, 1] + independent[1]
    end
end
@traceable nested_pair(x) = [x, x*x]
@kernel nested_broadcast(q::Vector{Float64}) = begin
    rows = nested_pair.(q)
    result = isempty(rows) ? 0.0 : sum(stack(rows))
end
@kernel nested_replace(q::Vector{Float64}, n::Int64) = begin
    result = begin
        rows = [q]
        for i in 1:n
            rows[1] = q .* i
        end
        sum(rows[1])
    end
end

const ENTRIES = ((:nested_packed, nested_packed, (:q,)),
    (:nested_column, nested_column, (:q, :j)),
    (:nested_at, nested_at, (:q, :i, :j)),
    (:nested_write, nested_write, (:q, :j)),
    (:nested_stack, nested_stack, (:q, :n, :d)),
    (:nested_stack_generator, nested_stack_generator, (:q, :n, :d)),
    (:nested_ragged, nested_ragged, (:n,)),
    (:nested_empty_width, nested_empty_width, (:n,)),
    (:nested_inactive, nested_inactive, (:q, :n)),
    (:nested_records, nested_records, (:q, :n)),
    (:nested_depth, nested_depth, (:q, :n)),
    (:nested_comprehension, nested_comprehension, (:q, :n)),
    (:nested_views, nested_views, (:q, :n)),
    (:nested_view_rows, nested_view_rows, (:q, :n)),
    (:nested_vec, nested_vec, (:q, :n)),
    (:nested_vec_alias, nested_vec_alias, (:q,)),
    (:nested_alias, nested_alias, (:q,)),
    (:nested_broadcast, nested_broadcast, (:q,)))

@testset "C++ nested array storage, tuple packing and stack" begin
    sources = Dict(name => string(cpp_source(k; have, want=:result, name, runtime=:portable))
                   for (name, k, have) in ENTRIES)
    # A C++ std::vector of vectors copies the inner arrays; that would lose
    # the authored alias. Only the portable runtime has this storage model.
    @test_throws ReactiveKernels.CppEmissionError cpp_source(nested_alias; want=:result, runtime=:exceptions)
    # This valid Julia mutation needs allocation escape tracking across the
    # loop. Refuse it instead of freeing the array retained in rows[1].
    @test prepare(nested_replace; want=:result)([1.0], 3) == 3.0
    @test_throws ReactiveKernels.CppEmissionError cpp_source(nested_replace; want=:result, runtime=:portable)
    @test prepare(nested_array_sum; want=:result)([1.0, 2.0]) == 6.0
    @test_throws ReactiveKernels.CppEmissionError cpp_source(nested_array_sum; want=:result, runtime=:portable)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "compiled checks need a C++17 compiler"
        return
    end
    mktempdir() do dir
        file, library = joinpath(dir, "nested.cpp"), joinpath(dir, "nested." * Libdl.dlext)
        write(file, join(values(sources), "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -Wall -Werror $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            out = Ref(NaN)
            call_q(name, q) = ccall(Libdl.dlsym(handle, name), Cint,
                (Ptr{Float64}, Int64, Ref{Float64}), q, length(q), out)
            call_qn(name, q, n) = ccall(Libdl.dlsym(handle, name), Cint,
                (Ptr{Float64}, Int64, Int64, Ref{Float64}), q, length(q), n, out)
            call_qnd(name, q, n, d) = ccall(Libdl.dlsym(handle, name), Cint,
                (Ptr{Float64}, Int64, Int64, Int64, Ref{Float64}), q, length(q), n, d, out)
            call_n(name, n) = ccall(Libdl.dlsym(handle, name), Cint, (Int64, Ref{Float64}), n, out)
            for q in (Float64[], [0.2], [-0.5, 0.7, 1.3, -2.0])
                @test call_q(:nested_packed, q) == 0
                @test out[] ≈ prepare(nested_packed; want=:result)(q)
                @test call_q(:nested_broadcast, q) == 0
                @test out[] ≈ prepare(nested_broadcast; want=:result)(q)
                @test call_qn(:nested_column, q, 1) == 0
                @test out[] == sum(q)
                @test call_qn(:nested_column, q, 0) == 3
                @test call_qn(:nested_column, q, 2) == 3
                for n in (0, 1, 3, 17)
                    for (name, k) in ((:nested_inactive, nested_inactive),
                        (:nested_records, nested_records), (:nested_depth, nested_depth),
                        (:nested_comprehension, nested_comprehension), (:nested_views, nested_views),
                        (:nested_view_rows, nested_view_rows), (:nested_vec, nested_vec))
                        @test call_qn(name, q, n) == 0
                        @test out[] ≈ prepare(k; want=:result)(q, n)
                    end
                end
                if !isempty(q)
                    before = copy(q)
                    @test call_qn(:nested_write, q, 1) == 0
                    @test out[] == prepare(nested_write; want=:result)(q, 1)
                    @test q == before
                    @test call_qn(:nested_write, q, 2) == 3
                    @test call_q(:nested_alias, q) == 0
                    @test out[] == prepare(nested_alias; want=:result)(q) == 100.0 + (q[1] + 1.0)
                    @test call_q(:nested_vec_alias, q) == 0
                    @test out[] == prepare(nested_vec_alias; want=:result)(q) == 100.0 + q[1]
                    @test call_qnd(:nested_at, q, length(q), 1) == 0
                    @test out[] == q[end]
                    @test call_qnd(:nested_at, q, 1, 2) == 3
                    for n in (1, 4, 17), d in (1, 2)
                        @test call_qnd(:nested_stack, q, n, d) == 0
                        @test out[] ≈ prepare(nested_stack; want=:result)(q, n, d)
                    end
                    @test call_qnd(:nested_stack_generator, q, 3, 1) == 0
                    @test out[] ≈ prepare(nested_stack_generator; want=:result)(q, 3, 1)
                    @test call_qnd(:nested_stack_generator, q, 0, 1) != 0
                    @test call_qnd(:nested_stack, q, 0, 1) != 0
                    @test call_qnd(:nested_stack, q, 1, 3) != 0
                end
            end
            for n in (1, 3, 17)
                @test call_n(:nested_empty_width, n) == 0
                @test out[] == 0.0
            end
            @test call_n(:nested_empty_width, 0) != 0
            @test call_n(:nested_ragged, 3) != 0
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "Ordinary native and static Enzyme through nested arrays" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang, opt = Sys.which("clang++-21"), Sys.which("opt-21")
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    cases = ((:nested_inactive, nested_inactive), (:nested_records, nested_records),
             (:nested_depth, nested_depth), (:nested_views, nested_views),
             (:nested_view_rows, nested_view_rows), (:nested_vec, nested_vec))
    sources = [cpp_source(k; want=:result, name, runtime=:portable, gradient=:q) for (name, k) in cases]
    mktempdir() do dir
        file, ll, ell, bc, library = (joinpath(dir, "nested" * ext) for ext in
            (".cpp", ".ll", ".e.ll", ".bc", "." * Libdl.dlext))
        write(file, join(sources, "\n"))
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
        run(`$opt -passes=default\<O2\> $ell -o $bc`)
        run(`$clang -shared -fPIC $bc -o $library`)
        handle = Libdl.dlopen(library)
        try
            for (name, k) in cases
                native = prepare(k; want=:result)
                fg = Libdl.dlsym(handle, Symbol(name, :_gradient))
                for n in (0, 1, 5), q in (Float64[], [0.2], [-0.5, 0.7, 1.3])
                    native_dq = zero(q)
                    Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                        Enzyme.Duplicated(q, native_dq), Enzyme.Const(n))
                    before, value, dq = copy(q), Ref(NaN), fill(NaN, length(q))
                    @test ccall(fg, Cint, (Ptr{Float64}, Int64, Int64, Ref{Float64}, Ptr{Float64}),
                        q, length(q), n, value, dq) == 0
                    @test value[] ≈ native(q, n)
                    @test dq ≈ native_dq atol=1e-12
                    @test q == before
                end
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end # module
