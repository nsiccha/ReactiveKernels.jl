module CppFieldOwnershipTests

# Storage that only one name holds passes on at that name's last read
# (docs/src/cpp-workspace.md), field by field for a record: a helper that
# copies a borrowed window, writes rows into the copy and returns it in a
# tuple hands the copy on, and a caller that takes the field through a copy,
# directly or through a child kernel called with the whole tuple (as a
# resolved method's kernel calls its children), takes the storage itself
# (todo `0lwkvt2`, snag `emitted-entries-2c58c767`). Wherever the old storage
# could still be read, the copy stays: a field read twice, a field two
# children read, a record also read whole, an element access after the read,
# a read inside a loop. Each case's compiled values equal native evaluation.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source

# PreWarmupHMC's window update: write rows into a copy, return it in a tuple.
@traceable function push_rows(WX, NX, count)
    X = copy(WX)
    for b in 1:count
        for k in 1:size(NX, 2)
            X[b, k] = NX[b, k]
        end
    end
    (X, count)
end
@traceable function push_named(WX, NX, count)
    X = copy(WX)
    for b in 1:count
        X[b, 1] = NX[b, 1]
    end
    (rows = X, count = count)
end
@traceable take_copy(x) = copy(x)
@traceable record_total(p) = sum(p[1]) + p[2]

# Each field read once, in the body that binds the record.
@kernel field_direct(WX::Matrix{Float64}, NX::Matrix{Float64}, count::Int64) = begin
    result = begin
        p = push_rows(WX, NX, count)
        W = take_copy(p[1])
        (W, p[2] + 0.5)
    end
end
@kernel field_named(WX::Matrix{Float64}, NX::Matrix{Float64}, count::Int64) = begin
    result = begin
        p = push_named(WX, NX, count)
        W = take_copy(p.rows)
        (W, p.count + 0.5)
    end
end
@kernel field_destructured(WX::Matrix{Float64}, NX::Matrix{Float64}, count::Int64) = begin
    result = begin
        (X, c) = push_rows(WX, NX, count)
        W = take_copy(X)
        (W, c + 0.5)
    end
end

# Each statement a child kernel called with the whole record, as
# ReactiveKernelMethods' `resolved_kernel` lowers a method.
@kernel take_first(kp) = begin
    result = take_copy(kp[1])
end
@kernel take_second(kp) = begin
    result = kp[2] + 0.5
end
@kernel read_first(kp) = begin
    result = kp[1][1, 1]
end
const child_first = take_first
const child_second = take_second
const child_read_first = read_first
@kernel field_children(WX::Matrix{Float64}, NX::Matrix{Float64}, count::Int64) = begin
    result = begin
        kp = push_rows(WX, NX, count)
        W = child_first(kp)
        n = child_second(kp)
        (W, n)
    end
end

# The copy stays: field 1 is read again after the copy is written.
@kernel field_twice(WX::Matrix{Float64}, NX::Matrix{Float64}, count::Int64) = begin
    result = begin
        p = push_rows(WX, NX, count)
        W = take_copy(p[1])
        W[1, 1] = -1.0
        (W, p[1][1, 1])
    end
end
@kernel field_two_children(WX::Matrix{Float64}, NX::Matrix{Float64}, count::Int64) = begin
    result = begin
        kp = push_rows(WX, NX, count)
        W = child_first(kp)
        W[1, 1] = -1.0
        (W, child_read_first(kp))
    end
end
@kernel field_and_whole(WX::Matrix{Float64}, NX::Matrix{Float64}, count::Int64) = begin
    result = begin
        p = push_rows(WX, NX, count)
        W = take_copy(p[1])
        W[1, 1] = -1.0
        (W, record_total(p))
    end
end
@kernel element_after_read(WX::Matrix{Float64}, NX::Matrix{Float64}, count::Int64) = begin
    result = begin
        X = copy(WX)
        W = take_copy(X)
        X[1, 1] = -1.0
        (W, X[1, 1] + NX[1, 1] + count)
    end
end
@kernel field_in_loop(WX::Matrix{Float64}, NX::Matrix{Float64}, count::Int64) = begin
    result = begin
        p = push_rows(WX, NX, count)
        s = 0.0
        for i in 1:2
            W = take_copy(p[1])
            s += W[1, 1]
            W[1, 1] = -1.0
        end
        M = zeros(1, 1)
        M[1, 1] = s
        (M, s)
    end
end

# The copies each source keeps: the borrowed window's, and the field's where
# its storage may still be read.
const CASES = (field_direct = 1, field_named = 1, field_destructured = 1, field_children = 1,
               field_twice = 2, field_two_children = 2, field_and_whole = 2,
               element_after_read = 2, field_in_loop = 2)
const SPECS = (; field_direct, field_named, field_destructured, field_children, field_twice,
               field_two_children, field_and_whole, element_after_read, field_in_loop)

# The records of `cpp_header`: inputs `{matrix WX; matrix NX; int64_t count}`,
# outputs `{{double* data; int64_t capacity, rows, cols}; double item_2}`.
struct MatrixInput; data::Ptr{Float64}; rows::Int64; cols::Int64; end
struct Inputs; WX::MatrixInput; NX::MatrixInput; count::Int64; end
mutable struct Outputs; data::Ptr{Float64}; capacity::Int64; rows::Int64; cols::Int64; item_2::Float64; end
abi(x::Matrix{Float64}) = MatrixInput(pointer(x), size(x)...)

copies(source) = count("rk_cpp::copy(rk_context", source)

@testset "Portable C++ field-by-field storage" begin
    sources = Dict(name => cpp_source(SPECS[name]; want = :result, name, runtime = :portable)
                   for name in keys(CASES))
    for (name, kept) in pairs(CASES)
        @test (name, copies(sources[name])) == (name, kept)
    end

    compiler = Sys.which("c++")
    compiler === nothing && @test_skip "a C++17 compiler is needed for compiled field ownership"
    compiler === nothing || mktempdir() do dir
        file, library = joinpath(dir, "fields.cpp"), joinpath(dir, "fields." * Libdl.dlext)
        write(file, join(values(sources), "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            for name in keys(CASES), (rows, cols, count) in ((3, 2, 2), (4, 3, 4), (1, 1, 0))
                WX = reshape(collect(1.0:rows*cols), rows, cols)
                NX = -reshape(collect(1.0:rows*cols), rows, cols) ./ 4
                before = (copy(WX), copy(NX))
                expected = prepare(SPECS[name]; want = :result)(WX, NX, count)
                @test (WX, NX) == before
                n = length(expected[1])
                destination = fill(NaN, max(n, 1))
                outputs = Ref(Outputs(pointer(destination), length(destination), -1, -1, NaN))
                status = GC.@preserve WX NX destination ccall(Libdl.dlsym(handle, name), Cint,
                    (Ref{Inputs}, Ref{Outputs}), Inputs(abi(WX), abi(NX), count), outputs)
                @test (name, status) == (name, 0)
                @test (outputs[].rows, outputs[].cols) == size(expected[1])
                @test (name, destination[1:n]) == (name, vec(expected[1]))
                @test (name, outputs[].item_2) == (name, expected[2])
                # The inputs are read-only in the compiled call too.
                @test (WX, NX) == before
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
