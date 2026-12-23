module CppSlicesUnsignedTests

# Slices, comprehensions, vector literals, plates over tuples, static type
# queries, `zero` of arrays, the size of a vector, and 64- and 32-bit unsigned
# integers in `cpp_source`
# (src/cpp_arrays.jl, src/cpp_loops.jl, src/cpp_calls.jl). Each emitted kernel
# is compiled and compared with the native `prepare` of the same kernel, in
# both runtimes where the exception runtime's ABI supports the types, errors
# included: a Julia exception is the status its runtime documents.

using ReactiveKernels, Test, Libdl, Enzyme
using LinearAlgebra: dot

# Kernels of the forms an RNG and a NUTS step write.
@kernel gap_column(a::Matrix{Float64}, j::Int64) = begin result = sum(a[:, j]) end
@kernel gap_comprehension(v::Vector{Float64}) = begin result = sum([x * 2 for x in v]) end
@kernel gap_element_type(v::Vector{Float64}) = begin result = zeros(eltype(v), length(v)) end
@kernel gap_zero_vector(v::Vector{Float64}) = begin result = zero(v) end
@kernel gap_vector_size(v::Vector{Float64}) = begin result = size(v, 1) end
@kernel gap_unsigned_local(a::Int64) = begin result = Float64(UInt64(a) >> 11) end
@kernel gap_unsigned_literal(a::Int64) = begin result = Float64(0x9e3779b97f4a7c15 >> 11) * a end
@kernel gap_unsigned_rem(a::Int64) = begin result = Float64((a % UInt64) >> 11) end
@kernel gap_logical_shift(a::Int64) = begin result = xor(a, a >>> 30) end
@kernel gap_unsigned_input(a::UInt64) = begin result = Float64(a >> 11) end

# Vector slices and their bounds.
@kernel vec_range(v::Vector{Float64}, i::Int64, j::Int64) = begin result = v[i:j] end
@kernel vec_colon(v::Vector{Float64}) = begin result = v[:] end
@kernel vec_tail(v::Vector{Float64}) = begin result = v[2:end] end
@kernel vec_getindex(v::Vector{Float64}, i::Int64, j::Int64) = begin result = getindex(v, i:j) end
# A slice is a fresh array: writing it leaves its source unchanged.
@kernel vec_fresh(v::Vector{Float64}) = begin
    result = begin
        c = v[:]
        for k in eachindex(c)
            c[k] = 0.0
        end
        sum(v) - sum(c)
    end
end

# Comprehensions.
@kernel comp_vector(v::Vector{Float64}) = begin result = [x * 2 for x in v] end
@kernel comp_typed(n::Int64) = begin result = Float64[i * i for i in 1:n] end
@kernel comp_integers(n::Int64) = begin result = [i * i for i in 1:n] end
@kernel comp_capture(v::Vector{Float64}, a::Float64) = begin result = [x * a + 1 for x in v] end
@kernel comp_product_sum(v::Vector{Float64}, w::Vector{Float64}) = begin
    result = sum([x * y for x in v, y in w])
end
# A comprehension in a loop: each iteration's array is freed with it.
@kernel comp_in_loop(v::Vector{Float64}, n::Int64) = begin
    result = begin
        s = 0.0
        for k in 1:n
            s += sum([x * k for x in v])
        end
        s
    end
end
@kernel comp_slices(v::Vector{Float64}, n::Int64) = begin result = sum([sum(v[1:k]) for k in 1:n]) end

# Vector literals. The typed `T[x, y, …]` is `getindex(T, x, y, …)`: Julia
# converts each element to `T`, so an integer or Boolean element becomes a
# `Float64`, and a `Float64` that is not an integer is an InexactError in an
# `Int64[…]`. `T[]` is an empty `Vector{T}`. The untyped `[x, n]` converts its
# elements to their promoted type.
@kernel lit_typed(x::Float64, n::Int64) = begin result = Float64[x, n, true] end
@kernel lit_typed_integer(x::Float64, n::Int64) = begin result = Int64[x, n] end
@kernel lit_typed_empty(x::Float64) = begin result = sum(Float64[]) + x end
@kernel lit_mixed(x::Float64, n::Int64) = begin result = [x, n] end
@kernel lit_typed_vcat(x::Float64) = begin result = Float64[x; x] end
@kernel lit_typed_hcat(x::Float64) = begin result = Float64[x x] end

# A plate over a tuple runs over the tuple's elements, as Julia's broadcast
# does, and returns a fresh vector; lengths broadcast as a vector's do. A
# tuple of numbers of different types would need a cell type per element.
@kernel plate_tuple(x::Float64, y::Float64, v::Vector{Float64}) = begin
    result = plate((x, y), v) do a, b
        a * b + 1.0
    end
end
@kernel plate_tuple_mixed(x::Float64, n::Int64) = begin
    result = plate((x, n)) do a
        a + 1.0
    end
end

# Static type queries, `zero` of an array and the size of a vector.
@kernel type_of(a::Int64, n::Int64) = begin result = zeros(typeof(a), n) end
@kernel size_dimension(v::Vector{Float64}, d::Int64) = begin result = size(v, d) end
@kernel size_tuple(v::Vector{Float64}) = begin result = size(v)[1] end
@kernel zero_integers(n::Int64) = begin result = zero([i for i in 1:n]) end

# Unsigned integers.
@kernel u_wrap(u::UInt64) = begin result = u * 0x9e3779b97f4a7c15 + 0x0000000000000001 end
@kernel u_mixed(a::Int64, u::UInt64) = begin result = (a + u) - u * a end
@kernel u_mixed32(a::Int64, u::UInt32) = begin result = a + u end
@kernel u_negate(u::UInt64) = begin result = -u end
@kernel u_compare(a::Int64, u::UInt64) = begin
    result = ifelse(a < u, 1, 0) + ifelse(a <= u, 2, 0) + ifelse(a > u, 4, 0) + ifelse(a >= u, 8, 0) +
             ifelse(a == u, 16, 0) + ifelse(a != u, 32, 0) + ifelse(u < a, 64, 0) + ifelse(u == a, 128, 0)
end
@kernel u_compare32(a::Int32, u::UInt64) = begin result = ifelse(a < u, 1, 0) + ifelse(a == u, 2, 0) end
# Integers and floats compare by value, as in Julia: `typemax(Int64) < 2.0^63`.
@kernel float_compare(a::Int64, x::Float64) = begin
    result = ifelse(a < x, 1, 0) + ifelse(a <= x, 2, 0) + ifelse(a > x, 4, 0) + ifelse(a >= x, 8, 0) +
             ifelse(a == x, 16, 0) + ifelse(a != x, 32, 0) + ifelse(x < a, 64, 0) + ifelse(x >= a, 128, 0)
end
@kernel float_compare_unsigned(u::UInt64, x::Float64) = begin
    result = ifelse(u < x, 1, 0) + ifelse(u == x, 2, 0) + ifelse(x <= u, 4, 0) + ifelse(u != x, 8, 0)
end
@kernel float_compare32(a::Int32, x::Float32) = begin
    result = ifelse(a < x, 1, 0) + ifelse(a == x, 2, 0) + ifelse(x <= a, 4, 0) + ifelse(a > x, 8, 0)
end
@kernel u_shl(u::UInt64, n::Int64) = begin result = u << n end
@kernel u_shr(u::UInt64, n::Int64) = begin result = u >> n end
@kernel u_lshr(u::UInt64, n::Int64) = begin result = u >>> n end
@kernel s_lshr(a::Int64, n::Int64) = begin result = a >>> n end
@kernel s_lshr32(a::Int32, n::Int64) = begin result = a >>> n end
# The four bit counts of one integer, each in its own digits of the result.
@kernel s_bits(a::Int64) = begin
    result = count_ones(a) + 100 * count_zeros(a) + 10_000 * trailing_ones(a) + 1_000_000 * trailing_zeros(a)
end
@kernel s_bits32(a::Int32) = begin
    result = count_ones(a) + 100 * count_zeros(a) + 10_000 * trailing_ones(a) + 1_000_000 * trailing_zeros(a)
end
@kernel u_bits(u::UInt64) = begin
    result = count_ones(u) + 100 * count_zeros(u) + 10_000 * trailing_ones(u) + 1_000_000 * trailing_zeros(u)
end
@kernel u_bits32(u::UInt32) = begin
    result = count_ones(u) + 100 * count_zeros(u) + 10_000 * trailing_ones(u) + 1_000_000 * trailing_zeros(u)
end
@kernel u_shr32(u::UInt32, n::Int64) = begin result = u >> n end
@kernel u_shr_unsigned_count(a::Int64, n::UInt64) = begin result = a >> n end
@kernel u_to_signed(u::UInt64) = begin result = Int64(u) end
@kernel u_to_unsigned(a::Int64) = begin result = UInt64(a) end
@kernel u_to_unsigned32(u::UInt64) = begin result = UInt32(u) end
@kernel u_from_float(x::Float64) = begin result = UInt64(x) end
@kernel u_from_float32(x::Float64) = begin result = UInt32(x) end
@kernel u_to_float(u::UInt64) = begin result = Float64(u) + Float64(UInt32(u & 0x00000000ffffffff)) end
@kernel u_rem_signed(u::UInt64) = begin result = u % Int64 end
@kernel u_rem_narrow(a::Int64) = begin result = a % UInt32 end
@kernel u_rem_bool(a::Int64) = begin result = a % Bool end
@kernel u_signedness(a::Int64) = begin result = signed(unsigned(a) >> 1) + signed(unsigned(Int32(7))) end
@kernel u_div(u::UInt64, v::UInt64) = begin result = div(u, v) end
@kernel u_rem(u::UInt64, v::UInt64) = begin result = rem(u, v) end
@kernel s_rem(a::Int64, b::Int64) = begin result = a % b end
@kernel u_misc(u::UInt64, v::UInt64, c::Bool) = begin
    result = ifelse(c, min(u, v), max(u, v)) + abs(u) + ifelse(isodd(u), one(u), zero(v)) + oftype(u, 3)
end
@kernel u_vector(v::Vector{UInt64}) = begin result = [x >>> 1 + 0x0000000000000003 for x in v] end
@kernel u_sum(v::Vector{UInt32}) = begin result = sum(v) end
@kernel u_mixed_div(a::Int64, u::UInt64) = begin result = div(a, u) end
@kernel u_mixed_min(a::Int64, u::UInt64) = begin result = min(a, u) end

# Matrix forms, through the portable runtime's aggregate records.
@kernel mat_column(a::Matrix{Float64}, j::Int64) = begin result = a[:, j] end
@kernel mat_row(a::Matrix{Float64}, i::Int64) = begin result = a[i, :] end
@kernel mat_linear(a::Matrix{Float64}) = begin result = a[:] end
@kernel mat_block(a::Matrix{Float64}, i::Int64, j::Int64) = begin result = a[i:end, 1:j] end
@kernel mat_zero(a::Matrix{Float64}) = begin result = zero(a) end
@kernel mat_size(a::Matrix{Float64}) = begin result = size(a[1, :], 1) end
@kernel mat_comprehension(a::Matrix{Float64}) = begin result = [x + 1 for x in a] end
@kernel mat_product(v::Vector{Float64}, w::Vector{Float64}) = begin result = [x - y for x in v, y in w] end

# The flat signatures: (kernel, name, input types, output type). The exception
# runtime runs each through a checked wrapper, so that both runtimes report a
# status.
const FLAT = (
    (gap_comprehension, :gap_comprehension, (Vector{Float64},), Float64),
    (gap_element_type, :gap_element_type, (Vector{Float64},), Vector{Float64}),
    (gap_zero_vector, :gap_zero_vector, (Vector{Float64},), Vector{Float64}),
    (gap_vector_size, :gap_vector_size, (Vector{Float64},), Int64),
    (gap_unsigned_local, :gap_unsigned_local, (Int64,), Float64),
    (gap_unsigned_literal, :gap_unsigned_literal, (Int64,), Float64),
    (gap_unsigned_rem, :gap_unsigned_rem, (Int64,), Float64),
    (gap_logical_shift, :gap_logical_shift, (Int64,), Int64),
    (gap_unsigned_input, :gap_unsigned_input, (UInt64,), Float64),
    (vec_range, :vec_range, (Vector{Float64}, Int64, Int64), Vector{Float64}),
    (vec_colon, :vec_colon, (Vector{Float64},), Vector{Float64}),
    (vec_tail, :vec_tail, (Vector{Float64},), Vector{Float64}),
    (vec_getindex, :vec_getindex, (Vector{Float64}, Int64, Int64), Vector{Float64}),
    (vec_fresh, :vec_fresh, (Vector{Float64},), Float64),
    (comp_vector, :comp_vector, (Vector{Float64},), Vector{Float64}),
    (comp_typed, :comp_typed, (Int64,), Vector{Float64}),
    (comp_integers, :comp_integers, (Int64,), Vector{Int64}),
    (comp_capture, :comp_capture, (Vector{Float64}, Float64), Vector{Float64}),
    (comp_product_sum, :comp_product_sum, (Vector{Float64}, Vector{Float64}), Float64),
    (comp_in_loop, :comp_in_loop, (Vector{Float64}, Int64), Float64),
    (comp_slices, :comp_slices, (Vector{Float64}, Int64), Float64),
    (lit_typed, :lit_typed, (Float64, Int64), Vector{Float64}),
    (lit_typed_integer, :lit_typed_integer, (Float64, Int64), Vector{Int64}),
    (lit_typed_empty, :lit_typed_empty, (Float64,), Float64),
    (lit_mixed, :lit_mixed, (Float64, Int64), Vector{Float64}),
    (plate_tuple, :plate_tuple, (Float64, Float64, Vector{Float64}), Vector{Float64}),
    (type_of, :type_of, (Int64, Int64), Vector{Int64}),
    (size_dimension, :size_dimension, (Vector{Float64}, Int64), Int64),
    (size_tuple, :size_tuple, (Vector{Float64},), Int64),
    (zero_integers, :zero_integers, (Int64,), Vector{Int64}),
    (u_wrap, :u_wrap, (UInt64,), UInt64),
    (u_mixed, :u_mixed, (Int64, UInt64), UInt64),
    (u_mixed32, :u_mixed32, (Int64, UInt32), Int64),
    (u_negate, :u_negate, (UInt64,), UInt64),
    (u_compare, :u_compare, (Int64, UInt64), Int64),
    (u_compare32, :u_compare32, (Int32, UInt64), Int64),
    (float_compare, :float_compare, (Int64, Float64), Int64),
    (float_compare_unsigned, :float_compare_unsigned, (UInt64, Float64), Int64),
    (float_compare32, :float_compare32, (Int32, Float32), Int64),
    (u_shl, :u_shl, (UInt64, Int64), UInt64),
    (u_shr, :u_shr, (UInt64, Int64), UInt64),
    (u_lshr, :u_lshr, (UInt64, Int64), UInt64),
    (s_lshr, :s_lshr, (Int64, Int64), Int64),
    (s_lshr32, :s_lshr32, (Int32, Int64), Int32),
    (u_shr32, :u_shr32, (UInt32, Int64), UInt32),
    (s_bits, :s_bits, (Int64,), Int64),
    (s_bits32, :s_bits32, (Int32,), Int64),
    (u_bits, :u_bits, (UInt64,), Int64),
    (u_bits32, :u_bits32, (UInt32,), Int64),
    (u_shr_unsigned_count, :u_shr_unsigned_count, (Int64, UInt64), Int64),
    (u_to_signed, :u_to_signed, (UInt64,), Int64),
    (u_to_unsigned, :u_to_unsigned, (Int64,), UInt64),
    (u_to_unsigned32, :u_to_unsigned32, (UInt64,), UInt32),
    (u_from_float, :u_from_float, (Float64,), UInt64),
    (u_from_float32, :u_from_float32, (Float64,), UInt32),
    (u_to_float, :u_to_float, (UInt64,), Float64),
    (u_rem_signed, :u_rem_signed, (UInt64,), Int64),
    (u_rem_narrow, :u_rem_narrow, (Int64,), UInt32),
    (u_rem_bool, :u_rem_bool, (Int64,), Bool),
    (u_signedness, :u_signedness, (Int64,), Int64),
    (u_div, :u_div, (UInt64, UInt64), UInt64),
    (u_rem, :u_rem, (UInt64, UInt64), UInt64),
    (s_rem, :s_rem, (Int64, Int64), Int64),
    (u_misc, :u_misc, (UInt64, UInt64, Bool), UInt64),
    (u_vector, :u_vector, (Vector{UInt64},), Vector{UInt64}),
    # Julia sums 32-bit unsigned integers as UInt64.
    (u_sum, :u_sum, (Vector{UInt32},), UInt64),
)

ctype(T) = T === Float64 ? "double" : T === Float32 ? "float" : T === Bool ? "bool" : lowercase(string(T)) * "_t"

# The exception runtime's errors as statuses, as `test_cpp_library_calls.jl`
# maps them.
const CHECKED_RUNTIME = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::out_of_range&) { return 3; }
  catch (const std::domain_error&) { return 4; }
  catch (...) { return 99; }
}
"""
function checked_wrapper(name, inputs, output)
    params, args = String[], String[]
    for (k, T) in enumerate(inputs)
        if T <: Vector
            append!(params, ["const $(ctype(eltype(T)))* x$k", "int64_t n$k"])
            append!(args, ["x$k", "n$k"])
        else
            push!(params, "$(ctype(T)) x$k"); push!(args, "x$k")
        end
    end
    if output <: Vector
        E = ctype(eltype(output))
        append!(params, ["$E* out", "int64_t capacity", "int64_t* count"])
        call = "*count = $name($(join([args; "out"; "capacity"], ", ")));"
    else
        push!(params, "$(ctype(output))* out")
        call = "*out = $name($(join(args, ", ")));"
    end
    "extern \"C\" int checked_$name($(join(params, ", "))) {\n  return rk_checked([&] { $call });\n}\n"
end

# `call(Val(name), fn, args...)` gives `(status, value)`: the value is
# `nothing` unless the status is 0. ccall's types must be literal, so each
# signature gets its own method.
for (_, name, inputs, output) in FLAT
    params = [Symbol(:x, k) for k in eachindex(inputs)]
    types, args = Any[], Any[]
    for (x, T) in zip(params, inputs)
        if T <: Vector
            append!(types, [:(Ptr{$(eltype(T))}), :Int64]); append!(args, [x, :(length($x))])
        else
            push!(types, T); push!(args, x)
        end
    end
    body = if output <: Vector
        E = eltype(output)
        quote
            out, count = Vector{$E}(undef, 64), Ref(Int64(-1))
            status = ccall(fn, Cint, ($(types...), Ptr{$E}, Int64, Ref{Int64}), $(args...), out, 64, count)
            status, status == 0 ? out[1:count[]] : nothing
        end
    else
        quote
            out = Ref{$output}()
            status = ccall(fn, Cint, ($(types...), Ref{$output}), $(args...), out)
            status, status == 0 ? out[] : nothing
        end
    end
    @eval call(::Val{$(QuoteNode(name))}, fn, $(params...)) = $body
end

const PREPARED = IdDict{Any,Any}()
native(spec, args...) = get!(() -> prepare(spec; want = :result), PREPARED, spec)(args...)

# Julia's exception for these kernels, as the runtime's status.
function status_of(err, runtime)
    err isa BoundsError && return 3
    # `size(v, 0)`: an ErrorException through Julia 1.12, a BoundsError from
    # 1.13; a bounds error in both runtimes, as for a matrix.
    err isa ErrorException && occursin("dimension out of range", err.msg) && return 3
    err isa DivideError && return 4
    # Plate lengths that do not broadcast: an invalid argument.
    err isa DimensionMismatch && return 1
    # InexactError: status 7 in the portable runtime, a domain_error in the
    # exception runtime.
    err isa InexactError && return runtime === :portable ? 7 : 4
    rethrow()
end

# The C library sums in order; Julia's `sum` may reassociate.
agrees(actual, expected) = expected isa AbstractFloat ? isapprox(actual, expected; rtol = 8eps(typeof(expected))) :
    expected isa AbstractArray{<:AbstractFloat} ? (size(actual) == size(expected) &&
        all(map(agrees, actual, expected))) : isequal(actual, expected)

function check(fn, runtime, spec, name, args...)
    expected = try
        native(spec, args...)
    catch err
        err isa Union{BoundsError,DivideError,InexactError,ErrorException,DimensionMismatch} || rethrow()
        err
    end
    status, value = call(Val(name), fn, args...)
    if expected isa Exception
        ok = status == status_of(expected, runtime)
    else
        ok = status == 0 && typeof(value) === typeof(expected) && agrees(value, expected)
    end
    ok || @info "C++ and native differ" name runtime args expected status value
    @test ok
end

const INT64S = Int64[typemin(Int64), -2^40, -7, -1, 0, 1, 6, 2^40 + 3, typemax(Int64)]
const UINT64S = UInt64[0, 1, 6, 7, 0x7fffffffffffffff, 0x8000000000000000, 0x9e3779b97f4a7c15,
                       typemax(UInt64) - 1, typemax(UInt64)]
const COUNTS = Int64[typemin(Int64), -65, -64, -63, -1, 0, 1, 11, 31, 32, 33, 63, 64, 65, typemax(Int64)]
const FLOATS = [-Inf, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 3.0, 2.0^31, 2.0^32 - 1, 2.0^32, 2.0^53,
                2.0^63, 2.0^64 - 2048, 2.0^64, Inf, NaN]
vectors() = [Float64[], [1.5], collect(range(-2.0; step = 0.37, length = 7))]

function check_flat(handle, runtime)
    fn(name) = Libdl.dlsym(handle, runtime === :portable ? name : Symbol(:checked_, name))
    @testset "the reported forms ($runtime)" begin
        for v in vectors()
            for (spec, name) in ((gap_comprehension, :gap_comprehension), (gap_element_type, :gap_element_type),
                                 (gap_zero_vector, :gap_zero_vector), (gap_vector_size, :gap_vector_size))
                check(fn(name), runtime, spec, name, v)
            end
        end
        for a in INT64S, (spec, name) in ((gap_unsigned_local, :gap_unsigned_local),
                                          (gap_unsigned_literal, :gap_unsigned_literal),
                                          (gap_unsigned_rem, :gap_unsigned_rem),
                                          (gap_logical_shift, :gap_logical_shift))
            check(fn(name), runtime, spec, name, a)
        end
        foreach(u -> check(fn(:gap_unsigned_input), runtime, gap_unsigned_input, :gap_unsigned_input, u), UINT64S)
    end

    @testset "vector slices ($runtime)" begin
        for v in vectors(), i in -1:length(v) + 2, j in -1:length(v) + 2
            # Bounds are checked even when the range is empty only for a
            # nonempty one: `v[5:4]` is empty, `v[0:1]` a BoundsError.
            check(fn(:vec_range), runtime, vec_range, :vec_range, v, i, j)
            check(fn(:vec_getindex), runtime, vec_getindex, :vec_getindex, v, i, j)
        end
        for v in vectors(), (spec, name) in ((vec_colon, :vec_colon), (vec_tail, :vec_tail), (vec_fresh, :vec_fresh))
            check(fn(name), runtime, spec, name, v)
        end
    end

    @testset "comprehensions ($runtime)" begin
        for v in vectors()
            check(fn(:comp_vector), runtime, comp_vector, :comp_vector, v)
            check(fn(:comp_capture), runtime, comp_capture, :comp_capture, v, -0.75)
            for w in vectors()
                check(fn(:comp_product_sum), runtime, comp_product_sum, :comp_product_sum, v, w)
            end
            for n in (-1, 0, 1, 5)
                check(fn(:comp_in_loop), runtime, comp_in_loop, :comp_in_loop, v, n)
                check(fn(:comp_slices), runtime, comp_slices, :comp_slices, v, n)
            end
        end
        for n in (-3, 0, 1, 6)
            check(fn(:comp_typed), runtime, comp_typed, :comp_typed, n)
            check(fn(:comp_integers), runtime, comp_integers, :comp_integers, n)
            check(fn(:zero_integers), runtime, zero_integers, :zero_integers, n)
            check(fn(:type_of), runtime, type_of, :type_of, Int64(4), max(n, 0))
        end
    end

    @testset "vector literals ($runtime)" begin
        for x in (-1.5, -0.0, 0.0, 2.0, 2.0^63, Inf), n in (typemin(Int64), -2, 0, 7)
            for (spec, name) in ((lit_typed, :lit_typed), (lit_typed_integer, :lit_typed_integer),
                                 (lit_mixed, :lit_mixed))
                check(fn(name), runtime, spec, name, x, n)
            end
            # A NaN element: an InexactError in `Int64[…]`.
            check(fn(:lit_typed_integer), runtime, lit_typed_integer, :lit_typed_integer, NaN, n)
        end
        foreach(x -> check(fn(:lit_typed_empty), runtime, lit_typed_empty, :lit_typed_empty, x), (-1.5, 0.0, 2.0))
        # Plate lengths 2 and 1 broadcast; 0 and 7 are a DimensionMismatch.
        for v in [vectors(); [[0.5, -2.0]]]
            check(fn(:plate_tuple), runtime, plate_tuple, :plate_tuple, -1.5, 3.0, v)
        end
    end

    @testset "sizes of vectors ($runtime)" begin
        for v in vectors()
            # A dimension below 1 is an error; later ones have size 1.
            for d in (-1, 0, 1, 2, 3)
                check(fn(:size_dimension), runtime, size_dimension, :size_dimension, v, d)
            end
            check(fn(:size_tuple), runtime, size_tuple, :size_tuple, v)
        end
    end

    @testset "unsigned integers ($runtime)" begin
        for u in UINT64S
            for (spec, name) in ((u_wrap, :u_wrap), (u_negate, :u_negate), (u_to_signed, :u_to_signed),
                                 (u_to_unsigned32, :u_to_unsigned32), (u_to_float, :u_to_float),
                                 (u_rem_signed, :u_rem_signed))
                check(fn(name), runtime, spec, name, u)
            end
            for a in INT64S
                check(fn(:u_mixed), runtime, u_mixed, :u_mixed, a, u)
                check(fn(:u_mixed32), runtime, u_mixed32, :u_mixed32, a, u % UInt32)
                check(fn(:u_compare), runtime, u_compare, :u_compare, a, u)
                check(fn(:u_compare32), runtime, u_compare32, :u_compare32, a % Int32, u)
            end
            for n in COUNTS
                check(fn(:u_shl), runtime, u_shl, :u_shl, u, n)
                check(fn(:u_shr), runtime, u_shr, :u_shr, u, n)
                check(fn(:u_lshr), runtime, u_lshr, :u_lshr, u, n)
                check(fn(:u_shr32), runtime, u_shr32, :u_shr32, u % UInt32, n)
            end
            check(fn(:u_bits), runtime, u_bits, :u_bits, u)
            check(fn(:u_bits32), runtime, u_bits32, :u_bits32, u % UInt32)
            for v in UINT64S
                check(fn(:u_div), runtime, u_div, :u_div, u, v)
                check(fn(:u_rem), runtime, u_rem, :u_rem, u, v)
                check(fn(:u_misc), runtime, u_misc, :u_misc, u, v, true)
                check(fn(:u_misc), runtime, u_misc, :u_misc, u, v, false)
            end
        end
        for a in INT64S
            for (spec, name) in ((u_to_unsigned, :u_to_unsigned), (u_rem_narrow, :u_rem_narrow),
                                 (u_rem_bool, :u_rem_bool), (u_signedness, :u_signedness))
                check(fn(name), runtime, spec, name, a)
            end
            check(fn(:s_bits), runtime, s_bits, :s_bits, a)
            check(fn(:s_bits32), runtime, s_bits32, :s_bits32, a % Int32)
            for n in COUNTS
                check(fn(:s_lshr), runtime, s_lshr, :s_lshr, a, n)
                check(fn(:s_lshr32), runtime, s_lshr32, :s_lshr32, a % Int32, n)
            end
            for n in UINT64S
                check(fn(:u_shr_unsigned_count), runtime, u_shr_unsigned_count, :u_shr_unsigned_count, a, n)
            end
            for b in INT64S
                # `rem(typemin(Int64), -1)` is 0; a zero divisor is a DivideError.
                check(fn(:s_rem), runtime, s_rem, :s_rem, a, b)
            end
        end
        for x in (FLOATS..., -2.0^63, -2.0^63 - 2048, 2.0^63 - 1024, 2.0^53 + 2, -2.5, 6.5, 7.0)
            for a in INT64S
                check(fn(:float_compare), runtime, float_compare, :float_compare, a, x)
                check(fn(:float_compare32), runtime, float_compare32, :float_compare32, a % Int32, Float32(x))
            end
            for u in UINT64S
                check(fn(:float_compare_unsigned), runtime, float_compare_unsigned, :float_compare_unsigned, u, x)
            end
        end
        for x in FLOATS
            # Unsigned conversions of floats: exact integers in range, else an
            # InexactError (2^64 is just out of range).
            check(fn(:u_from_float), runtime, u_from_float, :u_from_float, x)
            check(fn(:u_from_float32), runtime, u_from_float32, :u_from_float32, x)
        end
        for v in (UInt64[], UINT64S)
            check(fn(:u_vector), runtime, u_vector, :u_vector, v)
            check(fn(:u_sum), runtime, u_sum, :u_sum, v .% UInt32)
        end
    end
end

# Aggregate records of the portable runtime (`cpp_header`): an input record
# holds one field per input, an output record the result.
struct VectorIn{T}; data::Ptr{T}; length::Int64; end
struct MatrixIn{T}; data::Ptr{T}; rows::Int64; cols::Int64; end
struct VectorOut{T}; data::Ptr{T}; capacity::Int64; length::Int64; end
struct MatrixOut{T}; data::Ptr{T}; capacity::Int64; rows::Int64; cols::Int64; end
struct Record1{A}; a::A; end
struct Record2{A,B}; a::A; b::B; end
struct Record3{A,B,C}; a::A; b::B; c::C; end
matrix_in(a) = MatrixIn(pointer(a), size(a)...)
vector_in(v) = VectorIn(pointer(v), length(v))
function aggregate(fn, inputs, outputs)
    ri, ro = Ref(inputs), Ref(outputs)
    status = ccall(fn, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), ri, ro)
    status, ro[].a
end
# A record's result as a Julia value.
vector_result(out, buffer) = buffer[1:out.length]
matrix_result(out, buffer) = reshape(buffer[1:out.rows * out.cols], out.rows, out.cols)

function check_aggregate(handle)
    fn(name) = Libdl.dlsym(handle, name)
    expected(spec, args...) = try
        native(spec, args...)
    catch err
        err isa BoundsError || rethrow()
        err
    end
    function compare(spec, args, status, value)
        e = expected(spec, args...)
        ok = e isa Exception ? status == status_of(e, :portable) :
             status == 0 && typeof(value) === typeof(e) && agrees(value, e)
        ok || @info "C++ and native differ" spec args e status value
        @test ok
    end
    buffer = fill(-99.0, 64)
    shapes = ((3, 2), (1, 4), (0, 2), (3, 0), (4, 4))
    for (rows, cols) in shapes
        a = reshape(collect(range(-1.0; step = 0.31, length = rows * cols)), rows, cols)
        GC.@preserve a buffer begin
            for j in -1:cols + 1
                status, value = aggregate(fn(:gap_column), Record2(matrix_in(a), j), Record1(0.0))
                compare(gap_column, (a, j), status, value)
                status, out = aggregate(fn(:mat_column), Record2(matrix_in(a), j),
                                        Record1(VectorOut(pointer(buffer), 64, -1)))
                compare(mat_column, (a, j), status, status == 0 ? vector_result(out, buffer) : nothing)
                for i in -1:rows + 1
                    status, out = aggregate(fn(:mat_block), Record3(matrix_in(a), i, j),
                                            Record1(MatrixOut(pointer(buffer), 64, -1, -1)))
                    compare(mat_block, (a, i, j), status, status == 0 ? matrix_result(out, buffer) : nothing)
                end
            end
            for i in -1:rows + 1
                status, out = aggregate(fn(:mat_row), Record2(matrix_in(a), i),
                                        Record1(VectorOut(pointer(buffer), 64, -1)))
                compare(mat_row, (a, i), status, status == 0 ? vector_result(out, buffer) : nothing)
            end
            status, out = aggregate(fn(:mat_linear), Record1(matrix_in(a)), Record1(VectorOut(pointer(buffer), 64, -1)))
            compare(mat_linear, (a,), status, vector_result(out, buffer))
            for (spec, name) in ((mat_zero, :mat_zero), (mat_comprehension, :mat_comprehension))
                status, out = aggregate(fn(name), Record1(matrix_in(a)), Record1(MatrixOut(pointer(buffer), 64, -1, -1)))
                compare(spec, (a,), status, matrix_result(out, buffer))
            end
            status, value = aggregate(fn(:mat_size), Record1(matrix_in(a)), Record1(Int64(-1)))
            compare(mat_size, (a,), status, value)
        end
    end
    for v in vectors(), w in vectors()
        GC.@preserve v w buffer begin
            status, out = aggregate(fn(:mat_product), Record2(vector_in(v), vector_in(w)),
                                    Record1(MatrixOut(pointer(buffer), 64, -1, -1)))
            compare(mat_product, (v, w), status, matrix_result(out, buffer))
        end
    end
end

const AGGREGATE = ((gap_column, :gap_column), (mat_column, :mat_column), (mat_row, :mat_row),
                   (mat_linear, :mat_linear), (mat_block, :mat_block), (mat_zero, :mat_zero),
                   (mat_size, :mat_size), (mat_comprehension, :mat_comprehension), (mat_product, :mat_product))

@testset "C++ slices, comprehensions and unsigned integers" begin
    # Forms whose result is not translated yet: the emitter names them
    # instead of producing source that computes something else. (Filtered
    # and nested comprehensions translate from 0.2.114; their values are
    # checked in test_cpp_summary_operations.jl.) Julia's `div` and `min` of
    # a signed and an unsigned integer follow their
    # own rules (a negative operand of `min` is an InexactError), the typed
    # concatenations `T[a; b]` and `T[a b]` are not vector literals, and a
    # plate over a tuple of numbers of different types needs a cell type per
    # element.
    for spec in (u_mixed_div, u_mixed_min, lit_typed_vcat, lit_typed_hcat, plate_tuple_mixed)
        @test_throws CppEmissionError cpp_source(spec; want = :result, runtime = :portable)
    end
    # Unsigned integers are scalars of both ABIs.
    @test occursin("uint64_t", cpp_header(cpp_source(gap_unsigned_input; want = :result, runtime = :portable)))
    @test occursin("uint64_t(11400714819323198485ULL)",
                   cpp_source(gap_unsigned_literal; want = :result, runtime = :exceptions))

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        for runtime in (:exceptions, :portable)
            sources = [cpp_source(spec; want = :result, name, runtime) for (spec, name, _, _) in FLAT]
            runtime === :portable &&
                append!(sources, [cpp_source(spec; want = :result, name, runtime) for (spec, name) in AGGREGATE])
            wrappers = runtime === :portable ? "" :
                CHECKED_RUNTIME * join((checked_wrapper(name, inputs, output) for (_, name, inputs, output) in FLAT))
            mktempdir() do dir
                source = joinpath(dir, "slices_unsigned.cpp")
                library = joinpath(dir, "slices_unsigned." * Libdl.dlext)
                write(source, join(sources, "\n") * wrappers)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $source -o $library`)
                handle = Libdl.dlopen(library)
                try
                    check_flat(handle, runtime)
                    runtime === :portable && @testset "matrix slices and comprehensions" check_aggregate(handle)
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

# Ordinary reverse through slices and a comprehension: the static Enzyme
# gradient of the portable export matches Enzyme's of the native kernel. A
# comprehension over an owned array, like a loop that fills one owned array
# from another, aborts static Enzyme's reverse pass (Enzyme snag
# `differentiate-re-175fe554`); its primal is checked above.
@kernel ad_slices(v::Vector{Float64}, w::Vector{Float64}) = begin
    result = dot(v[2:end], w[2:end]) + sum(v[:] .* w) + dot([x * x for x in v], w)
end
@kernel ad_column(a::Matrix{Float64}, j::Int64) = begin result = dot(a[:, j], a[:, j]) end

@testset "Ordinary reverse through slices and comprehensions" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
    else
        sources = [cpp_source(spec; want = :result, name, runtime = :portable)
                   for (spec, name) in ((ad_slices, :ad_slices), (ad_column, :ad_column))]
        driver = raw"""
        extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
        static double slices_loss(const double* v, const double* w, int64_t n) {
          double result = 0.0; return ad_slices(v, n, w, n, &result) ? 1e300 : result;
        }
        static double column_loss(const double* a, int64_t rows, int64_t cols, int64_t j) {
          ad_column_inputs in = {{a, rows, cols}, j};
          ad_column_outputs out = {};
          return ad_column(&in, &out) ? 1e300 : out.rk_result;
        }
        extern "C" void slices_reverse(const double* v, double* dv, const double* w, double* dw, int64_t n) {
          __enzyme_autodiff((void*)slices_loss, enzyme_dup, v, dv, enzyme_dup, w, dw, enzyme_const, n);
        }
        extern "C" void column_reverse(const double* a, double* da, int64_t rows, int64_t cols, int64_t j) {
          __enzyme_autodiff((void*)column_loss, enzyme_dup, a, da, enzyme_const, rows, enzyme_const, cols,
                            enzyme_const, j);
        }
        """
        mktempdir() do dir
            file, primal, reverse, library = (joinpath(dir, name) for name in
                ("driver.cpp", "primal.ll", "reverse.bc", "reverse." * Libdl.dlext))
            write(file, join(sources, "\n") * "\n" * driver)
            run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $file -o $primal`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme $primal -o $reverse`)
            run(`$clang -O2 -shared -fPIC $reverse -o $library`)
            handle = Libdl.dlopen(library)
            try
                for n in (1, 2, 7)
                    v, w = collect(range(-1.0; step = 0.43, length = n)), collect(range(0.5; step = -0.27, length = n))
                    dv, dw = zero(v), zero(w)
                    Enzyme.autodiff(Enzyme.Reverse, prepare(ad_slices; want = :result), Enzyme.Active,
                                    Enzyme.Duplicated(v, dv), Enzyme.Duplicated(w, dw))
                    cv, cw = zero(v), zero(w)
                    ccall(Libdl.dlsym(handle, :slices_reverse), Cvoid,
                          (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Int64), v, cv, w, cw, n)
                    @test cv ≈ dv
                    @test cw ≈ dw
                end
                for (rows, cols) in ((3, 2), (1, 4), (0, 2)), j in 1:cols
                    a = reshape(collect(range(-1.0; step = 0.31, length = rows * cols)), rows, cols)
                    da = zero(a)
                    Enzyme.autodiff(Enzyme.Reverse, prepare(ad_column; want = :result), Enzyme.Active,
                                    Enzyme.Duplicated(a, da), Enzyme.Const(j))
                    ca = zero(a)
                    ccall(Libdl.dlsym(handle, :column_reverse), Cvoid,
                          (Ptr{Float64}, Ptr{Float64}, Int64, Int64, Int64), a, ca, rows, cols, j)
                    @test ca ≈ da
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
