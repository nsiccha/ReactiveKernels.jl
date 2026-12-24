# Standalone CPU reproducer: only Enzyme is required.
#
# Native Enzyme reverse mode copies a `Const` vector on every call when the
# program keeps it in a struct beside active views, passes the struct to a
# function that is compiled separately, and LLVM there merges one field address
# of the struct with itself. The gradient is right; the zero-filled copy is
# waste that grows with the vector.
#
# Julia 1.13 passes the struct with a separate array of its references. A check
# such as `length(l.b) == n && !Base.mightalias(d, l.b)` makes LLVM duplicate a
# branch, compute the address of `l.b` in that array on each side and join them:
#
#     %41 = phi ptr [ %34, %L133 ], [ %27, %L105 ]    ; both are `.roots.bc + 16`
#
# Enzyme's constant-field proof (`walk_constant_field_base!` in
# `src/compiler/constant_fields.jl`) does not follow a phi of a slot's address.
# The whole array then counts as escaped, and so does the constant vector in it,
# whether or not the program compares that vector with anything (`a_then_b!`).
#
# ReactiveKernels makes these checks before it fills a buffer from a broadcast
# (`_ad_na_column_operand`), as for `M = a' .+ x .* b'` with a data vector `x`.
#
# Recorded on a Linux fleet host, Julia 1.13.5, Enzyme `dogfood` 6fc9e4db,
# 2026-12-24 (Enzyme snag const-slot-self-0d3818e5), n=5 and n=50:
#   unchecked!     0 B,   0 B
#   the other four 96 B, 480 B
using Enzyme
struct Lazy{A,X,B}; a::A; x::X; b::B; end           # `a' .+ x .* b'`
@inline apart(d, v) = !Base.mightalias(d, v)
@inline function fill_cells!(d, l)
    m, n = size(d)
    for j in 1:n
        aj, bj = l.a[j], l.b[j]
        @inbounds for i in 1:m; d[(j - 1) * m + i] = aj + l.x[i] * bj; end
    end
    d
end
@noinline unchecked!(d, l) = fill_cells!(d, l)
@noinline all_checked!(d, l) = length(l.a) == size(d, 2) && apart(d, l.a) && length(l.x) == size(d, 1) && apart(d, l.x) && length(l.b) == size(d, 2) && apart(d, l.b) ? fill_cells!(d, l) : d
@noinline x_then_b!(d, l) = apart(d, l.x) && length(l.b) == size(d, 2) && apart(d, l.b) ? fill_cells!(d, l) : d
@noinline a_then_b!(d, l) = apart(d, l.a) && length(l.b) == size(d, 2) && apart(d, l.b) ? fill_cells!(d, l) : d
@noinline no_lengths!(d, l) = apart(d, l.a) && apart(d, l.x) && apart(d, l.b) ? fill_cells!(d, l) : d
loss(u, f!::F, x, out) where {F} = sum(abs2, f!(out, Lazy(view(u, 1:2), x, view(u, 3:4))))
function grad!(du, dout, u, f!::F, x, out) where {F}
    fill!(du, 0); fill!(dout, 0)
    autodiff(Reverse, Const(loss), Active, Duplicated(u, du), Const(f!), Const(x), Duplicated(out, dout)); nothing
end
bytes(args::Vararg{Any,N}) where {N} = (grad!(args...); grad!(args...); @allocated grad!(args...))
expected(u, x) = (R = 2 .* (u[1:2]' .+ x .* u[3:4]'); [vec(sum(R; dims = 1)); vec(sum(x .* R; dims = 1))])
println("Julia ", VERSION, ", bytes per warm gradient and whether it is right")
for f! in (unchecked!, all_checked!, x_then_b!, a_then_b!, no_lengths!)
    r = map((5, 50)) do n
        u = [0.3, -0.2, 0.7, 1.1]; du = zero(u); x = collect(range(-1.0, 1.0; length = n)); out = zeros(n, 2)
        try; b = bytes(du, zero(out), u, f!, x, out); (b, du ≈ expected(u, x) ? "right" : "WRONG"); catch e; (first(string(typeof(e)), 60), ""); end
    end
    println(rpad(string(f!), 14), " n=5 ", r[1], "  n=50 ", r[2])
end
