module JAXPlainSecondNamesTests

# A plain function, without `@traceable`, that writes into an array or hands one back, where the array has a
# second name. Every reader has the new entries, as in Julia, or the export is refused.
# Set `RK_JAX_PYTHON` to run the modules.

using ReactiveKernels, Test
using ReactiveKernels: jax_source
include("jax_python.jl")

@traceable raise!(out::AbstractVector, c) = (for i in eachindex(out); out[i] += c; end; out)
# Plain functions that write.
raise_all!(out, c) = begin
    for i in eachindex(out)
        out[i] += c
    end
    0.0
end
raise_twice!(out, c) = raise_all!(out, c) + raise_all!(out, 2c)
raise_dotted!(out, c) = (out .+= c; 0.0)
raise_part!(out, c) = (out[1:2] .= c; 0.0)
raise_one!(out, c) = (out[1] = c; 0.0)
raise_last!(out, c) = (out[end] = c; 0.0)
raise_called!(out, c) = (setindex!(out, c, 1); 0.0)
raise_alias!(out, c) = begin
    other = out
    for i in eachindex(other)
        other[i] += c
    end
    0.0
end
raise_view!(out, c) = (v = view(out, 1:2); v .+= c; 0.0)
raise_enumerated!(out, c) = begin
    for (i, v) in enumerate(out)
        out[i] = v * c
    end
    0.0
end
raise_if!(out, c) = (c > 0 && (out[1] = c); 0.0)
raise_by!(out, c = 2.0) = raise_all!(out, c)
raise_first!(out, other, c) = (out[1] = c; other[1] + 0.0)
# Signatures with `where` parameters that no bound stands for.
raise_by_tuple!(out, t::NTuple{N,Float64}) where {N} = raise_all!(out, t[1])
raise_tuple_loop!(out, t::NTuple{N,Float64}) where {N} = begin
    for i in eachindex(out)
        out[i] += t[1] * N
    end
    0.0
end
raise_like!(out::T, other::T, c) where {T} = begin
    for i in eachindex(out)
        out[i] += c * other[i]
    end
    0.0
end
raise_rest!(out, cs::Vararg{Float64,N}) where {N} = begin
    for i in eachindex(out)
        out[i] += cs[1]
    end
    0.0
end
# Plain functions that hand an array back, always or on one path.
itself(a) = a
through(a) = itself(a)
turned(a) = permutedims(a)
typed(a::Vector{T}) where {T<:Real} = a
after_loop(a) = begin
    s = 0.0
    for v in a
        s += v
    end
    a
end
either(a, b) = a[1] > 0 ? a : b
kept(a, c) = c > 0 ? a : copy(a)
kept_through(a, c) = kept(a, c)
paired(a) = (a, 1.0)
named(a) = (; whole = a, n = 1.0)
entry(t) = t[1]
entry_of(t::NTuple{N,Vector{Float64}}) where {N} = t[1]
like(a::T, b::T) where {T} = begin
    s = 0.0
    for v in b
        s += v
    end
    a
end
real_kept(a::Vector{T}) where {T} = T <: Real ? a : copy(a)
whole(t) = t.whole
part(a) = view(a, 1:2)
left_out(a, c = 1.0) = a
keyword(a; c = 1.0) = a
by_function(a) = (v -> v)(a)
@generated generated(a) = :(a)
# A new list or tuple with the same arrays, and an array that is read from one.
copied_list(l) = copy(l)
entry_of_copy(l) = copy(l)[1]
reversed_entry(a, b) = reverse((a, b))[2]
splatted_entry(a, b) = tuple((a, b)...)[1]
held_entry(a) = Ref(a)[]
@traceable traced_copied_list(l) = copy(l)
@traceable traced_splatted_entry(a, b) = tuple((a, b)...)[1]
# The same with arguments that the method takes as a tuple.
before_rest(a, more...) = a
one_of_rest(c, more...) = more[1]
last_of_rest(c, more...) = more[end]
all_of_rest(c, more...) = more
rest_on(c, more...) = one_of_rest(c, more...)
@traceable traced_rest(c, more...) = more[1]
@traceable traced_before_rest(a, more...) = a
@traceable traced_left_out(a, c = 1.0) = a
# Calls whose splatted arguments are not known, which may be none.
@traceable pick_keyword(more...; b = 0.0) = b
@traceable splat_first(y, c, more...) = begin a = copy(y); b = before_rest(more..., a); raise!(a, c); b end
@traceable splat_keyword(y, c, more...) = begin a = copy(y); b = pick_keyword(more...; b = a); raise!(a, c); b end
@traceable splat_copied(y, c, more...) = begin a = copy(y); b = copy(before_rest(more..., a)); raise!(a, c); b end
# Functions that a function returns.
make_kept(c) = a -> c > 0 ? a : copy(a)
make_known(c) = itself
make_holder(a) = () -> a
make_reader(a) = c -> c * sum(a)
make_second(c) = (u, v) -> v
make_shift(c) = a -> a .+ c
@traceable traced_make_kept(c) = a -> c > 0 ? a : copy(a)
call(f, a) = f(a)
# Second names inside a plain function.
inside_back(y, c) = begin a = copy(y); b = itself(a); raise!(a, c); b end
inside_index(y, c) = begin a = copy(y); b = itself(a); a[2] = c; b end
inside_named(y, c) = begin a = copy(y); b = a; a[2] = c; b end
inside_tuple(y, c) = begin a = copy(y); t = (a, y); a[2] = c; t[1] end

# Each gives three numbers. `f` in `@traceable f(x) = ...` is the name of the output.
const EXPORTED = [
    :write => :(begin a = copy(x); b = a; raise_all!(a, x[1]); b end),
    :write_by_both => :(begin a = copy(x); b = a; raise_all!(b, x[1]); raise_all!(a, x[2]); b end),
    :write_deep => :(begin a = copy(x); b = a; raise_twice!(a, x[1]); b end),
    :write_in_loop => :(begin a = copy(x); b = a; for i in 1:2; raise_all!(a, x[i]); end; b end),
    :write_in_branch => :(begin a = copy(x); b = a; if x[1] > 0; raise_all!(a, x[1]); end; b end),
    :write_in_tuple => :(begin a = copy(x); t = (a, x); raise_all!(a, x[1]); t[1] end),
    :write_dotted => :(begin a = copy(x); b = a; raise_dotted!(a, x[1]); b end),
    :write_part => :(begin a = copy(x); b = a; raise_part!(a, x[3]); b end),
    :write_one => :(begin a = copy(x); b = a; raise_one!(a, x[3]); b end),
    :write_last => :(begin a = copy(x); b = a; raise_last!(a, x[1]); b end),
    :write_called => :(begin a = copy(x); b = a; raise_called!(a, x[3]); b end),
    :write_alias => :(begin a = copy(x); b = a; raise_alias!(a, x[1]); b end),
    :write_view => :(begin a = copy(x); b = a; raise_view!(a, x[1]); b end),
    :write_enumerated => :(begin a = copy(x); b = a; raise_enumerated!(a, x[1]); b end),
    :write_if => :(begin a = copy(x); b = a; raise_if!(a, x[1]); b end),
    :write_left_out => :(begin a = copy(x); b = a; raise_by!(a); b end),
    :write_by_tuple => :(begin a = copy(x); b = a; raise_by_tuple!(a, (x[1], x[2])); b end),
    :write_tuple_loop => :(begin a = copy(x); b = a; raise_tuple_loop!(a, (x[1], x[2])); b end),
    :write_like => :(begin a = copy(x); b = a; raise_like!(a, x, x[1]); b end),
    :write_rest => :(begin a = copy(x); b = a; raise_rest!(a, x[1], x[2]); b end),
    :one_array_twice => :(begin a = copy(x); s = raise_first!(a, a, x[3]); a .* s end),
    :array_and_view => :(begin a = copy(x); s = raise_first!(a, view(a, 1:2), x[3]); a .* s end),
    :back => :(begin a = copy(x); b = itself(a); raise!(a, x[1]); b end),
    :back_index => :(begin a = copy(x); b = itself(a); a[1] = x[3]; b end),
    :back_written => :(begin a = copy(x); b = itself(a); raise!(b, x[1]); a end),
    :back_through => :(begin a = copy(x); b = through(a); raise!(a, x[1]); b end),
    :back_left_out => :(begin a = copy(x); b = left_out(a); raise!(a, x[1]); b end),
    :traced_left_out_back => :(begin a = copy(x); b = traced_left_out(a); raise!(a, x[1]); b end),
    # The same helper gives a vector a second name and makes a copy of a matrix.
    :turned_vector => :(begin a = copy(x); b = turned(a); a[1] = x[3]; vec(b) end),
    :turned_matrix => :(begin a = copy(reshape(x, 3, 1)); b = turned(a); a[1, 1] = x[3]; vec(b) .+ vec(a) end),
    :back_typed => :(begin a = copy(x); b = typed(a); raise!(a, x[1]); b end),
    :back_in_loop => :(begin a = copy(x); b = copy(x); for i in 1:2; b = itself(a); raise!(a, x[i]); end; b end),
    :back_after_loop => :(begin a = copy(x); b = after_loop(a); raise!(a, x[1]); b end),
    :back_like => :(begin a = copy(x); b = like(a, x); raise!(a, x[1]); b end),
    :back_and_write => :(begin a = copy(x); b = itself(a); raise_all!(a, x[1]); b end),
    :back_keyword => :(begin a = copy(x); b = keyword(a); raise!(a, x[1]); b end),
    :within_back => :(inside_back(x, x[1])),
    :within_index => :(inside_index(x, x[1])),
    :within_named => :(inside_named(x, x[1])),
    :within_tuple => :(inside_tuple(x, x[1])),
]
# JAX has no statement for these, as where the function is `@traceable`.
const REFUSED = [
    :back_in_branch => :(begin a = copy(x); b = copy(x); if x[1] > 0; b = itself(a); end; raise!(a, x[1]); b end),
    :back_either => :(begin a = copy(x); b = either(a, 2 .* x); raise!(a, x[1]); b end),
    :back_kept => :(begin a = copy(x); b = kept(a, x[1]); raise!(a, x[3]); b end),
    :back_kept_through => :(begin a = copy(x); b = kept_through(a, x[1]); raise!(a, x[3]); b end),
    :back_paired => :(begin a = copy(x); b = paired(a); raise!(a, x[1]); b[1] end),
    :back_named => :(begin a = copy(x); b = named(a); raise!(a, x[1]); b.whole end),
    :back_entry => :(begin a = copy(x); t = (a, x); b = entry(t); raise!(a, x[1]); b end),
    :back_entry_written => :(begin a = copy(x); t = (a, x); b = entry(t); raise!(b, x[1]); a end),
    :back_entry_of => :(begin a = copy(x); b = entry_of((a, x)); raise!(a, x[1]); b end),
    :back_real_kept => :(begin a = copy(x); b = real_kept(a); raise!(a, x[1]); b end),
    :back_field => :(begin a = copy(x); t = (; whole = a, n = 1.0); b = whole(t); raise!(a, x[1]); b end),
    :back_part => :(begin a = copy(x); b = part(a); raise!(a, x[1]); [b[1], b[2], 0.0] end),
    :back_part_written => :(begin a = copy(x); b = part(a); raise!(b, x[1]); a end),
    :back_by_function => :(begin a = copy(x); b = by_function(a); raise!(a, x[1]); b end),
    :back_generated => :(begin a = copy(x); b = generated(a); raise!(a, x[1]); b end),
    :back_copied_list => :(begin a = copy(x); l = copied_list([a, x]); raise!(a, x[1]); l[1] end),
    :back_entry_of_copy => :(begin a = copy(x); b = entry_of_copy([a, x]); raise!(a, x[1]); b end),
    :back_reversed => :(begin a = copy(x); b = reversed_entry(a, x); raise!(a, x[1]); b end),
    :back_splatted => :(begin a = copy(x); b = splatted_entry(a, x); raise!(a, x[1]); b end),
    :back_of_ref => :(begin a = copy(x); b = held_entry(a); raise!(a, x[1]); b end),
    :back_before_rest => :(begin a = copy(x); b = before_rest(a, 1.0, 2.0); raise!(a, x[1]); b end),
    :back_one_of_rest => :(begin a = copy(x); b = one_of_rest(1.0, a); raise!(a, x[1]); b end),
    :back_last_of_rest => :(begin a = copy(x); b = last_of_rest(1.0, a); raise!(a, x[1]); b end),
    :back_all_of_rest => :(begin a = copy(x); b = all_of_rest(1.0, a); raise!(a, x[1]); b[1] end),
    :back_rest_on => :(begin a = copy(x); b = rest_on(1.0, a); raise!(a, x[1]); b end),
    :back_splat_first => :(splat_first(x, x[1])),
    :back_splat_keyword => :(splat_keyword(x, x[1], 1.0)),
    :back_made => :(begin a = copy(x); f = make_kept(x[1]); b = f(a); raise!(a, x[3]); b end),
    :back_made_written => :(begin a = copy(x); f = make_kept(x[1]); b = f(a); raise!(b, x[3]); a end),
    :back_made_known => :(begin a = copy(x); f = make_known(x[1]); b = f(a); raise!(a, x[3]); b end),
    :back_made_called => :(begin a = copy(x); b = call(make_kept(x[1]), a); raise!(a, x[3]); b end),
    :back_made_second => :(begin a = copy(x); f = make_second(x[1]); b = f(x, a); raise!(a, x[3]); b end),
    :back_held => :(begin a = copy(x); f = make_holder(a); b = f(); raise!(a, x[3]); b end),
    :read_held => :(begin a = copy(x); f = make_reader(a); raise!(a, x[3]); x .* f(x[1]) end),
    :traced_made_back => :(begin a = copy(x); f = traced_make_kept(x[1]); b = f(a); raise!(a, x[3]); b end),
    :traced_copied_back => :(begin a = copy(x); l = traced_copied_list([a, x]); raise!(a, x[1]); l[1] end),
    :traced_splatted_back => :(begin a = copy(x); b = traced_splatted_entry(a, x); raise!(a, x[1]); b end),
    :traced_rest_back => :(begin a = copy(x); b = traced_rest(1.0, a); raise!(a, x[1]); b end),
    :traced_before_rest_back => :(begin a = copy(x); b = traced_before_rest(a, 1.0, 2.0); raise!(a, x[1]); b end),
]
# Functions that only read, or give back a new array: the second name is no reason to refuse.
reads(a) = a[1] + a[2]
reads_dotted(a) = sum(2 .* a .+ a .^ 2)
reads_by_function(a, c) = sum(v -> c * v, a)
reads_by_do(a, c) = sum(map(a) do v
    w = v + c
    w * w
end)
@generated reads_generated(a) = :(a[1] + a[2])
copied(a) = copy(a)
copied_entry(l) = copy(l[1])
copied_parts(t) = (; first = copy(t[1]), rest = copy(vec(t[2])))
shaped_copy(l) = vec(reshape(copy(l[1]), 3, 1))
listed_copy(l) = [copy(l[1]), 2 .* l[2]]
copied_rest(more...) = copy(more[1])
doubled(a) = 2 .* a
# It writes into an array that it made itself; the name `a` is then no longer the caller's array.
writes_own!(a, c) = (a = a .+ c; a[1] = 0.0; a[2])
const HARMLESS = [
    :read => :(begin a = copy(x); b = a; s = reads(a); raise!(a, x[1]); b .* s end),
    :read_second => :(begin a = copy(x); b = a; s = reads(b); raise!(a, x[1]); b .* s end),
    :read_dotted => :(begin a = copy(x); b = a; s = reads_dotted(a); raise!(a, x[1]); b .* s end),
    :read_by_function => :(begin a = copy(x); b = a; s = reads_by_function(a, x[1]); raise!(a, x[1]); b .* s end),
    :read_by_do => :(begin a = copy(x); b = a; s = reads_by_do(a, x[1]); raise!(a, x[1]); b .* s end),
    :read_generated => :(begin a = copy(x); b = a; s = reads_generated(a); b .* s end),
    :write_own => :(begin a = copy(x); b = a; s = writes_own!(a, x[1]); b .+ s .* a end),
    :new_copy => :(begin a = copy(x); b = copied(a); raise!(a, x[1]); b end),
    :new_copied_entry => :(begin a = copy(x); b = copied_entry([a, x]); raise!(a, x[1]); b end),
    :new_copied_parts => :(begin a = copy(x); t = copied_parts((a, a)); raise!(a, x[1]); t.first .+ t.rest end),
    :new_shaped_copy => :(begin a = copy(x); b = shaped_copy([a, x]); raise!(a, x[1]); b end),
    :new_listed_copy => :(begin a = copy(x); l = listed_copy([a, x]); raise!(a, x[1]); l[1] .+ x end),
    :new_copied_rest => :(begin a = copy(x); b = copied_rest(a, x); raise!(a, x[1]); b end),
    :new_doubled => :(begin a = copy(x); b = doubled(a); raise!(a, x[1]); b end),
    :new_of_splat => :(splat_copied(x, x[1])),
    :new_of_made => :(begin a = copy(x); f = make_shift(x[1]); b = f(a); raise!(a, x[3]); b end),
    :new_of_called => :(begin a = copy(x); b = call(make_shift(x[1]), a); raise!(a, x[3]); b end),
    :other_of_made => :(begin a = copy(x); f = make_second(x[1]); b = f(a, x); raise!(a, x[3]); b end),
    :steps_of_made => :(begin u = copy(x); f = make_shift(x[1]); k = f(u); u .+= 0.5 .* k; l = f(u); u .+= k .+ l; u end),
    :read_before => :(begin a = copy(x); f = make_reader(a); s = f(x[1]); raise!(a, x[3]); a .* s end),
    :other_of_rest => :(begin a = copy(x); b = one_of_rest(1.0, x, a); raise!(a, x[1]); b end),
]
for (name, body) in [EXPORTED; REFUSED; HARMLESS]
    helper = Symbol(:give_, name)
    @eval @traceable $helper(x) = $body
    @eval @kernel $(Symbol(:kernel_, name))(x::Vector{Float64}) = begin total = sum($helper(x) .* [1.0, 10.0, 100.0]) end
end
kernel_of(name) = getfield(@__MODULE__, Symbol(:kernel_, name))

# `x[1]` and `x[2]` have the other sign in the second.
const XS = ([0.7, -1.3, 2.1], [-0.4, 0.9, 1.6])
slopes(f, x; h = 1e-5) = map(eachindex(x)) do i
    at(d) = f([x[j] + (j == i) * d for j in eachindex(x)])
    (at(h) - at(-h)) / 2h
end

@testset "a plain function and the second name of an array" begin
    names = first.([EXPORTED; HARMLESS])
    sources = [jax_source(kernel_of(name); have = (:x,), want = :total, name = :kernel) for name in names]
    @test all(s -> occursin("def kernel(", string(s)), sources)
    if rk_jax_available()
        there = rk_jax_evaluate_cases([(; src, args = (x,), grad = true, prepare = false) for src in sources for x in XS])
        given = [(name, x) for name in names for x in XS]
        @testset "$name" for ((name, x), answer) in zip(given, there)
            native = prepare(kernel_of(name); have = (:x,), want = :total)
            @test answer.value ≈ native(x)
            @test answer.grad ≈ slopes(native, x) rtol = 1e-6 atol = 1e-8
        end
    end
end

@testset "no statement gives the second name the new entries: `$name`" for name in first.(REFUSED)
    err = try
        jax_source(kernel_of(name); have = (:x,), want = :total, name = :kernel)
        nothing
    catch e
        e
    end
    @test err isa JAXEmissionError
    # On Julia 1.12 the code of `reverse` for a tuple has no translation in the first place.
    name === :back_reversed || @test occursin("shares, and", sprint(showerror, err))
end
end
