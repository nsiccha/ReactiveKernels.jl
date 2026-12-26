module JAXChangedLengthsTests
# An `if` or a loop can give a vector another length, `if c; v = v[v .> 1]; end`.
# The module kept the length from before beside the new entries: another value,
# without an error. Each form is compared with Julia, its value and its gradient,
# where the branch is taken and where it is not.
using ReactiveKernels, Test
include("jax_python.jl")

# The first two take the branch `x[1] > 0`, the others do not; the last has no entry above 0.
# No entry is at a limit such as `x .> 1`, where the length jumps and there is no derivative.
const INPUTS = ([0.9, 2.1, 4.1], [0.6, 2.4, 4.1, 3.4, 0.8], [-0.4, 2.4, 4.1], [-0.9, -2.1, -3.1])

const BRANCHES = [
    :narrowed => :(let v = x[x .> 0]; if x[1] > 0; v = x[x .> 1]; end; sum(v) + length(v) end),
    :widened => :(let v = x[x .> 1]; if x[1] > 0; v = x[x .> 0]; end; sum(v) + length(v) end),
    :both_arms => :(let v = x[x .> 0]; if x[1] > 0; v = x[x .> 1]; else; v = x[x .> 2]; end; sum(v) + length(v) end),
    :first_assigned => :(let; if x[1] > 0; w = x[x .> 1]; else; w = x[x .> 0]; end; sum(w) + length(w) end),
    :elseif_arm => :(let v = x[x .> 0]; if x[1] > 0.75; v = x[x .> 2]; elseif x[1] > 0; v = x[x .> 1]; end; sum(v) + length(v) end),
    :nested => :(let v = x[x .> 0]; if x[1] > 0; if x[2] > 2.2; v = v[v .> 1]; end; end; sum(v) + length(v) end),
    :from_all => :(let v = x; if x[1] > 0; v = x[x .> 1]; end; sum(v) + length(v) end),
    :to_all => :(let v = x[x .> 0]; if x[1] > 0; v = x; end; sum(v) + length(v) end),
    :to_none => :(let v = x[x .> 0]; if x[1] > 0; v = Float64[]; end; sum(sqrt.(v)) + length(v) end),
    :from_none => :(let v = Float64[]; if x[1] > 0; v = x[x .> 1]; end; sum(sqrt.(v)) + length(v) end),
    :twice_as_long => :(let v = x[x .> 0]; if x[1] > 0; v = vcat(v, v); end; sum(sqrt.(v)) + length(v) end),
    :written_out => :(let v = x[x .> 0]; if x[1] > 0; v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] .* x[2]; end; sum(v) + length(v) end),
    :tuple => :(let t = (x[2], x[x .> 0]); if x[1] > 0; t = (x[3], x[x .> 1]); end; t[1] * sum(t[2]) + length(t[2]) end),
    :record => :(let r = (; v = x[x .> 0], s = 1.0); if x[1] > 0; r = (; v = x[x .> 1], s = x[2]); end; sum(r.v) * r.s + length(r.v) end),
    :matrix => :(let m = x[x .> 0] .* x'; if x[1] > 0; m = x[x .> 1] .* x'; end; sum(m) + size(m, 1) + 10 * size(m, 2) end),
    :list => :(let r = [x[x .> 0], x[x .> 1]]; if x[1] > 0; r = [x[x .> 1], x[x .> 0]]; end; sum(r[1]) + 10 * sum(r[2]) + length(r[1]) end),
    :longer_list => :(let r = [x[x .> 0], x[x .> 1]]; if x[1] > 0; r = [x[x .> 1], x[x .> 0], x[x .> 2]]; end; sum(map(sum, r)) + 10 * length(r) end),
    :other_name => :(let v = x[x .> 0], w = v; if x[1] > 0; v = x[x .> 1]; end; sum(v) + 10 * sum(w) + 100 * length(w) end),
    :local_function => :(let v = x[x .> 0], f = () -> sum(v) + length(v); if x[1] > 0; v = x[x .> 1]; end; f() end),
    :throwing_arm => :(let v = x[x .> 0]; if x[1] > 0; v = x[x .> 1]; elseif x[1] > 100; error("too large"); end; sum(v) + length(v) end),
    :known_condition => :(let v = x[x .> 0]; if length(x) == 3; v = x[x .> 1]; end; sum(v) + length(v) end),
    :in_a_map => :(sum(map(q -> begin v = x[x .> q]; if q > 1; v = v[v .> 2]; end; sum(v) + length(v) end, x))),
    # A count's bound sizes what is allocated from it.
    :count => :(let n = length(x[x .> 0]); if x[1] > 0; n = 9; end; sum(ones(n)) * x[2] end),
    :first_count => :(let; if x[1] > 0; n = 7; else; n = 3; end; sum(ones(n)) * x[2] end),
    :count_in_an_arm => :(let n = length(x[x .> 0]); if x[1] > 0; k = length(x) + 2; n = k; end; sum(ones(n)) * x[2] end),
]
# The vector is the value of the branch, whose arms assign another local too.
const VALUES = [
    :number_beside => :(let n = 0.0; v = if x[1] > 0; n = 1.0; x[x .> 1]; else; n = 2.0; x[x .> 0]; end; sum(v) + length(v) + n end),
    :first_assigned_beside => :(let; v = if x[1] > 0; n = 1.0; x[x .> 1]; else; n = 2.0; x[x .> 0]; end; sum(v) + length(v) + n end),
    :vector_beside => :(let w = x[x .> 0]; v = if x[1] > 0; w = x[x .> 2]; x[x .> 1]; else; x; end; sum(v) + length(v) + 10 * sum(w) + 100 * length(w) end),
    :one_length => :(let n = 0.0, w = x[x .> 1]; v = if x[1] > 0; n = 1.0; w; else; n = 2.0; 2 .* w; end; sum(v) + length(v) + n end),
    :all_or_some => :(let n = 0.0; v = if x[1] > 0; n = 1.0; x; else; n = 2.0; x[x .> 0]; end; sum(v) + length(v) + n end),
    :tuple => :(let n = 0.0; t = if x[1] > 0; n = 1.0; (x[x .> 1], 3.0); else; n = 2.0; (x[x .> 0], 4.0); end; sum(t[1]) * t[2] + length(t[1]) + n end),
    :matrix => :(let n = 0.0; m = if x[1] > 0; n = 1.0; x[x .> 1] .* x'; else; n = 2.0; x[x .> 0] .* x'; end; sum(m) + size(m, 1) + 10 * size(m, 2) + n end),
    :list => :(let n = 0.0; r = if x[1] > 0; n = 1.0; [x[x .> 1], x[x .> 0]]; else; n = 2.0; [x[x .> 0], x[x .> 1]]; end; sum(r[1]) + 10 * sum(r[2]) + length(r[1]) + n end),
    :elseif_arm => :(let n = 0.0; v = if x[1] > 0.75; n = 1.0; x[x .> 2]; elseif x[1] > 0; n = 2.0; x[x .> 1]; else; x[x .> 0]; end; sum(v) + length(v) + n end),
    :known_condition => :(let n = 0.0; v = if length(x) == 3; n = 1.0; x[x .> 1]; else; x[x .> 0]; end; sum(v) + length(v) + n end),
    :throwing_arm => :(let n = 0.0; v = if x[1] > 100; error("too large"); else; n = 2.0; x[x .> 1]; end; sum(v) + length(v) + n end),
    :count_beside => :(let n = length(x[x .> 0]); v = if x[1] > 0; n = 9; x[x .> 1]; else; x; end; sum(ones(n)) * x[2] + sum(v) + length(v) end),
    :in_a_loop => :(let n = 0.0, s = 0.0; for k in 1:3; v = if x[k] > 1; n += 1.0; x[x .> k]; else; x[x .> 0]; end; s += sum(v) + length(v); end; s + n end),
    :in_a_map => :(sum(map(q -> begin n = 0.0; v = if q > 1; n = 1.0; x[x .> q]; else; x[x .> 0]; end; sum(v) + length(v) + n end, x))),
]
const LOOPS = [
    :narrowed => :(let v = x[x .> 0]; for k in 1:2; v = x[x .> k]; end; sum(v) + length(v) end),
    :from_itself => :(let v = x[x .> 0]; for k in 1:2; v = v[v .> k / 2]; end; sum(sqrt.(v)) + length(v) end),
    :to_none => :(let v = x[x .> 0]; for k in 1:2; v = v[v .> 9k]; end; sum(sqrt.(v)) + length(v) + x[1] end),
    :no_step => :(let v = x[x .> 0]; for k in 1:0; v = x[x .> k]; end; sum(v) + length(v) end),
    :branch_in_a_loop => :(let v = x[x .> 0]; for k in 1:3; if k > 1; v = v[v .> k - 1]; end; end; sum(v) + length(v) end),
    :break_out => :(let v = x[x .> 0]; for k in 1:4; length(v) < 3 && break; v = v[v .> k / 2]; end; sum(v) + length(v) end),
    :loop_in_a_loop => :(let v = x[x .> 0]; for k in 1:2, j in 1:2; v = v[v .> k * j / 2]; end; sum(v) + length(v) end),
    :with_a_sum => :(let v = x[x .> 0], s = 0.0; for k in 1:3; s += sum(v) + length(v); v = v[v .> k / 2]; end; s + length(v) end),
    :tuple => :(let t = (1.0, x[x .> 0]); for k in 1:2; t = (t[1] * x[2], x[x .> k]); end; t[1] * sum(t[2]) + length(t[2]) end),
    :list => :(let r = [x[x .> 0], x[x .> 0]]; for k in 1:2; r = [x[x .> k], x[x .> 0]]; end; sum(r[1]) + 10 * sum(r[2]) + length(r[1]) end),
    :in_a_map => :(sum(map(q -> begin v = x[x .> q]; for k in 1:2; v = v[v .> k]; end; sum(v) + length(v) end, x))),
]
# JAX has no reverse derivative of a `while`.
const WHILES = [
    :narrowed => :(let v = x[x .> 0], k = 0.0; while k < 1.5; k += 0.75; v = v[v .> k]; end; sum(v) + length(v) end),
    :read_by_the_test => :(let v = x[x .> 0]; while length(v) > 1; v = v[v .> minimum(v)]; end; sum(v) + length(v) end),
    :same_length => :(let v = x[x .> 0], k = 0.0; while k < 1.5; k += 0.75; v = 2 .* v; end; sum(v) + length(v) end),
]

changed_lengths_kernel(name, body) = Core.eval(@__MODULE__, :(@kernel $(gensym(name))(x::Vector{Float64}) = begin
    out = $body
    return out
end))
cases(kind, forms; grad = true) = [(; name = "$kind: $name, input $k", kernel, args = (x,), have = (:x,), data = (;), want = :out, grad)
                                   for (name, body) in forms for kernel in (changed_lengths_kernel(name, body),)
                                   for (k, x) in enumerate(INPUTS)]

@testset "a vector with another length after an `if` or a loop" begin
    rk_jax_test_cases([cases("if", BRANCHES); cases("value", VALUES); cases("for", LOOPS); cases("while", WHILES; grad = false)])
end

# A local whose length stays crosses alone: the module has no second value for it.
@testset "a length that stays" begin
    kernel = changed_lengths_kernel(:stays, :(let v = x[x .> 0]; if x[1] > 0; v = 2 .* v; end; sum(v) end))
    source = string(jax_source(kernel; want = :out))
    @test !occursin("_rk_lengths_cond", source)
    @test occursin("return (None, v_2)", source)
end
end
