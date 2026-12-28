module JAXLocalFunctionTests
# A local function reads the variables around it when it is called. The module used the
# values from where the function was made, without an error. Each program runs in Julia
# and as a module, on the device and in `prepare_data`. Where JAX emission cannot give
# the function the new value, it refuses and names the variable.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const PROGRAMS, REFUSED = Any[], Any[]

@traceable stored(x, n) = begin a = x .* 1; f = k -> a[k]; a[1] = 9.0; f(1) + f(2) end
@traceable dotted(x, n) = begin a = x .* 1; f = k -> a[k]; a .= 2 .* x; f(1) + f(2) end
@traceable another_value(x, n) = begin c = x[1]; f = y -> y * c; c = 10 * x[2]; f(3.0) end
@traceable updated(x, n) = begin c = x[1]; f = y -> y * c; c += 1.0; f(3.0) end
@traceable before_and_after(x, n) = begin c = x[1]; f = y -> y * c; s = f(2.0); c = x[2]; s - f(5.0) end
@traceable of_a_tuple(x, n) = begin c = x[1]; f = y -> y * c; c, d = x[2], x[3]; f(3.0) + d end
@traceable of_a_record(x, n) = begin p = (; c = x[1]); f = y -> y * p.c; p = (; c = x[2]); f(3.0) end
@traceable typed(x, n) = begin c = x[1]; f = (y::Float64) -> y * c; c = 10 * x[2]; f(3.0) end
@traceable written_as_function(x, n) = begin c = x[1]; f = function (y); y * c; end; c = 10 * x[2]; f(3.0) end
@traceable second_name(x, n) = begin c = x[1]; f = y -> y * c; g = f; c = 10 * x[2]; g(3.0) + f(1.0) end
@traceable calls_another(x, n) = begin c = x[1]; f = y -> y * c; g = y -> f(y) + 1; c = 4.0 * x[1]; g(1.0) end
@traceable two_functions(x, n) = begin c = x[1]; f = y -> y * c; s = f(1.0); f = y -> y + c; c = 10 * x[2]; s + f(3.0) end
@traceable own_argument(x, n) = begin c = x[1]; f = c -> 2 * c; c = 10 * x[2]; f(3.0) + c end
append!(PROGRAMS, (:stored, :dotted, :another_value, :updated, :before_and_after, :of_a_tuple, :of_a_record,
                   :typed, :written_as_function, :second_name, :calls_another, :two_functions, :own_argument))

# In loops and branches.
@traceable changed_then_called(x, n) = begin c = x[1]; f = y -> y * c; s = 0.0; for i in 1:n; c += x[i]; s += f(1.0); end; s end
@traceable called_then_changed(x, n) = begin c = x[1]; f = y -> y * c; s = 0.0; for i in 1:n; s += f(1.0); c += x[i]; end; s end
@traceable in_an_inner_loop(x, n) = begin c = x[1]; f = y -> y * c; s = 0.0; for i in 1:n; for j in 1:2; c += x[i] * j; end; s += f(1.0); end; s end
@traceable reads_its_own_store(x, n) = begin a = x .* 1; f = k -> a[k]; for i in 2:length(a); a[i] = f(i - 1) + a[i]; end; sum(a) end
@traceable in_a_while(x, n) = begin c = x[1]; f = y -> y * c; k = 0; while k < n; k += 1; c = f(2.0); end; c end
@traceable made_in_the_loop(x, n) = begin s = 0.0; c = 1.0; for i in 1:n; f = y -> y * c; c = x[i]; s += f(2.0); end; s end
@traceable in_a_branch(x, n) = begin c = x[1]; f = y -> y * c; if x[2] > 0; c = 7.0 * x[1]; end; f(1.0) end
@traceable called_in_a_branch(x, n) = begin c = x[1]; f = y -> y * c; c = 10 * x[2]; x[1] > 0 ? f(3.0) : f(4.0) end
@traceable skipped_steps(x, n) = begin c = x[1]; f = y -> y * c; s = 0.0; for i in 1:4; x[i] < 0 && continue; c = x[i]; s += f(2.0); end; s end
append!(PROGRAMS, (:changed_then_called, :called_then_changed, :in_an_inner_loop, :reads_its_own_store, :in_a_while,
                   :made_in_the_loop, :in_a_branch, :called_in_a_branch, :skipped_steps))

# Given to another function.
@traceable helped(g, y) = g(y) + 1
@traceable fills!(a) = begin a[1] = 9.0; nothing end
@traceable makes(c) = y -> y * c
@traceable summed(x, n) = begin c = x[1]; f = y -> y * c; c = 5.0 * x[1]; sum(f, x) end
@traceable mapped(x, n) = begin c = x[1]; f = y -> y * c; c = 5.0 * x[1]; sum(map(f, x)) end
@traceable broadcasted(x, n) = begin c = x[1]; f = y -> y * c; c = 5.0 * x[1]; sum(f.(x)) end
@traceable in_a_do_block(x, n) = begin c = x[1]; f = y -> y * c; c = 10 * x[2]; sum(map(x) do v; f(v); end) end
@traceable in_a_comprehension(x, n) = begin c = x[1]; f = y -> y * c; c = 10 * x[2]; sum([f(v) for v in x]) end
@traceable to_a_helper(x, n) = begin c = x[1]; f = y -> y * c; c = 10 * x[2]; helped(f, 3.0) end
@traceable from_a_helper(x, n) = begin c = x[1]; f = makes(c); c = 10 * x[2]; f(3.0) + c end
append!(PROGRAMS, (:summed, :mapped, :broadcasted, :in_a_do_block, :in_a_comprehension, :to_a_helper, :from_a_helper))

# The array has another name, or a helper writes it.
@traceable through_another_name(x, n) = begin a = x .* 1; b = a; f = k -> a[k]; b[1] = 9.0; f(1) + f(2) end
@traceable through_a_view(x, n) = begin a = x .* 1; v = view(a, 2:3); f = k -> a[k]; v[1] = 9.0; f(1) + f(2) end
@traceable by_a_helper(x, n) = begin a = x .* 1; f = k -> a[k]; fills!(a); f(1) + f(2) end
append!(PROGRAMS, (:through_another_name, :through_a_view, :by_a_helper))

# Nothing changes, or a variable of the same name does.
@traceable unchanged(x, n) = begin c = x[1]; f = y -> y * c; f(2.0) end
@traceable changed_afterwards(x, n) = begin c = x[1]; f = y -> y * c; s = f(2.0); c = x[2]; s + c end
@traceable hidden(x, n) = begin c = x[1]; f = y -> y * c; let c = 100.0; f(1.0) + c end end
@traceable a_loop_of_its_name(x, n) = begin c = x[1]; f = y -> y * c; s = 0.0; for c in 1:n; s += f(1.0) * c; end; s end
@traceable called_in_place(x, n) = begin c = x[1]; (y -> y * c)(3.0) end
append!(PROGRAMS, (:unchanged, :changed_afterwards, :hidden, :a_loop_of_its_name, :called_in_place))

# The two fixed positions are distinct, and a more specific call method
# still has its own body. Exercise both prepare_data and the JAX function.
@traceable fixed_operands(x, n) = begin
    left = Base.Fix1(-, x[1])
    right = Base.Fix2(-, x[n])
    left(x[2]) + 10right(x[2])
end
difference(a, b) = a - b
(f::Base.Fix1{typeof(difference)})(b::Float64) = f.x + b
@traceable specialized_call(x, n) = begin h = Base.Fix1(difference, x[1]); h(x[n]) end
append!(PROGRAMS, (:fixed_operands, :specialized_call))

# The call must write the same array the caller reads on either side of it.
@traceable add_at!(i, a) = begin a[1] += a[i]; a[1] end
@traceable fixed_array(x, n) = begin
    a = copy(x)
    f = Base.Fix2(add_at!, a)
    before_and_after = a[1] + f(n)
    before_and_after + 10a[1]
end

# Refused: the function cannot be written where it is used.
@traceable changed_and_hidden(x, n) = begin c = x[1]; f = y -> y * c; c = 3.0 * x[1]; let c = 100.0; f(1.0) + c end end
@traceable writes_while_it_calls!(a, g) = begin a[1] = 9.0; g(1) end
@traceable written_while_called(x, n) = begin a = x .* 1; f = k -> a[k]; writes_while_it_calls!(a, f) end
@traceable part_of_a_value(x, n) = begin c = x[1]; h = Base.Fix2((y, z) -> y * z * c, 2.0); c = 10 * x[2]; h(3.0) end
@traceable calls_one_made_anew(x, n) = begin c = x[1]; f = y -> y * c; g = y -> f(y) + 1; f = y -> y - c; g(2.0) end
@traceable assigns_a_later_variable(x, n) = begin c = x[1]; f = y -> begin z = y * c; z + 1 end; z = 5.0; f(3.0) + z end
append!(REFUSED, (:changed_and_hidden => "c", :written_while_called => "a", :part_of_a_value => "c",
                  :calls_one_made_anew => "f", :assigns_a_later_variable => "z"))
# `prepare_data` reads by name: it gives Julia's value for these.
const RIGHT_ON_THE_HOST = (:changed_and_hidden, :written_while_called, :part_of_a_value, :fixed_array)

device(f) = Symbol(:device_, f)
host(f) = Symbol(:host_, f)
for f in [PROGRAMS; first.(REFUSED)]
    @eval @kernel $(device(f))(x::V, n::Int) = begin
        total = $f(x, n)
        return total
    end
end
for f in union(PROGRAMS, first.(REFUSED), RIGHT_ON_THE_HOST)
    @eval @kernel $(host(f))(s::Float64, x::V, n::Int) = begin
        q = $f(x, n)
        total = s * q
        return total
    end
end
@kernel in_a_recipe(x::V, n::Int) = begin
    total = let c = x[1]
        f = y -> y * c
        c = 10 * x[2]
        f(3.0)
    end
    return total
end
@kernel in_a_plate(x::V, w::V) = begin
    cells = plate(w, Ref(x)) do v, x
        let c = x[1]
            f = y -> y * c
            c = v * x[2]
            f(3.0)
        end
    end
    total = sum(cells)
    return total
end
# Lists of `prepare_data`, and a function with a name of its own.
@kernel grown_list(s::Float64, y::V) = begin
    q = let out = Float64[]
        f = k -> out[k]
        add!(v) = push!(out, 2 * v)
        for v in y
            add!(v)
        end
        f(1) + f(2)
    end
    total = s * q
    return total
end

const X = [0.5, 1.5, -0.25, 2.0]
getkernel(name) = getglobal(@__MODULE__, name)
const CASES = NamedTuple[]
case(name, kernel, args; have, data, grad) =
    push!(CASES, (; name, kernel, args, have, data, want = :total, grad))
for f in PROGRAMS
    # JAX has no gradient of a `while` loop.
    case("$f", getkernel(device(f)), (X, 3); have = (:x, :n), data = (:n,), grad = f !== :in_a_while)
    case("$f in prepare_data", getkernel(host(f)), (2.0, X, 3); have = (:s, :x, :n), data = (:x, :n), grad = true)
end
for f in RIGHT_ON_THE_HOST
    case("$f in prepare_data", getkernel(host(f)), (2.0, X, 3); have = (:s, :x, :n), data = (:x, :n), grad = true)
end
case("in a recipe", in_a_recipe, (X, 3); have = (:x, :n), data = (:n,), grad = true)
case("in a plate", in_a_plate, (X, [1.0, 2.0, 3.0]); have = (:x, :w), data = (:w,), grad = true)
case("a list that grows", grown_list, (2.0, X); have = (:s, :y), data = (:y,), grad = true)

@testset "a local function reads the present values" begin
    rk_jax_test_cases(CASES)
end

@testset "$f is refused" for (f, name) in REFUSED
    refusal(k; kw...) = try
        jax_source(k; want = :total, kw...)
        ""
    catch e
        e isa JAXEmissionError || rethrow()
        e.message
    end
    @test occursin("`$name`", refusal(getkernel(device(f)); have = (:x, :n), data = (:n,)))
    f in RIGHT_ON_THE_HOST ||
        @test occursin("`$name`", refusal(getkernel(host(f)); have = (:s, :x, :n), data = (:x, :n)))
end

end
