module JAXCompilesOnceTests
using ReactiveKernels, ReactiveKernelsJAX, Test

# A process that translates many small kernels compiles the printer once, not
# once per kernel (snag jax-source-compi-babbad14). Names of ports are in the
# types of the NamedTuples a caller passes and of the checks of declared inputs,
# sources in the types of operations and whole cells in those of plates: a
# function of the printer compiled for one of them is compiled again for the next
# kernel, which took most of a second each.

# Three kernels of every form, which differ in their names alone. No two forms
# share a name either, or one would compile what the next is to be caught at.
module Kernels
using ReactiveKernels
for i in (:first, :second, :third)
    named(s, form) = Symbol(s, :_, form, :_, i)
    ports(form, names...) = map(s -> named(s, form), names)
    let (left, right, total) = ports(:plain, :left, :right, :total)
        @eval @kernel $(Symbol(:plain_, i))($left::Float64, $right::Float64) = begin
            $total = $left * $right + $left
        end
    end
    let (left, right, total) = ports(:plan, :left, :right, :total)
        @eval @kernel $(Symbol(:plan_, i))($left::Float64, $right::Float64) = begin
            $total = $left * $right + $left
        end
    end
    let (left, right, total, other) = ports(:pair, :left, :right, :total, :other)
        @eval @kernel $(Symbol(:pair_, i))($left::Float64, $right::Float64) = begin
            $total = $left * $right
            $other = $total + $left
        end
    end
    let (left, right, total) = ports(:branch, :left, :right, :total)
        @eval @kernel $(Symbol(:branch_, i))($left::Float64, $right::Float64) = begin
            $total = $left > 0 ? log($left) * $right : $right - $left
        end
    end
    let (left, right, total, other) = ports(:child, :left, :right, :total, :other), inner = Symbol(:inner_, i)
        @eval @kernel $inner($left::Float64, $right::Float64) = begin
            $other = $left^2 + $right
        end
        @eval @kernel $(Symbol(:child_, i))($left::Float64, $right::Float64) = begin
            $other = $inner($left, $right)
            $total = $other * $right
        end
    end
    let (left, right, total, other) = ports(:prepared, :left, :right, :total, :other), inner = Symbol(:ready_, i)
        @eval @kernel $(Symbol(:unready_, i))($left::Float64, $right::Float64) = begin
            $other = $left^2 + $right
        end
        @eval const $inner = prepare($(Symbol(:unready_, i)))
        @eval @kernel $(Symbol(:prepared_, i))($left::Float64, $right::Float64) = begin
            $total = $inner($left, $right) * $right
        end
    end
    let (left, right, total) = ports(:own, :left, :right, :total), helper = Symbol(:helper_, i)
        @eval $helper(x) = x > 1 ? x^2 : 3x
        @eval @kernel $(Symbol(:own_, i))($left::Float64, $right::Float64) = begin
            $total = $helper($left) + $right
        end
    end
    let (left, right, total) = ports(:compared, :left, :right, :total)
        @eval @kernel $(Symbol(:compared_, i))($left::Float64, $right::Float64) = begin
            $total = div($left, 2) * $right
        end
    end
    let (left, right, total) = ports(:several, :left, :right, :total), helper = Symbol(:several_types_, i)
        @eval @traceable function $helper(c, d)
            x = c > 0 ? 1 : 2.0
            typeof(d) === Float64 ? x + d : d
        end
        @eval @kernel $(Symbol(:several_, i))($left::Float64, $right::Float64) = begin
            $total = $helper($left, $right)
        end
    end
    let (xs, scale, total) = ports(:store, :xs, :scale, :total), helper = Symbol(:store!_, i)
        @eval @traceable function $helper(out, x)
            for k in eachindex(x)
                out[k] = 2 * x[k]
            end
            out
        end
        @eval @kernel $(Symbol(:store_, i))($xs::Vector{Float64}, $scale::Float64) = begin
            $total = sum($helper(similar($xs), $xs)) * $scale
        end
    end
    let (left, right, total) = ports(:given, :left, :right, :total), helper = Symbol(:calls_, i), inner = Symbol(:square_, i)
        @eval @traceable $inner(x) = x * x
        @eval @traceable $helper(f, x) = f(x) + 1.0
        @eval @kernel $(Symbol(:given_, i))($left::Float64, $right::Float64) = begin
            $total = $helper($inner, $left) + $right
        end
    end
    let (left, right, total) = ports(:keyed, :left, :right, :total), helper = Symbol(:scaled_, i)
        @eval @traceable $helper(x; by = 2.0) = x * by
        @eval @kernel $(Symbol(:keyed_, i))($left::Float64, $right::Float64) = begin
            $total = $helper($left; by = 3.0) + $right
        end
    end
    let (xs, scale, x, cells, total) = ports(:plate, :xs, :scale, :x, :cells, :total)
        @eval @kernel $(Symbol(:plate_, i))($xs::Vector{Float64}, $scale::Float64) = begin
            $cells = plate($xs) do $x
                sin($scale * $x) + $x
            end
            $total = sum($cells)
        end
    end
    let (xs, scale, x, y, inner, cells, total) = ports(:nested, :xs, :scale, :x, :y, :inner, :cells, :total)
        @eval @kernel $(Symbol(:nested_, i))($xs::Vector{Float64}, $scale::Float64) = begin
            $cells = plate($xs) do $x
                $inner = plate($xs) do $y
                    $x * $y
                end
                sum($inner) * $scale
            end
            $total = sum($cells)
        end
    end
    let (xs, scale, x, y, next, cells, total) = ports(:scan, :xs, :scale, :x, :y, :next, :cells, :total)
        @eval @kernel $(Symbol(:scan_, i))($xs::Vector{Float64}, $scale::Float64) = begin
            $cells = scan($xs; init = 0.0) do $y, $x
                $next = $scale * $y + $x
                ($next, $next)
            end
            $total = sum($cells)
        end
    end
    let (xs, ys, scale, x, y, twice, cells, total) =
            ports(:data, :xs, :ys, :scale, :x, :y, :twice, :cells, :total)
        @eval @kernel $(Symbol(:data_, i))($xs::Vector{Float64}, $ys::Vector{Float64}, $scale::Float64) = begin
            $twice = $xs .* 2.0
            $cells = plate($twice, $ys) do $x, $y
                $scale * $x - $y
            end
            $total = sum($cells)
        end
    end
end
end

kernel(form, i) = getglobal(Kernels, Symbol(form, :_, i))
port(s, form, i) = Symbol(s, :_, form, :_, i)
named(form, i; entries...) =
    NamedTuple{Tuple(port(k, form, i) for k in keys(entries))}(values(values(entries)))
scalar_types(form, i) = named(form, i; left = Float64, right = Float64)
scalars(form) = i -> jax_source(kernel(form, i); want = port(:total, form, i), types = scalar_types(form, i))
rows(form) = i -> jax_source(kernel(form, i); want = port(:total, form, i),
    types = named(form, i; xs = Vector{Float64}, scale = Float64))
const FORMS = [
    "one operation" => scalars(:plain),
    "a plan" => i -> jax_source(plan(kernel(:plan, i)); types = scalar_types(:plan, i)),
    "a branch" => scalars(:branch),
    "a kernel that calls another" => scalars(:child),
    "a kernel that calls a prepared one" => scalars(:prepared),
    "a kernel that calls a function of its own" => scalars(:own),
    "a kernel that compares types" => scalars(:compared),
    "one with a value of two types" => scalars(:several),
    "one that writes into its argument" => rows(:store),
    "one that takes a function" => scalars(:given),
    "one with a keyword" => scalars(:keyed),
    "a plate" => rows(:plate),
    "a plate in a plate" => rows(:nested),
    "a scan" => rows(:scan),
    "several functions" => i -> jax_source(kernel(:pair, i); types = scalar_types(:pair, i),
        functions = named(:pair, i; value = port(:total, :pair, i),
            both = named(:pair, i; a = port(:total, :pair, i), b = port(:other, :pair, i))),
        function_docs = named(:pair, i; value = "The value."), constants = named(:pair, i; limit = 1.5)),
    "prepared data" => i -> jax_source(kernel(:data, i); want = port(:total, :data, i),
        types = named(:data, i; scale = Float64), data = named(:data, i; xs = [1.0, 2.0], ys = [0.5, 0.25])),
]

# The compiled versions of every function and closure of the printer and of what
# the printers share, and of Base's `task_local_storage`, which is compiled for
# the closure it is given.
function versions()
    found = Set{Any}()
    for home in (ReactiveKernelsJAX, ReactiveKernels.Emission), name in names(home; all = true)
        # `emit` forwards the caller's keywords, whose names are part of their type.
        isdefined(home, name) && !contains(string(name), "#emit#") || continue
        value = getglobal(home, name)
        F = Base.unwrap_unionall(value isa Type ? value : typeof(value))
        F isa DataType && F <: Function && F.name.module === home || continue
        for m in Base.MethodList(F.name.mt), v in Base.specializations(m)
            callee = Base.unwrap_unionall(Base.unwrap_unionall(v.specTypes).parameters[1])
            callee isa DataType && callee.name === F.name && push!(found, v.specTypes)
        end
    end
    union!(found, (v.specTypes for m in methods(task_local_storage) for v in Base.specializations(m)))
end

# `versions` reads the method tables of Julia 1.10, as `test_symbol_invalidation.jl` does.
const COUNTED = VERSION < v"1.11-"

@testset "a further kernel compiles nothing of the printer" begin
    @testset "$form" for (form, translate) in FORMS
        text = translate(:first).text
        translate(:second)
        before = COUNTED ? versions() : Set{Any}()
        further = translate(:third).text
        if COUNTED
            # The list sees the printer: the two kernels before went through this function.
            @test any(v -> v <: Tuple{typeof(ReactiveKernelsJAX._jax_emit!),Vararg}, before)
            @test setdiff(versions(), before) == Set{Any}()
        end
        @test replace(further, "third" => "first") == replace(text, "third" => "first")
    end
end

end # module
