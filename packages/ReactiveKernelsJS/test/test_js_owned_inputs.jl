# A function that writes into its argument gets its own copy in a module too, as in
# Julia (`test/test_owned_inputs.jl` of ReactiveKernels).
module TestJSOwnedInputs

using ReactiveKernels, ReactiveKernelsJS, Test

const V = Vector{Float64}

@traceable function bump(x, v)
    x[1] = x[1] + v
    sum(x)
end
@kernel helper(x::V) = begin
    s::Float64 = bump(x, 100.0)
    t::Float64 = sum(x)
    return s, t
end
# A nested call fills in its defaults in order. The second default and the
# body must both see the input as it was before the first default ran.
@kernel defaults(x::V, s::Float64 = bump(x, 100.0), u::Float64 = sum(x)) = begin
    t::Float64 = s + sum(x)
    return s, t, u
end
@kernel child_defaults(x::V) = begin
    (s::Float64, t::Float64, u::Float64) = defaults(x)
    return s, t, u
end
# Each cell and each step starts from the array as it was.
@kernel cells(x::V, v::V) = begin
    y::V = plate(v, Ref(x)) do vi, xs
        bump(copy(xs), vi)
    end
end
@kernel steps(x::V, v::V) = begin
    y::V = scan(v, Ref(x); init = 0.0) do carry, vi, xs
        c = copy(xs)
        next = carry + bump(c, vi)
        (next, next)
    end
end
# An array within a value that another statement computes.
@traceable bump_first(t) = bump(t.first, 100.0)
@kernel named_field(x::V) = begin
    pair::@NamedTuple{first::V, n::Float64} = (first = x .* 1.0, n = 2.0)
    s::Float64 = bump_first(pair)
    t::Float64 = sum(pair.first)
    return s, t
end
@traceable bump_row(rows) = bump(rows[1], 100.0)
@kernel nested_rows(x::V) = begin
    rows::Vector{V} = [x .* 1.0, x .* 2.0]
    s::Float64 = bump_row(rows)
    t::Float64 = sum(rows[1])
    return s, t
end
# Rows that are one array are one array in the copy too.
@traceable bump_both(rows) = bump(rows[1], 100.0) + sum(rows[2])
@kernel shared_rows(x::V) = begin
    rows::Vector{V} = (r = x .* 1.0; [r, r])
    s::Float64 = bump_both(rows)
    t::Float64 = sum(rows[2])
    return s, t
end
# An index that is a choice.
@kernel holds_entry(x::V) = begin
    y::Bool = isassigned(x, ifelse(x[1] > 2.0, 3, 9))
end

@testset "a function that writes into its argument gets a copy" begin
    node = ReactiveKernelsJS.default_node()
    if node === nothing
        @test_skip "no node on the PATH"
    else
        mktempdir() do dir
            for (name, k) in ((:helper, helper), (:child, child_defaults),
                              (:cells, cells), (:steps, steps), (:named, named_field),
                              (:nested, nested_rows), (:shared, shared_rows), (:holds, holds_entry))
                write(joinpath(dir, "$name.mjs"), js_source(k))
            end
            write(joinpath(dir, "run.mjs"), """
                import { kernel as helper } from "./helper.mjs";
                import { kernel as child } from "./child.mjs";
                import { kernel as cells } from "./cells.mjs";
                import { kernel as steps } from "./steps.mjs";
                import { kernel as named } from "./named.mjs";
                import { kernel as nested } from "./nested.mjs";
                import { kernel as shared } from "./shared.mjs";
                import { kernel as holds } from "./holds.mjs";
                const x = [3, 1, 2];
                console.log(JSON.stringify([helper(x), cells(x, [1, 10, 100]), steps(x, [1, 10, 100]),
                                            named(x), nested(x), shared(x), holds(x), holds([1, 1, 2]), child(x), x]));
                """)
            @test strip(read(`$node $(joinpath(dir, "run.mjs"))`, String)) ==
                "[[106,6],[7,16,106],[7,23,129],[106,6],[106,6],[212,6],true,false,[106,112,6],[3,1,2]]"
        end
        x, v = [3.0, 1.0, 2.0], [1.0, 10.0, 100.0]
        @test prepare(helper)(x) == (106.0, 6.0)
        @test prepare(child_defaults)(x) == (106.0, 112.0, 6.0)
        @test prepare(cells)(x, v) == [7.0, 16.0, 106.0]
        @test prepare(steps)(x, v) == [7.0, 23.0, 129.0]
        @test prepare(shared_rows)(x) == (212.0, 6.0)
        @test x == [3.0, 1.0, 2.0]
    end
end

end
