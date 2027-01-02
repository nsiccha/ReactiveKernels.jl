# `js_source` refuses a call that writes into what the kernel was given, as in Julia
# (`test/test_owned_inputs.jl` of ReactiveKernels), and translates one on a copy.
module TestJSOwnedInputs

using ReactiveKernels, ReactiveKernelsJS, Test

const V = Vector{Float64}

@traceable function bump(x, v)
    x[1] = x[1] + v
    sum(x)
end
@kernel writes(x::V) = s::Float64 = bump(x, 100.0)
@kernel cell_writes(x::V, v::V) = y::V = plate(v, Ref(x)) do vi, xs
    bump(xs, vi)
end
@kernel helper(x::V) = begin
    s::Float64 = bump(copy(x), 100.0)
    t::Float64 = sum(x)
    return s, t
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
# An index that is a choice.
@kernel holds_entry(x::V) = begin
    y::Bool = isassigned(x, ifelse(x[1] > 2.0, 3, 9))
end

@testset "a call that writes into an input is refused" begin
    for (k, advice) in ((writes, "`bump(copy(x), 100.0)`"), (cell_writes, "`bump(copy(xs), vi)`"))
        err = try js_source(k) catch e; e end
        @test err isa ArgumentError && occursin(advice, err.msg)
    end
end
@testset "a call that writes into a copy is translated" begin
    node = ReactiveKernelsJS.default_node()
    if node === nothing
        @test_skip "no node on the PATH"
    else
        mktempdir() do dir
            for (name, k) in ((:helper, helper), (:cells, cells), (:steps, steps), (:holds, holds_entry))
                write(joinpath(dir, "$name.mjs"), js_source(k))
            end
            write(joinpath(dir, "run.mjs"), """
                import { kernel as helper } from "./helper.mjs";
                import { kernel as cells } from "./cells.mjs";
                import { kernel as steps } from "./steps.mjs";
                import { kernel as holds } from "./holds.mjs";
                const x = [3, 1, 2];
                console.log(JSON.stringify([helper(x), cells(x, [1, 10, 100]), steps(x, [1, 10, 100]),
                                            holds(x), holds([1, 1, 2]), x]));
                """)
            @test strip(read(`$node $(joinpath(dir, "run.mjs"))`, String)) ==
                "[[106,6],[7,16,106],[7,23,129],true,false,[3,1,2]]"
        end
        x, v = [3.0, 1.0, 2.0], [1.0, 10.0, 100.0]
        @test prepare(helper)(x) == (106.0, 6.0)
        @test prepare(cells)(x, v) == [7.0, 16.0, 106.0]
        @test prepare(steps)(x, v) == [7.0, 23.0, 129.0]
        @test x == [3.0, 1.0, 2.0]
    end
end

end
