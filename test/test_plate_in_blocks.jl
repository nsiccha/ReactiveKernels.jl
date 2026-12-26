# A `plate` or `@node` in a `begin` block or a `let` that sets a name they read, and a `plate` in code that its
# statement does not run once: an arm of a branch, a loop, a function.
using ReactiveKernels, Test

module PlateInBlocks
using ReactiveKernels
const V = Vector{Float64}
@kernel counted(x::V, y::V) = begin
    total = begin
        k = length(y)
        sum(plate(x) do v
            k > 2 ? v : 0.0
        end)
    end
end
# The block sets a name that an input of the kernel has as well.
@kernel shadowed(x::V, k::Float64) = begin
    constant = begin
        k = 2.0
        sum(plate(x) do v
            v * k
        end)
    end
    raised = begin
        k = k + 1
        sum(plate(x) do v
            v * k
        end)
    end
    # The input, and only after that a name of the block.
    before = begin
        s = sum(plate(x) do v
            v * k
        end)
        k = 2.0
        s * k
    end
    argument = begin
        x = 10 .* x
        sum(plate(x) do v
            2v
        end)
    end
    node = begin
        k = 2.0
        @node(k * 3) + sum(x)
    end
    after = k
end
@kernel scoped(x::V, y::V) = begin
    read = let k = length(y), j = k + 1
        sum(plate(x) do v
            v * k * j
        end)
    end
    unread = let k = 3.0
        k + sum(plate(x) do v
            2v
        end)
    end
end
@kernel mixed(x::V) = begin
    total = begin
        a, b = (2.0, 3.0)
        begin
            c::Float64 = a * b
        end
        p = plate(x) do v
            v * c + a
        end
        r = (; a, c = c + b)
        s = sum(p) + r.a + r.c
    end
end
# Blocks whose names no plate reads: they stay as they are, with a write in them too.
@kernel kept(x::V, w::Float64) = begin
    written = begin
        k = zeros(2)
        k[1] = 5.0
        sum(k) + sum(plate(x) do v
            2v
        end)
    end
    own = begin
        v = 100.0
        v + sum(plate(x) do v
            v * w
        end)
    end
end
end

@testset "a plate reads what its block sets" begin
    P, x, y = PlateInBlocks, [1.0, 2.0], [0.5, 0.7, 0.9]
    results(k, args...) = [prepare(k; want)(args...) for want in k.want_names]
    @test prepare(P.counted)([0.3, 0.1], y) == 0.4
    @test results(P.shadowed, x, 100.0) == [6.0, 303.0, 600.0, 60.0, 9.0, 100.0]
    @test results(P.scoped, x, y) == [36.0, 9.0]
    @test prepare(P.mixed)(x) == 33.0
    @test results(P.kept, x, 2.0) == [11.0, 106.0]
end

@testset "a block that cannot be taken apart is refused" begin
    refused(name, body) = (kernel = :(refused(x::Vector{Float64}, k::Float64) = begin
        total = $body
    end); @test_throws "Give `$name` a line of its own" macroexpand(PlateInBlocks, :(@kernel $kernel)))
    # A write into an array of the block, also through a function.
    refused("a", :(begin a = zeros(2); a[1] = 1.0; sum(plate(a) do v; 2v end) end))
    refused("a", :(begin a = zeros(2); b = fill!(a, 1.0); sum(plate(a) do v; 2v end) end))
    refused("a", :(let a = zeros(2); a[1] = 1.0; sum(plate(x) do v; 2v end) end))
    # Two values of one name, and a function that reads a name before the block sets it.
    refused("j", :(begin j = 1.0; j = 2.0; sum(plate(x) do v; j * v end) end))
    refused("f", :(begin f = v -> v * k; k = 2.0; sum(plate(x) do v; f(v) end) end))
    # A block inside of a call.
    refused("k", :(sum(begin k = 2.0; plate(x) do v; k * v end end)))
    refused("g", :(begin g(v) = v * k; sum(plate(x) do v; g(v) end) end))
    refused("g", :(begin function g(v) v * k end; sum(plate(x) do v; g(v) end) end))
    for body in (:(begin g(k) = @node(2k); g(1.0) end), :(begin function g(k) @node(2k) end; g(1.0) end))
        kernel = :(refused(k::Float64) = begin total = $body end)
        @test_throws "straight-line" macroexpand(PlateInBlocks, :(@kernel $kernel))
    end
end

module PlateInBranches
using ReactiveKernels
const V = Vector{Float64}
double(v) = 2v
fails(v) = error("this cell must not run")
@kernel arms(x::V, a::Float64) = begin
    asked = a > 0 ? sum(plate(x) do v
        w = v * a
        w + 1.0
    end) : 0.0
    chain = if a > 2
        sum(plate(x) do v
            fails(v)
        end)
    elseif sum(plate(x, a) do v, b
        v * b
    end) > 5
        k = 2.0
        sum(plate(x) do v
            v * k
        end)
    else
        -1.0
    end
    both = a > 0 && sum(plate(x) do v
        v * a
    end) > 1
end
# The condition always runs, so its `plate` is one of the graph.
@kernel condition(x::V, a::Float64) = begin
    chosen = sum(plate(x) do v
        v * a
    end) > 0 ? sum(plate(x) do v
        double(v)
    end) : -1.0
end
@kernel turns(x::V, n::Int) = begin
    total = let s = 0.0
        for k in 1:n
            s += sum(plate(x) do v
                v * k
            end)
        end
        s
    end
    list = [sum(plate(x) do v
        v * k
    end) for k in 1:n]
end
@kernel inside(x::V, a::Float64) = begin
    y = plate(x) do v
        v > 1 ? sum(plate(x) do u
            u * v
        end) : a
    end
end
# A function's parameter has the name of an input or of a `plate`, in each form of a function.
@kernel functions(x::V, a::Float64) = begin
    p = plate(x) do v
        v * a
    end
    short = begin
        g(a) = sum(plate(x) do v
            v * a
        end)
        g(2.0) + g(3.0)
    end
    typed = begin
        g(a::Float64)::Float64 = sum(plate(x) do v
            v * a
        end)
        g(2.0) + g(3.0)
    end
    long = begin
        function g(a)
            sum(plate(x) do v
                v * a
            end)
        end
        g(2.0) + g(3.0)
    end
    total = begin
        g(p) = sum(p)
        g([1.0, 1.0]) + sum(p)
    end
end
# A name that the code itself gives to something else.
@kernel own(x::V, a::Float64) = begin
    y = a > 0 ? (let plate = (f, z) -> -1.0
        plate(x) do v
            v
        end
    end) : 0.0
end
end

@testset "a plate that its statement does not always run" begin
    P, x = PlateInBranches, [1.0, 2.0]
    results(k, args...) = [prepare(k; want)(args...) for want in k.want_names]
    @test results(P.arms, x, 1.0) == [5.0, -1.0, true]
    @test results(P.arms, x, 2.0) == [8.0, 6.0, true]
    # The arm that is not taken does not run, nor does the condition behind one that holds.
    @test results(P.arms, x, -1.0) == [0.0, -1.0, false]
    @test_throws "must not run" prepare(P.arms; want = :chain)(x, 3.0)
    @test results(P.condition, x, 1.0) == [6.0]
    @test results(P.condition, x, -1.0) == [-1.0]
    @test [prepare(P.functions; want)(x, 100.0) for want in (:short, :typed, :long, :total)] == [15.0, 15.0, 15.0, 302.0]
    @test results(P.turns, x, 3) == [18.0, [3.0, 6.0, 9.0]]
    @test results(P.inside, x, 7.0) == [[7.0, 6.0]]
    @test results(P.own, x, 1.0) == [-1.0]
end
