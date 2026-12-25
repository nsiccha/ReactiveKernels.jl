# A `plate` or `@node` in a `begin` block or a `let` that sets a name they read.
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
end
