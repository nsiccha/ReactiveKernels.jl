using Test, ReactiveKernels, ReactiveKernelsPPL

@testset "model readers retain requested data-definition aliases" begin
    source = quote
        left = copy(raw)
        right = left
        total = scale * (sum(left) + 2sum(right))
        location ~ Normal(total, 1)
    end
    data = (;raw=[1.0,2.0],scale=2.0)
    bound = bind_data(lower_rkppl(source,data),data)
    built = build_kernel(bound)
    reader = prepare(built.spec;have=(:left,:right,:scale),want=:total)
    @test Tuple(v.name for v in inputs(reader)) == (:left,:right,:scale)
    for n in (0,1,7,31)
        x = Float64.(1:n)
        @test reader(x,copy(x),3.0) == 9sum(x)
        @test_throws ArgumentError reader(x,[x;1.0],3.0)
        residual = prepare(built.spec;have=(:left,:right,:scale),want=:total,
            bound=(;left=x))
        @test residual(copy(x),3.0) == 9sum(x)
        batch = vectorize(residual;batched=:scale,reuse=true,
            schedule=NativeScheduling(workers=1,chunk_size=2))
        @test batch(copy(x),[2.0,3.0]) == [6sum(x),9sum(x)]
        @test x == Float64.(1:n)
    end
end
