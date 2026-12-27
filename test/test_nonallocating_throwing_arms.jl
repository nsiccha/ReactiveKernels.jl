# A branch that gives several names, and an arm of it that never returns: what
# `prepare_nonallocating` keeps, and that the arm still throws.
using ReactiveKernels, MutatingFunctions, Test

arm_bytes(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); f(args...); @allocated f(args...))

# A branch that gives several names, one arm of which never returns: the names have the
# types of the other arm, so the arrays of the loop are kept.
arm_stop(v) = throw(DomainError(v, "too large"))
arm_after(total, check) = total
for (name, arm) in ((:arm_by_error, :(error("too large"))), (:arm_by_message, :(error("too large: ", v))),
                    (:arm_by_throw, :(throw(DomainError(v, "too large")))), (:arm_by_helper, :(arm_stop(v))))
    @eval @kernel $name(y::Vector{Float64}) = lp = begin
        kept = zeros(Float64, length(y))
        s = 0.0
        check = nothing
        for k in 1:length(y)
            v = y[k]
            (c, w) = if v < 5
                (nothing, v)
            else
                $arm
            end
            kept[k] = w * s
            s = s + v
            check = c
        end
        r = 0.0
        for k in 1:length(y)
            r += kept[k]
        end
        arm_after(r, check)
    end
end
@testset "an arm that never returns has no type (kernel $k)" for (k, kernel) in
        enumerate((arm_by_error, arm_by_message, arm_by_throw, arm_by_helper))
    plain = prepare(kernel; want = :lp)
    for n in (0, 1, 4, 400)
        y = [sin(1.0i) for i in 1:n]
        kept = prepare_nonallocating(kernel, y; want = :lp)
        @test kept(y) == plain(y)
        @test arm_bytes(kept, y) == 0
        # The arm still throws what it threw.
        n > 1 && @test_throws (k <= 2 ? ErrorException : DomainError) kept([y[1:end-1]; 6.0])
        @test kept(y) == plain(y)
    end
end

# In its arm `arm_stop` is another function, which returns.
arm_pair(v) = (nothing, 2)
@kernel arm_by_its_own_name(y::Vector{Float64}) = lp = begin
    kept = zeros(Float64, length(y))
    s = 0.0
    for k in 1:length(y)
        v = y[k]
        (c, w) = if v < 5
            (nothing, v)
        else
            arm_stop = arm_pair
            arm_stop(v)
        end
        kept[k] = w * v
        s = s + kept[k]
    end
    s
end
@testset "an arm whose function has the name of one that never returns" begin
    plain = prepare(arm_by_its_own_name; want = :lp)
    for y in (Float64[], [1.0, 2.0], [1.0, 6.0, 2.0], [6.0, 7.0])
        kept = prepare_nonallocating(arm_by_its_own_name, y; want = :lp)
        @test kept(y) === plain(y) === sum(v < 5 ? v * v : 2v for v in y; init = 0.0)
    end
end
