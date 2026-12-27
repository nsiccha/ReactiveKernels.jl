# Kernels with branches, for the number type `T` of the module this file is
# included in.

using ReactiveKernels

const V = Vector{T}

@kernel two_names(q::V, k::Int) = begin
    lp = begin
        scale = q[1]
        shift = q[2]
        if k > 0
            scale = scale * q[2]
            shift = exp(scale)
        elseif k == 0
            shift = q[1]
        end
        scale * shift + sum(abs2, q)
    end
end
@kernel only_when(q::V, k::Int) = begin
    lp = begin
        total = q[1]
        if k > 0
            total += q[2]^2
        end
        k > 1 && (total = total * q[1])
        total
    end
end
@kernel arrays_in_arms(q::V, k::Int) = begin
    lp = begin
        if k > 0
            w = q .* 2
        else
            w = exp.(q)
        end
        sum(w .* q)
    end
end
@kernel checked_first(q::V, k::Int) = begin
    lp = begin
        k >= 0 || throw(DomainError(k, "k must not be negative"))
        s = sum(abs2, q)
        if s > 1.0e6
            error("too far out: $s")
        end
        s * q[1]
    end
end
@kernel throws_in_an_arm(q::V, k::Int) = begin
    lp = k > 0 ? sum(log.(q)) : k == 0 ? q[1] * q[2] : throw(ArgumentError("k"))
end
# The arm that is not taken has no value there.
@kernel log_or_zero(q::V, k::Int) = begin
    lp = q[2] + (q[1] > 0 ? log(q[1]) * q[1] : zero(q[1]))
end
@kernel entry_at_an_index(q::V, k::Int) = begin
    lp = begin
        j = k + 1
        r = q[1] < 10 ? q[j] * q[j] * q[1] : q[2]
        r * r
    end
end
# An entry that only one arm reads, and that need not be there for the other.
@kernel third_or_first(q::V, k::Int) = begin
    a = k > 0 ? q[3] * 2 : q[1] * q[1]
    lp = a * q[2]
end
@kernel first_or_none(q::V, k::Int) = begin
    lp = k > 0 ? q[1] * 2 : T(k)
end
@kernel first_or_failure(q::V, k::Int) = begin
    lp = k > 0 ? q[1] * q[2] : throw(DomainError(k))
end
# A function under a name, a tuple without parts, and calls that nobody reads.
@kernel after_a_check(q::V, k::Int) = begin
    lp = begin
        g = exp
        k >= 0 || throw(DomainError(k))
        nothing_here = ()
        q[1] * 2
        abs(sqrt(q[2]))
        g(q[1]) * q[2]
    end
end
# The root is written once, by a line that nobody reads either.
@kernel computed_before(q::V, k::Int) = begin
    lp = begin
        root = sqrt(q[2])
        abs(sqrt(q[2]))
        q[k]
        q[1] * 2
    end
end
# The inner branch reads `q[3]` in both arms, the outer one in one arm.
@kernel third_in_an_arm(q::V, k::Int) = begin
    lp = k > 0 ? (q[1] > 0 ? q[3] * 2 : q[3]) : q[1]
end
# A dot and a `let` on lines of their own.
@kernel lines_of_their_own(q::V, k::Int) = begin
    lp = begin
        sqrt.(q)
        let
            k >= 0 || throw(DomainError(k))
        end
        q[1] * 2
    end
end
@kernel prints_every_entry(q::V, k::Int) = begin
    lp = begin
        println.([1, k])
        q[1]
    end
end
fail(x) = throw(DomainError(x, "too far out"))
@kernel fails_with_a_value(q::V, k::Int) = begin
    lp = k < 0 ? (w = q .* q; fail(sum(w))) : sum(q .* q .* q)
end
@kernel whole_numbers(q::V, k::Int32) = begin
    lp = k > 0 ? k * (k * q[1]) : q[2]
end
@kernel prints_nobody_reads(q::V, k::Int) = begin
    lp = begin
        push!([1], k)
        q[1]
    end
end
@kernel not_in_every_arm(q::V, k::Int) = begin
    lp = begin
        if k > 0
            only_here = q[1]
        end
        only_here * q[2]
    end
end
@kernel of_two_types(q::V, k::Int) = begin
    lp = begin
        if k > 0
            s = q[1]
        else
            s = 1
        end
        s * q[2]
    end
end
