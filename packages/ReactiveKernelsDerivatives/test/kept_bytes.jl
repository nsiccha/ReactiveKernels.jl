# What a call allocates, for the tests that allow few bytes or none.
#
# A prepared kernel can be compiled into its caller. Where nobody reads its result there, Julia can leave out the work and
# the bytes with it: a plain `@allocated f(x)` gives 0 for an `f` that returns a new `Ref`. So here the call stays a call
# and its result is kept. `counting_bytes.jl` tests that.
#
# A call with very many arguments can take memory of its own, which is counted too: 352 bytes with 40 arrays on Julia
# 1.10.12 and 1.12.7, none with 32.
@noinline kept_call(f::F, args::A) where {F,A<:Tuple} = f(args...)
@noinline keep_result(f::F, args::A) where {F,A<:Tuple} = (Base.donotdelete(kept_call(f, args)); nothing)

"The bytes that `f(args...)` allocates, after two calls that are not counted."
function kept_bytes(f::F, args::Vararg{Any,N}) where {F,N}
    keep_result(f, args)
    keep_result(f, args)
    @allocated keep_result(f, args)
end
