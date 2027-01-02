# Keep the call out of the counter and its result alive. Otherwise Julia can
# eliminate an unused result, including the allocation this test should catch.
@noinline _kept_call(f::F, args::A) where {F,A<:Tuple} = f(args...)
function kept_bytes(f::F, args::Vararg{Any,N}) where {F,N}
    Base.donotdelete(_kept_call(f, args))
    Base.donotdelete(_kept_call(f, args))
    @allocated Base.donotdelete(_kept_call(f, args))
end
