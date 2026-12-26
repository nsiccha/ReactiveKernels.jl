using ReactiveKernelsJAX
documented(M) = Set(b.var for b in keys(Docs.meta(M)))
const RK = ReactiveKernels
const J = ReactiveKernelsJAX
@test :jax_source in documented(J)
@test :jax_driver in documented(J.ProceduresJAX)
@test :jax_function in documented(J.ProceduresJAX)
@test isdisjoint((:jax_source, :jax_driver), documented(RK))
@test issubset((:JAXSource, :JAXFunction, :JAXEmissionError, :jax_data_inputs), documented(RK))
