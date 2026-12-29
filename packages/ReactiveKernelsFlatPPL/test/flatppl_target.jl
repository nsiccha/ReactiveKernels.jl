# The text uses a part of FlatPPL that Julia reads the same way, with an
# ifelse that evaluates both arms. A log of an unprotected operand in an arm
# that is not selected therefore throws here, where the target would return a
# NaN derivative.
module FlatPPLFunctions
import SpecialFunctions, LogExpFunctions, LinearAlgebra
const inf = Inf
divide(a, b) = a / b
# The emitted adjustment from floor to truncation must run exactly once.
const div = fld
const invlogit = LogExpFunctions.logistic
atan2(y, x) = atan(y, x)
const loggamma = SpecialFunctions.loggamma
const logsumexp = LogExpFunctions.logsumexp
const lall = all
const lany = any
const lengthof = length
const indicesof = eachindex
const sizeof = size
splitblocks(x, n) = collect(Iterators.partition(x, n))
joinblocks(x) = reduce(vcat, x)
colstack(x) = reduce(hcat, x)
rowstack(x) = permutedims(reduce(hcat, x))
const diag = LinearAlgebra.diag
# FlatPPL averages the triangles, and stops at a singular matrix.
lower_cholesky(m) = Matrix(LinearAlgebra.cholesky(
    LinearAlgebra.Symmetric((m .+ m') ./ 2, :L); check=false).L)
linsolve(m, b) = all(isfinite, m) && LinearAlgebra.det(m) != 0 ? m \ b :
    error("linsolve requires a nonsingular matrix")
record(; fields...) = (; fields...)
cat(xs...) = vcat(xs...)
function scatter(values, n, positions)
    result = zeros(eltype(values), n)
    for (i, v) in zip(positions, values)
        result[i] += v
    end
    result
end
scan(f, init, xs) = columns(accumulate((s, x) -> next_state(s, f(s, x)), xs; init))
scan(f, init, xs, data) = columns(accumulate((s, x) -> next_state(s, f(s, x, data)), xs; init))
# Every state has the fields and the array sizes of the first one.
next_state(a, b) = b
next_state(a::NamedTuple, b) = map(size, a) == map(size, b) ? b :
    error("a scan step changes the shape of its state")
# A scan over a record returns one array for each field.
columns(xs) = xs
columns(xs::Vector{T}) where {T<:NamedTuple} =
    NamedTuple{fieldnames(T)}(map(f -> getfield.(xs, f), fieldnames(T)))
standard_module(name, version) = (name, version) == ("special-functions", "0.1") ?
    (; SpecialFunctions.erf, SpecialFunctions.erfc, SpecialFunctions.erfcx) : error(name)
const NAMES = (:inf, :divide, :div, :loggamma, :logsumexp, :lall, :lany, :lengthof, :indicesof, :sizeof,
    :splitblocks, :joinblocks, :colstack, :rowstack, :diag, :lower_cholesky, :linsolve, :record,
    :cat, :scan, :scatter, :atan2, :invlogit, :standard_module)
end

evaluate(src, d) = target(src)(d)
# Each program, by all that decides it, so that equal texts are compiled once.
const FLATPPL_PROGRAMS = Dict{Any,Any}()
target(src) = get!(FLATPPL_PROGRAMS, (src.name, src.text, src.inputs, src.constants)) do
    m = Module()
    for name in FlatPPLFunctions.NAMES
        Core.eval(m, :(const $name = $(getfield(FlatPPLFunctions, name))))
    end
    Core.eval(m, :(const bound = $((; (Symbol(k) => v for (k, v) in src.constants)...))))
    include_string(m, src.text)
    f = Core.eval(m, Symbol(src.name))
    d -> isempty(src.inputs) ? f : Base.invokelatest(f, (d[n] for n in src.inputs)...)
end
