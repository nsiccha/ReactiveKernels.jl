module CppDottedKeywordTests
# `f.(x; k = v)`: only the positional arguments broadcast, and a keyword's value goes
# whole to every call (snag `export-of-a-dott-17372765`). Native Julia is the reference.
using Libdl
include("cpp_generator_cases.jl")

@traceable shifted(x; by = 0.0) = x + by
@traceable centred(x; ref) = x - sum(ref) / length(ref)
@traceable scaled(x, y = 1.0; by = 2.0, power::Int = 1) = by * x^power + y
@traceable row_dot(row; weight) = sum(row .* weight)

const CASES = [
    # What is passed.                                                               exceptions  portable
    (:number,          :(sum(shifted.(x; by = b[1]))),                              nothing,    nothing),
    (:before_semicolon, :(sum(scaled.(x, by = b[1]; power = 2))),                   nothing,    nothing),
    (:shorthand,       :(by = 2.0 * b[1]; sum(shifted.(x; by))),                    nothing,    nothing),
    (:defaults,        :(sum(shifted.(x)) + sum(scaled.(x; power = 3))),            nothing,    nothing),
    # `b` has the length of `x`, and each call still takes all of it.
    (:whole_array,     :(sum(abs2, centred.(x; ref = b))),                          nothing,    nothing),
    (:whole_dotted,    :(sum(abs2, centred.(x; ref = b .* 2 .+ x))),                nothing,    nothing),
    (:reference,       :(sum(row_dot.(Ref(x); weight = b) .* x)),                   nothing,    nothing),
    # What broadcasts.
    (:two_arguments,   :(sum(scaled.(x, b; by = 3.0, power = 2))),                  nothing,    nothing),
    (:dotted_argument, :(sum(shifted.(x .* 2 .- b; by = b[1]))),                    nothing,    nothing),
    (:repeated,        :(sum(scaled.(x[1:1], b; by = 3.0))),                        nothing,    nothing),
    (:numbers,         :(shifted.(b[1]; by = x[1])),                                nothing,    nothing),
    # In other expressions. The two calls of `twice` name their keyword alike.
    (:inside_dotted,   :(sum(log1p.(abs2.(shifted.(x; by = b[1]))) .* b .+ 1.0)),   nothing,    nothing),
    (:twice,           :(sum(shifted.(shifted.(x; by = b[1]); by = 3.0 * x[1]))),   nothing,    nothing),
    (:keyword_in_keyword, :(sum(shifted.(x; by = sum(shifted.(b; by = x[1]))))),    nothing,    nothing),
    (:stored,          :(b .= shifted.(x; by = b[1]); b .+= centred.(b; ref = x); sum(abs2, b)), nothing, nothing),
    # Julia computes the arguments, then the keywords, each once, and reads an
    # argument that is a name last.
    (:order,           :(k = 1.0; sum(shifted.(x .* k; by = (k = 5.0; k))) + k),    nothing,    nothing),
    (:argument_first,  :(k = 1.0; sum(shifted.((k = 5.0; x); by = k))),             nothing,    nothing),
    (:once,            :(k = 1.0; sum(shifted.(x; by = (k += 1.0; k))) + k),        nothing,    nothing),
    (:name_last,       :(sum(shifted.(b; by = (b = x .* 3; b[1])))),                nothing,    nothing),
    (:written_between, :(sum(scaled.(b .* 2, b; by = (b[1] = 7.0; b[1])))),         nothing,    nothing),
    # The number of arguments or keywords that a splat passes is not written in the call.
    (:splat,           :(t = (x, b); sum(scaled.(t...; by = 3.0))),                 "a splat beside a keyword", "a splat beside a keyword"),
    (:keyword_splat,   :(t = (; by = 3.0); sum(shifted.(x; t...))),                 "the keyword argument `t...`", "the keyword argument `t...`"),
]
define_cases(CASES)
check_cases(CASES)

@kernel statement(x::Vector{Float64}, a::Float64) = begin
    y::Vector{Float64} = shifted.(x; by = a)
end
@testset "a dotted call with a keyword is one loop over its arguments" begin
    source = cpp_source(statement; want = :y, runtime = :portable)
    @test count(r"for \(int64_t rk_broadcast_index", source) == 1
    @test prepare(statement; want = :y)([1.0, 2.0], 0.5) == [1.5, 2.5]
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed to run the emitted function"
    else
        entry = Libdl.dlsym(Libdl.dlopen(cpp_library(source)), :kernel)
        # The same function at every length, no entries included.
        for x in (Float64[], [1.0], collect(1.0:40.0))
            y, n = fill(NaN, length(x)), Ref(Int64(-1))
            @test ccall(entry, Cint, (Ptr{Float64}, Int64, Float64, Ptr{Float64}, Int64, Ref{Int64}),
                        x, length(x), 0.5, y, length(y), n) == 0
            @test n[] == length(x) && y == prepare(statement; want = :y)(x, 0.5)
        end
    end
end

end
