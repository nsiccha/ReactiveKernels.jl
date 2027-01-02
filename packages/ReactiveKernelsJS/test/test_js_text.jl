module TestJSText

# A rule that reads a text a user typed, or rounds a number for display, is written once in Julia.

using ReactiveKernels
using ReactiveKernelsJS
using Test

@traceable js_text_count(text) = length(split(text, ","))
@traceable js_text_rounded(x) = x < 0.05 ? 0.0 : round(x; digits = 2)
@traceable function js_text_numbers(text)
    numbers = Float64[]
    for item in split(text, ',')
        isempty(strip(item)) && continue
        x = tryparse(Float64, strip(item))
        (x === nothing || !isfinite(x) || x <= 0) &&
            throw(ArgumentError(string("`", strip(item), "` is not a number above 0")))
        push!(numbers, x)
    end
    numbers
end

@kernel js_text_list(text::String) = begin
    n = js_text_count(text)
    numbers = js_text_numbers(text)
end
@kernel js_text_dose(text::String) = begin
    share = occursin("%", text)
    every = startswith(text, "every ")
    x = parse(Float64, text)
end
@kernel js_text_digits(x::Float64, n::Int) = begin
    rounded = js_text_rounded(x)
    decimals = round(x; digits = n)
    significant = round(x; sigdigits = n)
end

@testset "js_source: a text input and rounding to digits" begin
    cases = ((js_text_list, (:n, :numbers), [(t,) for t in ("10, 20,, 60", "", "1e3,.5", "1,x", "1,-2", "inf")]),
        (js_text_dose, (:share, :every), [("100% now",), ("every 2",)]),
        (js_text_dose, :x, [(" 2.5 ",), ("2,5",), ("",)]),
        (js_text_digits, (:rounded, :decimals, :significant),
         [(x, n) for x in (2.675, 0.125, 0.01, 123456.789, -2.5, 0.0) for n in (1, 2, 3)]))
    for (kernel, want, calls) in cases
        native, source = prepare(kernel; want), js_source(kernel; want, name = :f)
        ReactiveKernelsJS.default_node() === nothing && (@test_skip "no node on the PATH"; continue)
        for (call, result) in zip(calls, js_run(source, :f, calls))
            expected = try
                native(call...)
            catch e
                e
            end
            expected isa ArgumentError ? (@test (call, result.message) == (call, expected.msg)) :
                @test (call, result.value) == (call, expected)
        end
    end
end

end
