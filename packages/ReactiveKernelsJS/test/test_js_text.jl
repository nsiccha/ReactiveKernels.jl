module TestJSText

# A rule that reads a text a user typed, or rounds a number for display, is written once in
# Julia: its module gives the native kernel's results and errors.

using ReactiveKernels
using ReactiveKernelsJS
using Test

# The distinct positive numbers of a list such as "1, 2.5,, 4", in order.
@traceable function js_text_numbers(text)
    numbers = Float64[]
    for item in split(text, ',')
        entry = strip(item)
        isempty(entry) && continue
        x = tryparse(Float64, entry)
        x !== nothing && isfinite(x) && x > 0 ||
            throw(ArgumentError(string("`", entry, "` is not a positive number")))
        push!(numbers, x)
    end
    sort(numbers)
end
@traceable js_text_kind(text) = startswith(text, "every ") ? "repeated" : occursin(" to ", text) ? "range" :
    endswith(text, '%') || text == "all" ? "share" : "other"
# The same test, with a value that may still be `nothing` where it is used.
@traceable function js_text_total(text)
    total = 0.0
    for item in split(text, [',', ';'])
        x = tryparse(Float64, item)
        item != "-" && (x === nothing || x > 0) || continue
        total += x
    end
    total
end
@traceable js_text_count(words, word) = count(==(word), words)

@kernel js_text_list(text::String) = begin
    numbers = js_text_numbers(text)
end
@kernel js_text_sum(text::String) = begin
    total = js_text_total(text)
end
@kernel js_text_parts(text::String, n::Int) = begin
    parts = split(text, ", "; limit = n)
    words = split(text)
    filled = split(text, (',', ';'); keepempty = false)
    lengths = [length(w) for w in words]
    kind = js_text_kind(text)
    trimmed = String(rstrip(lstrip(text, '0'), ['0', '.']))
end
@kernel js_text_float(text::String) = begin
    x = parse(Float64, text)
end
@kernel js_text_integer(text::String) = begin
    x = parse(Int, text)
end
@kernel js_text_labels(labels::Vector{String}, label::String) = begin
    n = js_text_count(labels, label)
    same = labels .== label
end
@kernel js_text_constant(x::Float64) = begin
    text = x > 0 ? "5\ua0mg \e[1m \u85\0\"\$\\" : "\a🙂\u2028"
    sign = x > 0 ? '+' : '−'
    signed = string(sign, ' ', abs(x))
end
@kernel js_text_digits(x::Float64, n::Int) = begin
    decimals = round(x; digits = n)
    significant = round(x; sigdigits = n)
    down = floor(x; digits = n)
    up = ceil(x; sigdigits = n)
    cut = round(x, RoundToZero; digits = n)
end
@kernel js_text_integer_digits(x::Int, n::Int) = begin
    tens = round(x; digits = -n)
    significant = round(x; sigdigits = n)
end
@kernel js_text_regex(text::String) = begin
    found = occursin(r"[0-9]", text)
end
@kernel js_text_order(a::String, b::String) = begin
    first = a < b
end
@kernel js_text_letter(text::String) = begin
    letter = text[1]
end

function js_text_check(kernel, want, calls)
    native = prepare(kernel; want)
    source = js_source(kernel; want, name = :f)
    ReactiveKernelsJS.default_node() === nothing && return @test_skip "no node on the PATH"
    for (call, result) in zip(calls, js_run(source, :f, calls))
        expected = try
            native(call...)
        catch e
            e
        end
        if expected isa Exception
            @test (call, result.error) == (call, string(nameof(typeof(expected))))
            expected isa MethodError || @test (call, result.message) == (call, expected.msg)
        else
            @test result.error === nothing
            @test isequal((call, result.value), (call, expected))
        end
    end
end

@testset "js_source: text and rounding to digits" begin
    @testset "a list of numbers" begin
        @test !occursin("_rk_any_of", js_source(js_text_list))
        js_text_check(js_text_list, :numbers, [(t,) for t in
            ("1, 2.5,, 4", "", " 3e1 ,.5", "1,x", "1,-2", "inf", "1e400", "4\ua0")])
        js_text_check(js_text_sum, :total, [(t,) for t in ("1,2;-", "-3,4", "1,x")])
    end
    @testset "parts of a text" begin
        js_text_check(js_text_parts, (:parts, :words, :filled, :lengths, :kind, :trimmed), [(t, n) for t in
            ("a, b, c", "every 2 h;,x", "0010.500", "1 to 3", "é🙂 50%", "") for n in (0, 2)])
    end
    @testset "a number in a text" begin
        js_text_check(js_text_float, :x, [(t,) for t in
            (" 1.5\n", "-0", "+.5e1", "Infinity", "nan", "0x1.8p1", "", "1,5", "1e400", "2e-324", "a\"\$\\\t\x01é", "\u200b1")])
        js_text_check(js_text_integer, :x, [(t,) for t in
            (" 12 ", "- 3", "0x1F", "1.0", "", "1 2", "0x", "9223372036854775808")])
    end
    @testset "an integer that JavaScript does not hold exactly" begin
        if ReactiveKernelsJS.default_node() !== nothing
            exact, inexact = js_run(js_source(js_text_integer; name = :f), :f, [("-9007199254740992",), ("9007199254740993",)])
            @test exact.value === -9007199254740992
            @test inexact.error == "InexactError"
        end
    end
    @testset "labels" begin
        js_text_check(js_text_labels, (:n, :same), [(["a", "b", "a"], "a"), (String[], "a"), (["Infinity", "-0"], "-0")])
    end
    @testset "a text written in a kernel" begin
        js_text_check(js_text_constant, (:text, :sign, :signed), [(1.0,), (-1.0,)])
    end
    @testset "a bound text" begin
        native = prepare(js_text_parts; have = (:text, :n), want = :parts, bound = (; text = "a, b, c"))
        source = js_source(native; name = :f)
        @test occursin("const _rk_bound_text = \"a, b, c\";", source)
        if ReactiveKernelsJS.default_node() !== nothing
            @test only(js_run(source, :f, [(2,)])).value == native(2) == ["a", "b, c"]
        end
    end
    @testset "digits" begin
        js_text_check(js_text_digits, (:decimals, :significant, :down, :up, :cut), [(x, n) for x in
            (2.675, 1.005, 0.125, -0.375, 2.5, 123456.789, 999.995, 1e23, 5e-324, 1e-310, 1.7976931348623157e308,
             -0.0, NaN, -Inf) for n in (0, 1, 2, 5, 320, -2, -400)])
        js_text_check(js_text_integer_digits, (:tens, :significant), [(x, n) for x in (0, 15, -25, 999, 123456) for n in 0:3])
    end
    @testset "what a module cannot hold is refused" begin
        @test_throws ReactiveKernels.JSEmissionError js_source(js_text_regex)
        @test_throws ReactiveKernels.JSEmissionError js_source(js_text_order)
        @test_throws ReactiveKernels.JSEmissionError js_source(js_text_letter)
    end
end

end
