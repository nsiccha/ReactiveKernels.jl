# Lines of Julia in `q` and `y`, each as a kernel of its own, against plain Julia, differences and Enzyme.
"What each line gives for `q` and `y`, as a kernel and as a function, in the module `mod`: `(line, kernel, plain)`."
function lines_in(mod::Module, lines)
    map(enumerate(lines)) do (k, line)
        ex, name = Meta.parse(line), Symbol(:line_, k, :_, string(hash(line); base = 36))
        plain = Core.eval(mod, :((q, y) -> $(deepcopy(ex))))
        kernel = Core.eval(mod, :(@kernel $name(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = $ex; end))
        (line, kernel, plain)
    end
end
line_bytes(f::F, q, y) where {F} = (f(q, y); f(q, y); @allocated f(q, y))
"The value and the slope of one line at each `(q, y)` of `inputs`. A line that still makes an array in later calls has its `bytes`, at most."
function check_line((line, kernel, plain), inputs; bytes = 0)
    g = gradient_kernel(kernel; active = :q, want = :lp)
    ours, enzyme = prepare(g), ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    for (q, y) in inputs
        value, slope = ours(q, y)
        @test isapprox(value, plain(copy(q), copy(y)); rtol = 1e-14, atol = 1e-14)
        true_ones = difference((q, y) -> plain(copy(q), copy(y)), (q, y), 1)
        @test close_to(slope, true_ones; tolerance = 1e-8)
        theirs = ask_enzyme(enzyme, q, y)
        theirs === nothing || like_enzyme((slope,), (last(theirs),), (true_ones,); known = 1e-8)
        reused = prepare_nonallocating(g, q, y)
        @test same_in_later_calls(reused, (q, y), (value, slope))
        made = line_bytes(reused, q, y)
        @test made <= bytes
        bytes > 0 && @test_broken made == 0
    end
end
