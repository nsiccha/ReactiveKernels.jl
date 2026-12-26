# Whether the gradient of a line is right, refused or wrong, for the tests that go through a whole class of lines.
"A new module, in which the kernels of one line are written."
function a_module()
    m = Module(:Named)
    Core.eval(m, :(using ReactiveKernels, LinearAlgebra))
    Core.eval(m, :(by_entry(x) = sin(x) * x))
    m
end
a_kernel(m, line) = Core.eval(m, Meta.parse("@kernel row(q::Vector{Float64}) = begin; lp::Float64 = $line; end")), Core.eval(m, Meta.parse("q -> $line"))
late(f, xs...; ks...) = Base.invokelatest(f, xs...; ks...)
# Where the gradient is taken, inside of the domain of every function here.
const AT = [0.3, 0.6, 0.9]
# A test can have added methods.
gradient_of(kernel) = late(gradient_kernel, kernel; active = :q, want = :lp)
near(a, b, by) = abs(Base.sub_float(a, b)) <= by
"`:right`, `:refused`, `:throws` where Julia throws, or what is wrong."
function verdict(kernel, plain)
    value, slopes = try
        late(plain, copy(AT)), [(late(plain, [AT[i] + (i == j) * 1e-4 for i in 1:3]) - late(plain, [AT[i] - (i == j) * 1e-4 for i in 1:3])) / 2e-4 for j in 1:3]
    catch; return :throws end
    value isa Float64 && isfinite(value) || return :throws
    g = try gradient_of(kernel) catch e; e isa GradientError ? (return :refused) : (return string("the gradient cannot be made: ", first(sprint(showerror, e), 120))) end
    v, s = try late(late(prepare, g), copy(AT)) catch e; return string("the gradient throws: ", first(sprint(showerror, e), 120)) end
    near(v, value, 1e-9) && all(near(a, c, 1e-5 * (1 + abs(c))) for (a, c) in zip(s, slopes)) ? :right : string(v, " for ", value, ", ", round.(s; digits = 4), " for ", round.(slopes; digits = 4))
end
