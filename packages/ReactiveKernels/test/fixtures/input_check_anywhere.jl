module InputCheckAnywhere
using ReactiveKernels, Test

# A check may read any value of the kernel. The lowering merges many of them into
# their readers, and has to leave the ones a check reads. Each kernel here goes
# through another rewrite.
const input_check_runs = Ref(0)
input_check_counted(X, v) = (size(v); input_check_runs[] += 1; nothing)
const input_check_data = (; X = [1.0 2.0; 2.0 -1.0; 3.0 0.5], t = [0.1, 0.2, 0.3], y = [0.5, 1.0, 1.5],
                          g = [1, 2, 1], b = [2.0, -1.0], c = 0.7)
macro input_check_kernels(entries...)
    types = (X = :(Matrix{Float64}), t = :(Vector{Float64}), y = :(Vector{Float64}),
             g = :(Vector{Int}), b = :(Vector{Float64}), c = :Float64)
    made = map(entries) do entry
        values, body = entry.args[2], entry.args[3]
        # A kernel for each checked value, and one without a check.
        kernels = map(0:length(values.args)) do _
            name = gensym(:input_check_any)
            (name, Expr(:macrocall, Symbol("@kernel"), __source__,
                        Expr(:(=), Expr(:call, name, (Expr(:(::), k, T) for (k, T) in pairs(types))...), body)))
        end
        (Expr(:tuple, values, Expr(:tuple, first.(kernels)...)), last.(kernels))
    end
    esc(Expr(:block, (k for m in made for k in m[2])..., Expr(:tuple, (m[1] for m in made)...)))
end
const input_check_anywhere = @input_check_kernels(
    (:s, :u, :r) => begin
        s = sum(X); u = exp.(t); r = plate(u, y) do ui, o; s * ui - o; end; out = sum(r)
    end,
    (:u, :w) => begin
        u = plate(t) do ti; (2ti, exp(ti)); end; w = plate(u) do ui; ui[2]; end; out = sum(X) * sum(w)
    end,
    (:u, :v, :r) => begin
        u = exp.(b); v = u[g]; r = plate(v, y) do vi, o; vi * o; end; out = sum(X) * sum(r)
    end,
    (:m, :r) => begin
        m = X * b; r = plate(m, y) do mi, o; (o - mi)^2; end; out = c * sum(r)
    end,
    (:r,) => begin
        r = plate(y) do yi; yi > 1 ? log(yi) * c : yi * c; end; out = sum(X) * sum(r)
    end,
    (:z, :l) => begin
        z = scan(t; init = 0.0) do carry, ti; n = carry * c + ti; (n, n); end; l = z[end]; out = sum(X) * l
    end,
    (:z, :r) => begin
        z = scan(t; init = 0.0) do carry, ti; n = carry * c + ti; (n, n); end
        r = plate(z, y) do zi, o; zi * o; end; out = sum(X) * sum(r)
    end,
    (:w, :v, :r) => begin
        w = reshape(t, 3, 1); v = vec(w); r = plate(v, y) do vi, o; vi * o; end; out = sum(X) * sum(r)
    end,
    (:e, :q) => begin
        m = X * b; e = y .- m; q = sum(abs2, e); out = c * q
    end)
for (values, (_, checked...)) in input_check_anywhere, (value, kernel) in zip(values, checked)
    ReactiveKernels.input_check!(kernel, :X, input_check_counted, :X, value)
end

# Every kernel gives its value with each check, and runs the check, whichever inputs
# are bound. `make` is `prepare`, or `prepare_nonallocating` where MutatingFunctions
# is loaded.
function input_check_everywhere(make)
    have = keys(input_check_data)
    for (values, (plain, checked...)) in input_check_anywhere, (value, kernel) in zip(values, checked)
        for bound in ((), (:X,), (:X, :t, :y))
            data = input_check_data[bound]
            live = Tuple(input_check_data[k] for k in have if !(k in bound))
            expected = make(plain; have, want = :out, bound = data)(live...)
            input_check_runs[] = 0
            @test make(kernel; have, want = :out, bound = data)(live...) ≈ expected
            @test input_check_runs[] >= 1
        end
    end
end
end
