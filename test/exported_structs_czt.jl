# Included by test_exported_structs.jl where the environment provides
# FourierTools with `plan_czt` (0.5.2, not registered yet; benchmark/czt holds
# its other acceptance checks): an `AbstractMatrix` struct holding a chirp-z
# plan, its C++ construction and application cut apart, and its derivatives.
import ReactiveKernelsJAX
using FourierTools

# A sine basis sum(sin(m w (x - a)) b_m): a chirp-z transform on a uniform
# grid, stored entries on any other. One struct type holds both.
const SinePlan = typeof(plan_czt(zeros(ComplexF64, 1), (1.0,), (1,), (1,);
    a = cis(0.0), w = cis(0.0), src_center = (1,), dst_center = (1,)))
struct SineBasis <: AbstractMatrix{Float64}
    uniform::Bool
    plan::SinePlan
    shift::Vector{ComplexF64}
    dense::Matrix{Float64}
    terms::Int64
end
@traceable Base.size(A::SineBasis) = (A.uniform ? length(A.shift) : size(A.dense, 1), A.terms)
@traceable function uniform_grid(x)
    n = length(x)
    n > 1 || return false
    step = (x[n] - x[1]) / (n - 1)
    uniform = true
    for i in 1:n
        if abs(x[i] - (x[1] + (i - 1) * step)) > 1e-10
            uniform = false
        end
    end
    uniform
end
@traceable function sine_entries(x, terms, omega)
    S = zeros(length(x), terms)
    for m in 1:terms, i in 1:length(x)
        S[i, m] = sin(m * omega * x[i])
    end
    S
end
@traceable function sine_basis(x, terms, omega)
    uniform = uniform_grid(x)
    n = uniform ? length(x) : 0
    first = uniform ? x[1] : 0.0
    step = uniform ? (x[length(x)] - x[1]) / (length(x) - 1) : 0.0
    phase = omega * first
    plan = plan_czt(zeros(ComplexF64, uniform ? terms : 0), (1.0,), (1,), (n,);
        a = cis(-phase), w = cis(omega * step), src_center = (1,), dst_center = (1,))
    shift = uniform ? cis.(phase .+ (0:(n - 1)) .* (omega * step)) : zeros(ComplexF64, 0)
    dense = uniform ? zeros(0, 0) : sine_entries(x, terms, omega)
    SineBasis(uniform, plan, shift, dense, terms)
end
@traceable function Base.:*(A::SineBasis, b::AbstractVector{Float64})
    A.uniform ? imag.(A.shift .* (A.plan * complex.(b, 0.0))) : A.dense * b
end
@kernel sine_model(x::Vector{Float64}, terms::Int64, omega::Float64, b::Vector{Float64}) = begin
    PHI = sine_basis(x, terms, omega)
    f = PHI * b
    y = sum(abs2, f)
end
sine_reference(x, terms, omega) = [sin(m * omega * t) for t in x, m in 1:terms]

const GRIDS = (uniform = collect(range(-0.7, 1.1; length = 9)), irregular = [0.1, 0.15, 0.9, -0.4],
               single = [0.4], empty = Float64[])
const SINE_B = [0.7, -0.2, 0.4, 0.1, -0.3]

# One data set constructs the basis, then any coefficients apply it: the two
# cuts of the C interface pass the struct as a record of its named fields. A
# first call with no buffers reports each array's size, a second fills them,
# and the apply entry reads those arrays through its input record.
function prepare_apply(x; gradient = false)
    """
    const std::vector<double> x = $(cpp_array(x)), b = $(cpp_array(SINE_B));
    sine_prepare_inputs data{{x.data(), (int64_t)x.size()}, 5, 0.8};
    sine_prepare_outputs made{};
    if (sine_prepare(&data, &made) != 0) return 1;
    auto& A = made.rk_PHI;
    std::vector<std::vector<double>> held;
    auto reserve = [&](auto& a, int64_t n) {
        held.emplace_back(n > 0 ? n : 1);
        a.data = held.back().data();
        a.capacity = n;
    };
    auto reserve_complex = [&](auto& c) {
        reserve(c.rk_re, c.rk_re.length);
        reserve(c.rk_im, c.rk_im.length);
    };
    reserve_complex(A.rk_plan.rk_aw);
    reserve_complex(A.rk_plan.rk_fft_fv);
    reserve_complex(A.rk_plan.rk_wd);
    reserve_complex(A.rk_shift);
    reserve(A.rk_dense, A.rk_dense.rows * A.rk_dense.cols);
    if (sine_prepare(&data, &made) != 0) return 2;
    sine_apply_inputs in{};
    auto& P = in.rk_PHI;
    auto view = [](auto& to, const auto& from) {
        to.rk_re.data = from.rk_re.data;
        to.rk_re.length = from.rk_re.length;
        to.rk_im.data = from.rk_im.data;
        to.rk_im.length = from.rk_im.length;
    };
    P.rk_uniform = A.rk_uniform;
    view(P.rk_plan.rk_aw, A.rk_plan.rk_aw);
    view(P.rk_plan.rk_fft_fv, A.rk_plan.rk_fft_fv);
    view(P.rk_plan.rk_wd, A.rk_plan.rk_wd);
    view(P.rk_shift, A.rk_shift);
    static_assert(sizeof P.rk_plan.rk_pad_ranges == sizeof A.rk_plan.rk_pad_ranges, "same layout");
    static_assert(sizeof P.rk_plan.rk_pad_value == sizeof A.rk_plan.rk_pad_value, "same layout");
    std::memcpy(&P.rk_plan.rk_pad_ranges, &A.rk_plan.rk_pad_ranges, sizeof P.rk_plan.rk_pad_ranges);
    std::memcpy(&P.rk_plan.rk_pad_value, &A.rk_plan.rk_pad_value, sizeof P.rk_plan.rk_pad_value);
    P.rk_dense.data = A.rk_dense.data;
    P.rk_dense.rows = A.rk_dense.rows;
    P.rk_dense.cols = A.rk_dense.cols;
    P.rk_terms = A.rk_terms;
    in.rk_b = {b.data(), (int64_t)b.size()};
    """ * (gradient ? """
    double value;
    std::vector<double> slope(b.size());
    if (sine_apply_gradient(&in, &value, slope.data()) != 0) return 3;
    show(value);
    for (double s : slope) show(s);""" : """
    sine_apply_outputs out{};
    if (sine_apply(&in, &out) != 0) return 3;
    show(out.rk_y);""")
end

@testset "cpp_source separates construction from application" begin
    types = (; PHI = SineBasis, b = Vector{Float64})
    construct = cpp_source(sine_model; have = (:x, :terms, :omega), want = :PHI, name = :sine_prepare,
                           runtime = :portable)
    apply = portable(sine_model, :sine_apply; have = (:PHI, :b), types)
    whole = portable(sine_model, :sine_whole)
    # The C record names the struct's fields; the plan's FFT provider is none.
    for field in fieldnames(SineBasis)
        @test occursin(Regex("\\brk_$field\\b"), cpp_header(construct))
        @test occursin(Regex("\\brk_$field\\b"), cpp_header(apply))
    end
    differentiated = portable(sine_model, :sine_apply; have = (:PHI, :b), types, gradient = :b)
    @test occursin("int sine_apply_gradient(", cpp_header(differentiated))
    if CXX === nothing
        @test_skip "C++ execution requires a C++ compiler"
    else
        for x in GRIDS
            y = sum(abs2, sine_reference(x, 5, 0.8) * SINE_B)
            values = run_cpp([whole], """
    const std::vector<double> x = $(cpp_array(x)), b = $(cpp_array(SINE_B));
    double y;
    if (sine_whole(x.data(), x.size(), 5, 0.8, b.data(), b.size(), &y) != 0) return 1;
    show(y);""")
            @test only(values) ≈ y atol = 1e-11
            @test only(run_cpp([construct, apply], prepare_apply(x))) ≈ y atol = 1e-11
        end
    end
    if ENZYME === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        for x in GRIDS
            S = sine_reference(x, 5, 0.8)
            values = run_cpp([construct, differentiated], prepare_apply(x; gradient = true); enzyme = ENZYME)
            @test values[1] ≈ sum(abs2, S * SINE_B) atol = 1e-11
            @test values[2:end] ≈ 2 .* (S' * (S * SINE_B)) atol = 1e-10
        end
    end
end

@testset "jax_source applies a struct holding a chirp-z plan" begin
    sine = jax_source(sine_model; want = :y, data = (:x, :terms, :omega))
    # Construction from data alone is `prepare_data`'s; the function applies.
    @test occursin("fft", string(sine)) && occursin("def prepare_data(", string(sine))
    if !rk_jax_available()
        @test_skip "JAX execution requires RK_JAX_PYTHON"
    else
        @test run_jax((; sine), """
import sine
b = np.array([0.7, -0.2, 0.4, 0.1, -0.3])
for x in (np.linspace(-0.7, 1.1, 9), np.array([0.1, 0.15, 0.9, -0.4]), np.array([0.4]), np.array([])):
    S = np.sin(0.8 * np.outer(x, np.arange(1, 6)))
    data = sine.prepare_data(x=x, terms=5, omega=0.8)
    value, slope = jax.jit(jax.value_and_grad(lambda b: sine.kernel(b=b, **data)))(b)
    close(value, np.sum((S @ b) ** 2))
    close(slope, 2 * S.T @ (S @ b))
""")
    end
end
