# C++ translation of the native ODE bridge `rk_ode_rk45_tol` (`native_ode.jl`):
# Boost.odeint's Dormand–Prince 5(4) stepper with its error control and dense
# output, the method native Julia runs as OrdinaryDiffEq's `DP5()` and the one
# Stan's `ode_rk45_tol` runs through the same Boost classes.
#
# Both runtimes take the steps Stan takes: the controlled dense-output stepper
# from `make_dense_output(abstol, reltol, runge_kutta_dopri5)`, a first step of
# 0.1, outputs from the interpolant, and at most `maxsteps` steps between two
# consecutive outputs, counted from `t0`.
# - `runtime=:exceptions` makes Stan's call, `integrate_times`, unchanged.
# - `runtime=:portable` cannot: `integrate_times` and the dense-output
#   stepper's `do_step` report a failed solve only by throwing. Its runtime
#   holds their loop written over the same stepper's `try_step` and
#   `calc_state`, with the two throws replaced by status 9. Compiled from the
#   two runtimes, one problem gives the same numbers bit for bit
#   (`test/test_cpp_ode.jl`).
#
# Around the solver both do what RK's native adapter
# (`ReactiveKernelsSciMLODEExt._native_ode_tol`) does: the same argument
# checks, a right-hand side that must return a state-length vector, and a
# failed solve reported apart from invalid input (`rk_cpp::ode_solve_failure`,
# status 9) where native throws `ReactiveKernels.ODESolveFailure`. A solution
# that is not finite at an output is such a failure too. Boost and
# OrdinaryDiffEq choose different step sequences, so values agree with native
# within the requested tolerances, not to rounding.
#
# The emitted source includes `<boost/numeric/odeint.hpp>` only when the
# kernel makes this call. The result is RK's times-by-states matrix,
# `rk_cpp::matrix<double>` in Julia's column order, which the body reads by
# row and column.

# The runtime parts the emitted body uses beyond the always-present ones.
function _cpp_feature_runtime(ctx)
    matrix = (:matrix in ctx.features || :ode in ctx.features) ?
        (_cpp_is_portable(ctx) ? _cpp_portable_matrix_runtime() : _cpp_matrix_runtime()) : ""
    cube = :cube in ctx.features ? _cpp_cube_runtime(_cpp_is_portable(ctx)) : ""
    # The exception runtime's ODE solve failure is a numerical failure.
    failure = !_cpp_is_portable(ctx) && (:numerical_failure in ctx.features || :ode in ctx.features) ?
        _cpp_numerical_failure_runtime() : ""
    ode = :ode in ctx.features ?
        _cpp_ode_notice() * (_cpp_is_portable(ctx) ? _cpp_portable_ode_runtime() : _cpp_ode_runtime()) : ""
    # Only the portable runtime translates the Eigen calls (`_cpp_linalg!`).
    # Eigen may put a dynamically sized panel of up to 128 KiB on a
    # 64 KiB WebAssembly stack. Set the limit before either Eigen include.
    eigen = :linalg in ctx.features || :matvec in ctx.features ? raw"""
#if defined(__wasm__) && !defined(EIGEN_STACK_ALLOCATION_LIMIT)
#define EIGEN_STACK_ALLOCATION_LIMIT 0
#endif
""" : ""
    linalg = :linalg in ctx.features ? _cpp_eigen_notice() * _cpp_linalg_runtime() : ""
    matvec = :matvec in ctx.features ? _cpp_matvec_runtime() : ""
    complex = (:complex in ctx.features || :fft in ctx.features) ? _cpp_complex_runtime() : ""
    fft = :fft in ctx.features ? _cpp_fft_runtime(_cpp_is_portable(ctx)) : ""
    cumulative = :cumulative in ctx.features ? _cpp_cumulative_runtime(_cpp_is_portable(ctx)) : ""
    step_range = :step_range in ctx.features ? _cpp_step_range_runtime(_cpp_is_portable(ctx)) : ""
    step_range * matrix * cube * failure * ode * eigen * linalg * matvec * complex * fft * cumulative
end

# Retained by the maintainer C exporter as well as in emitted C++.
_cpp_ode_notice() = raw"""
/* RK_CPP_THIRD_PARTY_NOTICE
The ODE integration and dense-output driver adapt Boost.odeint's
integrate/detail/integrate_times.hpp and stepper/dense_output_runge_kutta.hpp.

Copyright 2011-2015 Mario Mulansky
Copyright 2011-2013 Karsten Ahnert
Copyright 2012 Christoph Koke

""" * _cpp_boost_license() * "*/\n"


function _cpp_ode_rk45(ctx, args)
    length(args) >= 7 || _cpp_error(ctx,
        "`rk_ode_rk45_tol` takes (f, y0, t0, ts, reltol, abstol, maxsteps, args...)")
    rhs = args[1]
    rhs isa _CppValue && _cpp_error(ctx,
        "the right-hand side of `rk_ode_rk45_tol` is a runtime value of type ", rhs.T, "; a function is required")
    real(T) = T <: Union{AbstractFloat,Integer} && T !== Bool
    type(value) = value isa _CppValue ? value.T : typeof(value)
    for (what, value) in (("initial state", args[2]), ("output times", args[4]))
        value isa _CppValue && value.T <: AbstractVector && real(eltype(value.T)) || _cpp_error(ctx,
            "the ", what, " of `rk_ode_rk45_tol` has type `", type(value),
            "`; a vector of real numbers is required")
    end
    for (what, value) in (("initial time", args[3]), ("relative tolerance", args[5]),
                          ("absolute tolerance", args[6]))
        value isa _CppValue && real(value.T) || _cpp_error(ctx, "the ", what,
            " of `rk_ode_rk45_tol` has type `", type(value), "`; a real number is required")
    end
    args[7] isa _CppValue && args[7].T <: Integer && args[7].T !== Bool || _cpp_error(ctx,
        "the step limit of `rk_ode_rk45_tol` has type `", type(args[7]), "`; an integer is required")
    y0, t0, ts, reltol, abstol, maxsteps = args[2:7]
    # The right-hand side as a C++ function of (t, y), reading the extra
    # arguments from the enclosing scope, translated in a scope of its own.
    t, y = _cpp_name!(ctx, :ode_time), _cpp_name!(ctx, :ode_state)
    order = ctx.ownership.views.count
    child = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}())
    push!(ctx.stack, "the right-hand side of `rk_ode_rk45_tol`")
    value = _cpp_call(child, rhs, Any[_CppValue(t, Float64), _CppValue(y, Vector{Float64}), args[8:end]...])
    value isa _CppValue && value.T <: AbstractVector && real(eltype(value.T)) || _cpp_error(ctx,
        "it returns a `", type(value), "` for (Float64, Vector{Float64}, ...); a vector of real numbers is required")
    pop!(ctx.stack)
    _cpp_line!(child, "return " * value.code * ";")
    body = _cpp_wrap_array(ctx, child.lines, value.T, value.owned, [value.code], order)
    push!(ctx.features, :ode)
    code = "rk_cpp::ode_rk45([&](double $t, rk_cpp::view<double> $y) {\n  return " * body * ";\n}, " *
        y0.code * ", static_cast<double>(" * t0.code * "), " * ts.code *
        ", static_cast<double>(" * reltol.code * "), static_cast<double>(" * abstol.code *
        "), static_cast<int64_t>(" * maxsteps.code * "))"
    _CppValue(code, Matrix{Float64}, true)
end

_cpp_ode_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_ODE_HPP
#define REACTIVEKERNELS_CPP_ODE_HPP
#include <boost/numeric/odeint.hpp>
namespace rk_cpp {
// A solve the method cannot complete from valid inputs: the step budget
// between two outputs ran out, no step size was accepted, or the solution is
// not finite. Native Julia throws ReactiveKernels.ODESolveFailure there.
struct ode_solve_failure : numerical_failure {
  using numerical_failure::numerical_failure;
};
// Boost.odeint's step-budget hook with a 64-bit limit: at most `limit` steps
// between two observations, as its own max_step_checker counts them.
struct ode_step_budget {
  int64_t limit, steps;
  void reset() { steps = 0; }
  void operator()() {
    if (steps++ >= limit) throw ode_solve_failure("RK ODE exceeded maxsteps between requested outputs");
  }
};
template<class Y0, class Ts>
void ode_check(const Y0& y0, double t0, const Ts& ts, double rtol, double atol, int64_t maxsteps) {
  const int64_t n = length(y0), m = length(ts);
  if (n == 0) throw std::invalid_argument("RK ODE initial state is empty");
  if (m == 0) throw std::invalid_argument("RK ODE output times are empty");
  if (!std::isfinite(t0)) throw std::domain_error("RK ODE initial time");
  for (int64_t i = 1; i <= n; ++i)
    if (!std::isfinite(static_cast<double>(at(y0, i)))) throw std::domain_error("RK ODE initial state");
  if (!(std::isfinite(rtol) && rtol >= 0)) throw std::domain_error("RK ODE relative tolerance");
  if (!(std::isfinite(atol) && atol >= 0)) throw std::domain_error("RK ODE absolute tolerance");
  if (!(rtol > 0 || atol > 0)) throw std::domain_error("RK ODE tolerances are both zero");
  if (maxsteps <= 0) throw std::domain_error("RK ODE step limit");
  double previous = t0;
  for (int64_t k = 1; k <= m; ++k) {
    const double t = static_cast<double>(at(ts, k));
    if (!(std::isfinite(t) && t > previous)) throw std::domain_error("RK ODE output times");
    previous = t;
  }
  if (!std::isfinite(previous - t0)) throw std::domain_error("RK ODE time span");
}
// rk_ode_rk45_tol: dy/dt = rhs(t, y) from (t0, y0), one row per output time.
// This is the call Stan's ode_rk45_tol makes (stan/math/prim/functor/ode_rk45.hpp):
// Boost.odeint's Dormand-Prince 5(4) with dense output, initial step 0.1.
template<class Rhs, class Y0, class Ts>
matrix<double> ode_rk45(Rhs&& rhs, const Y0& y0, double t0, const Ts& ts,
                        double rtol, double atol, int64_t maxsteps) {
  ode_check(y0, t0, ts, rtol, atol, maxsteps);
  const int64_t n = length(y0), m = length(ts);
  if (m > INT64_MAX / n) throw std::overflow_error("RK ODE result size");
  std::vector<double> state(static_cast<size_t>(n)), times(static_cast<size_t>(m) + 1);
  for (int64_t i = 0; i < n; ++i) state[i] = static_cast<double>(at(y0, i + 1));
  times[0] = t0;
  for (int64_t k = 0; k < m; ++k) times[k + 1] = static_cast<double>(at(ts, k + 1));
  matrix<double> result{std::vector<double>(static_cast<size_t>(m * n)), m, n};
  auto system = [&](const std::vector<double>& y, std::vector<double>& dydt, double t) {
    auto&& value = rhs(t, view<double>{y.data(), n});
    if (length(value) != n) throw std::invalid_argument("RK ODE right-hand side length");
    for (int64_t i = 0; i < n; ++i) dydt[i] = static_cast<double>(at(value, i + 1));
  };
  int64_t row = -1;  // the first observation is the initial state
  auto observer = [&](const std::vector<double>& y, double) {
    if (row >= 0) {
      for (int64_t i = 0; i < n; ++i) {
        if (!std::isfinite(y[i])) throw ode_solve_failure("RK ODE solution is not finite");
        result.data[static_cast<size_t>(i * m + row)] = y[i];
      }
    }
    ++row;
  };
  using namespace boost::numeric::odeint;
  try {
    integrate_times(
        make_dense_output(atol, rtol,
                          runge_kutta_dopri5<std::vector<double>, double, std::vector<double>, double>()),
        system, state, times.begin(), times.end(), 0.1, observer, ode_step_budget{maxsteps, 0});
  } catch (const odeint_error& e) {
    throw ode_solve_failure(e.what());
  }
  return result;
}
}
#endif
"""

_cpp_portable_ode_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_PORTABLE_ODE_HPP
#define REACTIVEKERNELS_CPP_PORTABLE_ODE_HPP
#include <boost/numeric/odeint.hpp>
namespace rk_cpp {
// The state type Boost.odeint steps: `n` doubles owned by the call's context.
struct ode_state {
  typedef double value_type;
  typedef double* iterator;
  typedef const double* const_iterator;
  double* data;
  int64_t n;
  context* ctx;
  ode_state() : data(nullptr), n(0), ctx(nullptr) {}
  double* begin() { return data; }
  double* end() { return n == 0 ? data : data + n; }
  const double* begin() const { return data; }
  const double* end() const { return n == 0 ? data : data + n; }
};
inline ode_state ode_allocate(context& ctx, int64_t n) {
  array<double> storage = filled<double>(ctx, n, 0.0);
  ode_state state;
  state.data = storage.data; state.n = storage.n; state.ctx = &ctx;
  return state;
}
}
namespace boost { namespace numeric { namespace odeint {
// Resizeable as std::vector<double> is, whichever true type this Boost version uses.
template<> struct is_resizeable<rk_cpp::ode_state> : is_resizeable<std::vector<double>> {};
template<> struct same_size_impl<rk_cpp::ode_state, rk_cpp::ode_state> {
  static bool same_size(const rk_cpp::ode_state& a, const rk_cpp::ode_state& b) { return a.n == b.n; }
};
template<> struct resize_impl<rk_cpp::ode_state, rk_cpp::ode_state> {
  // The stepper sizes its work states from the caller's state. If the
  // allocation fails, the context carries the error and the work state
  // aliases the caller's, so the step that is running stays inside valid
  // storage; the solve stops at its next error check and publishes nothing.
  static void resize(rk_cpp::ode_state& a, const rk_cpp::ode_state& b) {
    a = rk_cpp::ode_allocate(*b.ctx, b.n);
    if (a.n != b.n) a = b;
  }
};
}}}
namespace rk_cpp {
// rk_ode_rk45_tol: dy/dt = rhs(t, y) from (t0, y0), one row per output time.
// Boost.odeint's Dormand-Prince 5(4) stepper, error control and dense output,
// driven as Stan's ode_rk45_tol drives them (stan/math/prim/functor/ode_rk45.hpp:
// integrate_times over make_dense_output, initial step 0.1, max_step_checker).
// Boost's integrate_times and its dense-output do_step report a failed solve
// only by throwing, which this runtime cannot carry. The loop below is theirs
// (integrate/detail/integrate_times.hpp, dense output stepper;
// stepper/dense_output_runge_kutta.hpp, do_step with first-same-as-last),
// written over the stepper's try_step and calc_state, with the two throws
// replaced by status 9. It takes the same steps and returns the same numbers.
template<class Rhs, class Y0, class Ts>
matrix<double> ode_rk45(context& ctx, Rhs&& rhs, const Y0& y0, double t0, const Ts& ts,
                        double rtol, double atol, int64_t maxsteps) {
  const matrix<double> none{nullptr, 0, 0};
  if (RK_CPP_UNLIKELY(ctx.error)) return none;
  const int64_t n = length(ctx, y0), m = length(ctx, ts);
  if (RK_CPP_UNLIKELY(ctx.error)) return none;
  if (RK_CPP_UNLIKELY(n == 0 || m == 0)) { ctx.error = 1; return none; }
  bool valid = std::isfinite(t0) && std::isfinite(rtol) && rtol >= 0 &&
      std::isfinite(atol) && atol >= 0 && (rtol > 0 || atol > 0) && maxsteps > 0;
  for (int64_t i = 1; valid && i <= n; ++i) valid = std::isfinite(static_cast<double>(get(ctx, y0, i)));
  double previous = t0;
  for (int64_t k = 1; valid && k <= m; ++k) {
    const double t = static_cast<double>(get(ctx, ts, k));
    valid = std::isfinite(t) && t > previous;
    previous = t;
  }
  if (RK_CPP_UNLIKELY(ctx.error)) return none;
  if (RK_CPP_UNLIKELY(!valid || !std::isfinite(previous - t0))) { ctx.error = 4; return none; }
  if (RK_CPP_UNLIKELY(m > INT64_MAX / n)) { ctx.error = 8; return none; }
  array<double> values = filled<double>(ctx, m * n, 0.0);
  ode_state x[2] = {ode_allocate(ctx, n), ode_allocate(ctx, n)};
  ode_state dxdt[2] = {ode_allocate(ctx, n), ode_allocate(ctx, n)};
  ode_state out = ode_allocate(ctx, n);
  if (RK_CPP_UNLIKELY(ctx.error)) return none;
  auto system = [&](const ode_state& y, ode_state& dydt, double t) {
    if (RK_CPP_UNLIKELY(ctx.error)) return;
    owner* mark = ctx.first;
    auto&& value = rhs(t, view<double>{y.data, n});
    if (RK_CPP_UNLIKELY(!ctx.error && length(ctx, value) != n)) ctx.error = 1;
    for (int64_t i = 0; !ctx.error && i < n; ++i) dydt.data[i] = static_cast<double>(get(ctx, value, i + 1));
    release_to(ctx, mark);
  };
  using namespace boost::numeric::odeint;
  auto stepper = make_controlled(atol, rtol, runge_kutta_dopri5<ode_state, double, ode_state, double>());
  for (int64_t i = 0; i < n; ++i) x[0].data[i] = static_cast<double>(get(ctx, y0, i + 1));
  int current = 0;
  bool derivative_ready = false;
  double t = t0, t_old = t0, dt = 0.1;
  const double last = static_cast<double>(get(ctx, ts, m));
  int64_t next = 1, steps = 0;
  while (next <= m) {
    while (next <= m && detail::less_eq_with_sign(static_cast<double>(get(ctx, ts, next)), t, dt)) {
      stepper.stepper().calc_state(static_cast<double>(get(ctx, ts, next)), out, x[1 - current],
                                   dxdt[1 - current], t_old, x[current], dxdt[current], t);
      for (int64_t i = 0; i < n; ++i) {
        if (RK_CPP_UNLIKELY(!std::isfinite(out.data[i]))) { ctx.error = 9; return none; }
        values.data[i * m + (next - 1)] = out.data[i];
      }
      ++next;
      steps = 0;
    }
    if (next > m) break;
    if (!detail::less_eq_with_sign(t + dt, last, dt)) {
      dt = last - t;  // the last step ends on the last output
      derivative_ready = false;
    }
    if (RK_CPP_UNLIKELY(steps++ >= maxsteps)) { ctx.error = 9; return none; }
    if (!derivative_ready) {
      system(x[current], dxdt[current], t);
      derivative_ready = true;
    }
    t_old = t;
    int tries = 0;
    controlled_step_result step = fail;
    do {
      step = stepper.try_step(system, x[current], dxdt[current], t, x[1 - current], dxdt[1 - current], dt);
      if (RK_CPP_UNLIKELY(ctx.error)) return none;
      if (RK_CPP_UNLIKELY(tries++ >= 500)) { ctx.error = 9; return none; }
    } while (step == fail);
    current = 1 - current;
  }
  return matrix<double>{values.data, m, n};
}
}
#endif
"""
