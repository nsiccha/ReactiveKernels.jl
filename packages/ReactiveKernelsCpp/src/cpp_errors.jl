# Authored exceptions use the same call-local failure path as numerical checks.
# Constructing one does not fail: only `throw` publishes the failure status.
function _cpp_string_literal(message::String)
    # Julia's repr uses escapes such as \$ and \e, which are not C++ escapes.
    # Fixed-width octal escapes also preserve UTF-8 bytes and embedded NULs.
    quoted = IOBuffer()
    print(quoted, '"')
    for byte in codeunits(message)
        if 0x20 <= byte <= 0x7e && byte != UInt8('"') && byte != UInt8('\\')
            write(quoted, byte)
        else
            print(quoted, '\\', string(byte; base = 8, pad = 3))
        end
    end
    print(quoted, '"')
    String(take!(quoted))
end

function _cpp_exception_info(T)
    T === ArgumentError && return (1, "std::invalid_argument")
    T === DimensionMismatch && return (1, "std::invalid_argument")
    T === DomainError && return (4, "std::domain_error")
    T === OverflowError && return (8, "std::overflow_error")
    T === ErrorException && return (10, "std::runtime_error")
    T === AssertionError && return (10, "std::runtime_error")
    # A numerical failure (`ReactiveKernels.NumericalFailure`) has a status of
    # its own beside the ODE solve's 9, so that a caller can reject the point
    # instead of failing (`_cpp_numerical_failure_runtime`).
    T === FactorizationFailure && return (11, "rk_cpp::factorization_failure")
    T === DistributionParameterFailure && return (12, "rk_cpp::distribution_parameter_failure")
    nothing
end

# The exception runtime's numerical failures: `rk_cpp::numerical_failure`, as
# Julia's `ReactiveKernels.NumericalFailure`, is the common base (also for
# `rk_cpp::ode_solve_failure` in cpp_ode.jl). A caller that rejects such a
# point catches it once.
_cpp_numerical_failure_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_NUMERICAL_FAILURE_HPP
#define REACTIVEKERNELS_CPP_NUMERICAL_FAILURE_HPP
namespace rk_cpp {
// A numerical method could not produce a value at a valid input: native Julia
// throws a ReactiveKernels.NumericalFailure there.
struct numerical_failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// A matrix factorization failed at a valid input: native Julia throws
// ReactiveKernels.FactorizationFailure there.
struct factorization_failure : numerical_failure {
  using numerical_failure::numerical_failure;
};
struct distribution_parameter_failure : numerical_failure {
  using numerical_failure::numerical_failure;
};
}
#endif
"""

# An exception of a literal message reads nothing at run time, so the exception
# runtime builds it where it is thrown. Held in a local, it would allocate on
# every path, also where a check passes, which Julia's literal message does
# not. The portable runtime's exception is its status, a number.
struct _CppConstantException end
_cpp_constant_exception(value) = value isa _CppValue && value.literal isa _CppConstantException

function _cpp_exception(ctx, T, args)
    info = _cpp_exception_info(T)
    info === nothing && _cpp_error(ctx, "exception type ", T, " has no C++ translation")
    if T === DomainError
        length(args) in (1, 2) || _cpp_error(ctx, "DomainError requires a value and optional message")
        _cpp_value(ctx, first(args))
        message = length(args) == 2 ? args[2] : _cpp_literal(ctx, "RK DomainError")
    elseif T === AssertionError && isempty(args)
        message = _cpp_literal(ctx, "")
    else
        length(args) == 1 || _cpp_error(ctx, T, " requires one string message in C++ emission")
        message = only(args)
    end
    message = _cpp_value(ctx, message)
    _cpp_julia_type(message.T) === String || _cpp_error(ctx, T, " message must be a translated string")
    status, type = info
    T <: NumericalFailure && !_cpp_is_portable(ctx) && push!(ctx.features, :numerical_failure)
    _cpp_is_portable(ctx) && return _CppValue(string(status), T)
    message.literal isa String || return _CppValue("$type($(message.code))", T)
    _CppValue("$type($(_cpp_literal(ctx, message.literal).code))", T, false, _CppConstantException())
end

function _cpp_throw!(ctx, args)
    length(args) == 1 || _cpp_error(ctx, "throw requires one exception")
    value = _cpp_value(ctx, only(args))
    _cpp_exception_info(value.T) === nothing && _cpp_error(ctx,
        "throw of ", value.T, " has no C++ exception translation")
    _cpp_guard!(ctx, "true", value.code, value.code)
    _CppValue("", Union{})
end

# `_runtime_check(valid, failure)` is `valid || throw(failure)`: a guard on the
# negated predicate, so that a comparison with NaN fails the check as it does
# in Julia. The operands of `failure` are computed before the predicate is
# tested, which alone does not fail. A predicate known while translating leaves
# nothing, or the throw.
function _cpp_runtime_check!(ctx, args)
    length(args) == 2 || _cpp_error(ctx, "`_runtime_check` takes a condition and the exception its failure throws")
    failure = _cpp_value(ctx, args[2])
    _cpp_exception_info(failure.T) === nothing && _cpp_error(ctx,
        "the failure of `_runtime_check` must be a translated exception, got ", failure.T)
    failed = _cpp_call(ctx, !, Any[args[1]])
    decided = _cpp_static_condition(failed)
    decided === true && return _cpp_throw!(ctx, Any[failure])
    decided === false || _cpp_guard!(ctx, failed.code, failure.code, failure.code)
    _CppValue("", Nothing)
end
