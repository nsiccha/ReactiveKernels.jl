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
    nothing
end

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
    message.T === String || _cpp_error(ctx, T, " message must be a translated string")
    status, type = info
    code = _cpp_is_portable(ctx) ? string(status) : "$type($(message.code))"
    _CppValue(code, T)
end

function _cpp_throw!(ctx, args)
    length(args) == 1 || _cpp_error(ctx, "throw requires one exception")
    value = _cpp_value(ctx, only(args))
    _cpp_exception_info(value.T) === nothing && _cpp_error(ctx,
        "throw of ", value.T, " has no C++ exception translation")
    _cpp_guard!(ctx, "true", value.code, value.code)
    _CppValue("", Union{})
end
