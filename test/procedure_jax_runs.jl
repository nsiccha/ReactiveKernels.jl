# What the tests that run printed procedures in JAX share: the Python to run,
# the case functions in Python, Julia values as Python text, and one run of a
# module. Include this file after `procedure_cases.jl` in a test module that
# has `using ReactiveKernels.Procedures` and `using ReactiveKernelsJAX.ProceduresJAX`.
#
# `RK_JAX_PYTHON` names a Python with `jax` installed (a path, or a command on
# `PATH`).

const PYTHON = let python = get(ENV, "RK_JAX_PYTHON", "")
    isempty(python) ? python : something(Sys.which(python), python)
end
python_available() = !isempty(PYTHON) && isfile(PYTHON)

# The ten functions of `CASE_FUNCTIONS`, in Python.
const CASE_PYTHON = """
def add(x, delta):
    return x + delta


def under(x, limit):
    return x < limit


def pair(x, y):
    return 10 * x + y


def scale(row, factor):
    return row * factor


def total(row):
    return jnp.sum(row)


def gradient(q):
    return -jnp.sum(q * q) / 2, -q


def kick(p, g, h):
    return p + (h / 2) * g


def drift(q, p, h):
    return q + h * p


def zero_columns(col, n):
    return jnp.zeros((col.shape[0], n))


def scale_index(col, i):
    return col * i


# The kernels that `run_together` puts before a loop.
def taken(index):
    return jnp.zeros(index.shape[0], bool)


def rounds(index, taken):
    same = (index[:, None] == index[None, :]) & taken[:, None] & taken[None, :]
    return 1 + jnp.sum(jnp.tril(same, -1), axis=1)


def last_round(rounds):
    return jnp.max(rounds, initial=1)


def now(rounds, number, origin, round):
    at = number - origin
    return jnp.where((0 <= at) & (at < rounds.shape[0]), rounds[at], 1) == round
"""

const DTYPE_NAMES = Dict(Bool => "bool", Int8 => "int8", Int32 => "int32", Int64 => "int64", Float64 => "float64")

# A Julia value as a NumPy expression of the same element type and shape.
py_number(x::Bool) = x ? "True" : "False"
py_number(x::Integer) = string(x)
py_number(x::Float64) = isfinite(x) ? repr(x) : "float(\"$x\")"
py(x::Bool) = "np.bool_($(py_number(x)))"
py(x::Number) = "np.$(DTYPE_NAMES[typeof(x)])($(py_number(x)))"
py(x::Vector) = "np.array([$(join(py_number.(x), ", "))], dtype=\"$(DTYPE_NAMES[eltype(x)])\")"
py(x::Array) = string(py(vec(x)), ".reshape(", size(x), ", order=\"F\")")
py_tuple(items) = isempty(items) ? "()" : "(" * join(items, ", ") * ",)"

# The Python callable a caller passes for a callee.
passed(c::Union{External,KernelCallee}) = String(c.name)
passed(c::Mapped) = passed(c.callee)

# What a Python module that starts with the prelude and the case functions prints.
function run_python(parts...)
    dir = mktempdir()
    path, errors = joinpath(dir, "procedures_jax.py"), joinpath(dir, "stderr.txt")
    write(path, jax_prelude(), "\n\n", CASE_PYTHON, "\n\n", parts...)
    try
        read(pipeline(`$PYTHON $path`; stderr = errors), String)
    catch e
        e isa ProcessFailedException || rethrow()
        error("the printed procedures failed in Python (module at ", path, "):\n", join(last(readlines(errors), 15), "\n"))
    end
end
