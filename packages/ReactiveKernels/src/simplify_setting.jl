# Preparation settings: a project preference, overridden by a preparation
# keyword for every preparation nested inside it. Preparations are cached per
# setting (`graphops.jl`).
#
# - `simplify`: whether a preparation applies the stable algebraic rewrites
#   (`stable_rewrites.jl`) and takes shared factors and terms out of summed
#   plates (`summed_plate_factors.jl`). Snag `rk-stable-algebr-e6eb8f42`, user
#   decision
#   `ReactiveKernels:snag.rk-stable-algebr-e6eb8f42/decisions/2026-11-08T04-13-58-283-17d8927`,
#   option 1: on in every preparation, `simplify = false` opts out.
# - `bound_statistics`: whether a bound preparation evaluates a summed squared
#   residual over bound data from least-squares statistics frozen at binding
#   (`bound_statistics.jl`). Snag `bound-data-suffi-7c8369bd`, user decision
#   `ReactiveKernels:snag.bound-data-suffi-7c8369bd/decisions/2026-11-12T12-04-45-460-1gq53h7`,
#   option 1: on by default, `bound_statistics = false` opts out.

# Use the UUID overload of load_preference. Looking up a Module in Preferences
# can write its shared module-to-UUID dictionary during concurrent preparation.
const _PREFERENCE_UUID = Base.PkgId(@__MODULE__).uuid

mutable struct _PreferenceCache{T}
    @atomic value::Union{Nothing,T}
end

function _cached_preference(read_value, cache::_PreferenceCache{T}) where {T}
    cached = @atomic cache.value
    cached === nothing || return cached
    # Concurrent first readers can each load the project preference. Use the
    # first published value, and keep subsequent reads free of preference I/O.
    value = read_value()::T
    old, stored = @atomicreplace cache.value nothing => value
    stored ? value : old::T
end

_clear_preference!(cache::_PreferenceCache) = (@atomic cache.value = nothing)

# The project's preference `name`. Reading one takes the lock that a task loading
# a package holds, which a generated function's generator may not wait for
# (`_in_generator`): one that is first to ask gets the project's preferences as
# they were when this package was loaded (`__init__`). Not while Julia writes a
# package image, which records the preferences that were read for it.
const _LOADED_PREFERENCES = Ref{Union{Nothing,Dict{String,Any}}}(nothing)
function _load_preference(name::String, default)
    loaded = _LOADED_PREFERENCES[]
    loaded !== nothing && _in_generator() && ccall(:jl_generating_output, Cint, ()) == 0 &&
        return get(loaded, name, default)
    Preferences.load_preference(_PREFERENCE_UUID, name, default)
end

struct _PreparationSetting
    # The preference key (`[ReactiveKernels] <name> = false` in the project's
    # `LocalPreferences.toml`) and the preparation keyword.
    name::String
    # The task-local storage key of an enclosing keyword.
    scope::Symbol
    # The preference, read at the first preparation of a process, as the
    # type-stability preferences are (`type_stability.jl`); `__init__` forgets
    # a value read while an image was generated.
    preference::_PreferenceCache{Bool}
end
_PreparationSetting(name::String) =
    _PreparationSetting(name, Symbol(:ReactiveKernels_, name), _PreferenceCache{Bool}(nothing))

const _SIMPLIFY = _PreparationSetting("simplify")
const _BOUND_STATISTICS = _PreparationSetting("bound_statistics")
const _PREPARATION_SETTINGS = (_SIMPLIFY, _BOUND_STATISTICS)

function _setting_preference(s::_PreparationSetting)
    _cached_preference(s.preference) do
        value = _load_preference(s.name, true)
        value isa Bool || throw(ArgumentError(
            "the ReactiveKernels preference `$(s.name)` must be true or false; got $(repr(value))"))
        value
    end
end

# The setting of the preparation in progress: the innermost enclosing keyword,
# else the preference.
_setting(s::_PreparationSetting) =
    get(() -> _setting_preference(s), task_local_storage(), s.scope)::Bool

# `f()` with every preparation inside it, nested ones included, applying (true)
# or not applying (false) the setting; `nothing` keeps the enclosing setting.
_with_setting(f, ::_PreparationSetting, ::Nothing) = f()
_with_setting(f, s::_PreparationSetting, value::Bool) = task_local_storage(f, s.scope, value)
_with_setting(f, s::_PreparationSetting, value) = throw(ArgumentError(
    "`$(s.name)` must be `true`, `false` or `nothing`; got $(repr(value))"))

# `task_local_storage(() -> f(args...), key, value)` for arguments that hold a
# kernel. Base's function is compiled for the type of the function it is given,
# so for a closure over a kernel it is compiled again for every kernel, for a
# type as long as the kernel's. This one is compiled once: pass a named function
# and its arguments, not a closure.
Base.@nospecializeinfer function _with_task_value(
        @nospecialize(f), key::Symbol, @nospecialize(value), @nospecialize(args...))
    storage = task_local_storage()
    had = haskey(storage, key)
    outer = get(storage, key, nothing)
    storage[key] = value
    try
        return f(args...)
    finally
        had ? (storage[key] = outer) : delete!(storage, key)
    end
end

# Whether the preparation in progress applies the stable rewrites.
_simplify() = _setting(_SIMPLIFY)
_with_simplify(f, value) = _with_setting(f, _SIMPLIFY, value)
# Whether the preparation in progress uses bound least-squares statistics.
_bound_statistics() = _setting(_BOUND_STATISTICS)
_with_bound_statistics(f, value) = _with_setting(f, _BOUND_STATISTICS, value)

"""
    with_bound_statistics(f, enabled::Bool = true)

Run `f()` with every preparation it makes, nested ones included, using
(`true`) or not using (`false`) bound least-squares statistics for summed
Gaussian plates, whatever the `bound_statistics` preference says. It is the
`bound_statistics` keyword of [`prepare`](@ref) for preparations made through
an API that does not pass it on, such as a PPL's sampler preparation.
"""
with_bound_statistics(f, enabled::Bool = true) = _with_bound_statistics(f, enabled)
# Both preparation keywords.
_with_settings(f, simplify, bound_statistics) =
    _with_simplify(() -> _with_bound_statistics(f, bound_statistics), simplify)
