# Vector-valued constructor arguments retain their Julia broadcast boundary.
# Reuse the whole-event density path for observed built-in laws, independently
# of whether their arguments are data, definitions, or sampled values.

# Expression-only normalization for a constructor known to return one law.
# Cells and scans can use it for latent as well as observed statements: it
# never rewrites to LogDensity or changes `~` into `.~`. An outer Ref shares
# a law only in a broadcasting statement; a Ref operand shares its value
# inside a dotted constructor in either statement role.
function _shared_vector_constructor(rhs; broadcast::Bool=false)
    heads = (:Categorical, :MvNormal, :MvNormalCholesky, :Dirichlet)
    if broadcast && _is_ref_call(rhs)
        inner = _shared_vector_constructor(rhs.args[2])
        Meta.isexpr(inner, :call) && !isempty(inner.args) &&
            inner.args[1] in heads && return inner
        return rhs
    end
    _is_dotted_call(rhs) && rhs.args[1] in heads || return rhs
    args = rhs.args[2].args
    all(a -> a isa Number || _is_ref_call(a), args) || return rhs
    return Expr(:call, rhs.args[1],
        (a isa Number ? a : a.args[2] for a in args)...)
end

