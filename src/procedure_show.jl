# The printed form of a procedure, one step per line, for people.

_list(names) = join(names, ", ")
_results(names) = length(names) == 1 ? string(only(names)) : "(" * _list(names) * ")"
_slice_text(array, index, dimension, origin) = string(array, "[", index,
    origin == 1 ? "" : " from $(origin)", "; dimension ", dimension, "]")

_step_label(s::Call) = string(_results(s.outputs), " = ", callee_name(s.callee), "(", _list(s.inputs), ")")
_step_label(s::Assign) = string(_results(s.destinations), " = ", _results(s.sources))
_step_label(s::Copy) = string(s.destination, " = copy ", s.source)
_step_label(s::Literal) = string(s.destination, " = ", s.value)
_size_text(entry::Union{Int,Symbol}) = string(entry)
_size_text(entry::Pair{Symbol,Int}) = string(first(entry), "[axis ", last(entry), "]")
_step_label(s::Reserve) = string(s.destination, " = reserve", s.like !== nothing ? " like $(s.like)" :
    s.size === nothing ? "" : " of size (" * join(map(_size_text, s.size), ", ") * ")")
_step_label(s::ReadSlice) = string(s.destination, " = ", _slice_text(s.array, s.index, s.dimension, s.origin))
_step_label(s::ReplaceSlice) = string(s.destination, " = ", s.array, " with ",
    _slice_text(s.array, s.index, s.dimension, s.origin), s.add ? " += " : " = ", s.value, s.in_place ? " (in place)" : "")
_step_label(s::Positive) = string(s.destination, " = positive count ", s.count)
_step_label(s::If) = string("if ", s.mark === nothing ? s.condition : "$(s.mark)($(s.condition))")
_step_label(s::Repeat) = string("repeat ", s.count,
    s.index === nothing ? "" : " as $(s.index)", s.first == 1 ? "" : " from $(s.first)",
    s.until === nothing ? "" : " until $(s.until)", s.next === nothing ? "" : ", then $(s.next) = the next pass",
    s.at_least_once ? ", at least once" : "", s.independent ? ", passes independent" : "")
_step_label(s::Switch) = string("switch ", s.selector)
_step_label(s::While) = string("while ", s.condition)
_step_label(s::Check) = string("check ", s.condition, " else ", s.site.kind, ": ", repr(s.site.message))

function _show_block(io::IO, block::Block, indent::Int)
    pad = "  "^indent
    for s in block
        if s isa If
            println(io, pad, _step_label(s))
            _show_block(io, s.yes, indent + 1)
            if !isempty(s.no)
                println(io, pad, "else")
                _show_block(io, s.no, indent + 1)
            end
        elseif s isa Repeat
            println(io, pad, _step_label(s))
            _show_block(io, s.body, indent + 1)
        elseif s isa Switch
            println(io, pad, _step_label(s))
            for (k, case) in enumerate(s.cases)
                println(io, pad, "case ", k)
                _show_block(io, case, indent + 1)
            end
        elseif s isa While
            println(io, pad, "loop")
            _show_block(io, s.test, indent + 1)
            println(io, pad, "while ", s.condition)
            _show_block(io, s.body, indent + 1)
        else
            println(io, pad, _step_label(s))
        end
    end
end

function Base.show(io::IO, ::MIME"text/plain", p::Procedure)
    println(io, "procedure ", p.name, "(",
        join((string(n, "::", type_of(p, n)) for n in p.inputs), ", "), ")")
    _show_block(io, p.body, 1)
    print(io, "  return ", length(p.outputs) == 1 ? string(only(p.outputs)) :
        "(" * join((string(f, " = ", n) for (f, n) in zip(p.output_names, p.outputs)), ", ") * ")")
end
Base.show(io::IO, p::Procedure) = print(io, "Procedure(", p.name, ", ", length(p.variables), " names)")
