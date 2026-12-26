# The text of one item's statements.

const _TYPE_NAMES = Dict(:f32 => "f32", :i32 => "i32", :u32 => "u32", :bool => "bool", :pair => "vec2<f32>")
_number(x::Bool, type) = type in (:bool, nothing) ? string(x) : _number(Int(x), type)
function _number(x::Integer, type)
    type === :f32 && return _number(Float64(x), type)
    type === :u32 && return 0 <= x <= typemax(UInt32) ? string(x, "u") : _too_large(x)
    # Julia's largest and smallest number stand for no bound at all.
    x = x === typemax(Int) ? typemax(Int32) : x === typemin(Int) ? typemin(Int32) : x
    typemin(Int32) <= x <= typemax(Int32) || _too_large(x)
    x == typemin(Int32) ? "(-2147483647i - 1i)" : x < 0 ? string("(", x, "i)") : string(x, "i")
end
function _number(x::AbstractFloat, type)
    y = Float32(x)
    isnan(y) && return "special(0x7fc00000u)"
    isinf(x) && return x > 0 ? "special(0x7f800000u)" : "special(0xff800000u)"
    isinf(y) || y == 0 && x != 0 ? _too_large(x) : nothing
    y < 0 || y === -0.0f0 ? string("(", _digits(y), "f)") : string(_digits(y), "f")
end
# Julia writes the largest 32-bit number as 3.4028235e38, the shortest text that reads
# back as it. That decimal lies above the number, and Chrome refuses it in a shader:
# "value cannot be represented as 'f32'". One digit less lies below the number and
# reads back as it, in Julia and on the device. No other number's text lies above the
# largest: the next smaller one is 3.4028233e38.
_digits(y::Float32) = abs(y) == floatmax(Float32) ? string(y < 0 ? "-" : "", "3.4028234e38") : string(y)
_too_large(x) = _refuse("the number ", x, ", which a 32-bit number of WGSL cannot hold")

struct Printer
    io::IOBuffer
    types::Dict{Symbol,Symbol}
end
_type(p::Printer, x::Symbol) = p.types[x]
_type(p::Printer, x::Number) = _scalar(typeof(x))
function _type(p::Printer, x::Expr)
    op, a = x.args[1], x.args[2:end]
    op in (:<, :<=, :(==), :!=, :&&, :||, :!, :is_nan, :is_inf) && return :bool
    op === _PAIR && return :pair
    haskey(_PAIR_FUNCTIONS, op) && return _PAIR_FUNCTIONS[op][3]
    op in (:to, :bits) && return a[1]
    op === :counter && return :i32
    op === :load && return a[1][3] ? :bool : a[1][2]
    op === :select && return _type(p, a[1] isa Number ? a[2] : a[1])
    k = findfirst(y -> !(y isa Number), a)
    _type(p, a[something(k, 1)])
end
_text(p::Printer, x::Symbol, type = nothing) = string(x)
_text(p::Printer, x::Number, type = nothing) = _number(x, something(type, _scalar(typeof(x))))
function _text(p::Printer, x::Expr, type = nothing)
    op, a = x.args[1], x.args[2:end]
    text(y, t = nothing) = _text(p, y, t)
    # The operands of an operator have one type; a literal takes the other's.
    function alike()
        k = findfirst(y -> !(y isa Number), a)
        t = k === nothing ? type : _type(p, a[k])
        map(y -> text(y, t), a)
    end
    if op in (:+, :-, :*, :/, :%, :<, :<=, :(==), :!=, :&, :|, :^, :&&, :||)
        l, r = alike()
        op === :^ && _type(p, a[1]) === :bool && (op = :!=)
        return string("(", l, " ", op, " ", r, ")")
    elseif op in (:neg, :!, :~)
        return string("(", op === :neg ? "-" : op, text(a[1], type), ")")
    elseif op === :to
        a[1] === :bool && return string("((", text(a[2]), " & ", _number(1, _type(p, a[2])), ") != ", _number(0, _type(p, a[2])), ")")
        return a[2] isa Number ? _number(a[2], a[1]) : string(_TYPE_NAMES[a[1]], "(", text(a[2]), ")")
    elseif op === :bits && a[2] isa AbstractFloat && a[1] in (:u32, :i32)
        # Chrome's compiler takes the bits of `-0f` for those of `0f`.
        bits = reinterpret(UInt32, Float32(a[2]))
        return _number(a[1] === :u32 ? bits : reinterpret(Int32, bits), a[1])
    elseif op === :bits
        return string("bitcast<", _TYPE_NAMES[a[1]], ">(", text(a[2]), ")")
    elseif op === :select
        t = something(type, _type(p, a[1] isa Number ? a[2] : a[1]))
        return string("select(", text(a[1], t), ", ", text(a[2], t), ", ", text(a[3]), ")")
    elseif op === :load
        (region, class, bool), at = a
        code = string(region, "_", class, "[", text(at), "]")
        return bool ? string("(", code, " != 0i)") : code
    elseif op === :store
        (region, class, bool), at, value = a
        return string(region, "_", class, "[", text(at), "] = ", bool ? string("select(0i, 1i, ", text(value), ")") : text(value, class))
    elseif op === :counter
        return string("counters[", a[1] isa Int ? a[1] - 1 : text(_op(:-, a[1], 1)), "]")
    elseif op === :set_counter
        return string("counters[", a[1] isa Int ? a[1] - 1 : text(_op(:-, a[1], 1)), "] = ", text(a[2], :i32))
    elseif op in (:shl_int, :lshr_int, :ashr_int)
        a[2] isa Number && a[2] >= 32 && _refuse("a shift by ", a[2], " places, for numbers of 64 bits; those of WGSL have 32")
        fixed = a[2] isa Number
        n, x = fixed ? string(a[2], "u") : string("u32(", text(a[2]), ")"), text(a[1], type)
        signed = something(type, _type(p, a[1])) === :i32
        # WGSL shifts by the remainder of 32.
        op === :ashr_int && signed && return string("(", x, " >> ", fixed ? n : string("min(", n, ", 31u)"), ")")
        moved = op === :shl_int ? string("(", x, " << ", n, ")") :
            signed ? string("bitcast<i32>(bitcast<u32>(", x, ") >> ", n, ")") : string("(", x, " >> ", n, ")")
        fixed ? moved : string("select(", signed ? "0i" : "0u", ", ", moved, ", ", n, " < 32u)")
    elseif op === :taken
        return text(a[1], type)
    else
        # The numbers of a pair, and what makes one, have types of their own.
        own = op === _PAIR || haskey(_PAIR_FUNCTIONS, op)
        return string(op, "(", join(map(y -> text(y, own ? nothing : type), a), ", "), ")")
    end
end

# A name that one place alone assigns and only later statements beside it read is
# a `let` there; others are variables of the function. `early` gets the names that
# a statement reads above the one that assigns them, in the next pass of a loop.
function _places!(places, code, here, early)
    was_set(n) = any(q -> q isa Tuple && first(q) === :set, get(places, n, ()))
    note(x) = foreach(_reads!(Symbol[], x)) do n
        was_set(n) || push!(early, n)
        push!(get!(() -> Set{Any}(), places, n), here)
    end
    for s in code
        if s isa Assign
            note(s.value)
            s.target === nothing || push!(get!(() -> Set{Any}(), places, s.target), here, (:set, objectid(s), here))
        elseif s isa If
            note(s.condition)
            _places!(places, s.yes, (here, objectid(s), true), early); _places!(places, s.no, (here, objectid(s), false), early)
        elseif s isa Loop
            _places!(places, s.body, (here, objectid(s)), early)
        elseif s isa Finish
            note(s.value)
        end
    end
    places
end
_inside(place, outer) = place == outer || place isa Tuple && first(place) !== :set && _inside(first(place), outer)

function _statements(p::Printer, code, own, depth)
    line(parts...) = println(p.io, "  "^depth, parts...)
    for s in code
        if s isa Assign
            s.target === nothing ? line(_text(p, s.value), ";") :
                line(s.target in own ? "let " : "", s.target, s.target in own ? string(": ", _TYPE_NAMES[p.types[s.target]]) : "",
                     " = ", _text(p, s.value, p.types[s.target]), ";")
        elseif s isa If
            if isempty(s.yes)
                isempty(s.no) && continue
                line("if (", _text(p, _folded(_op(:!, s.condition), Dict{Symbol,Any}())), ") {")
                _statements(p, s.no, own, depth + 1)
            else
                line("if (", _text(p, s.condition), ") {")
                _statements(p, s.yes, own, depth + 1)
                isempty(s.no) || (line("} else {"); _statements(p, s.no, own, depth + 1))
            end
            line("}")
        elseif s isa Loop
            line("loop {")
            _statements(p, s.body, own, depth + 1)
            line("}")
        else
            line(s isa Leave ? "break;" : s isa Repeat ? "continue;" : s isa Go ? string("go = ", s.to, "i;") :
                 string("return ", _text(p, s.value, p.types[:return]), ";"))
        end
    end
end
_any(f, code) = any(s -> f(s) || s isa If && (_any(f, s.yes) || _any(f, s.no)) || s isa Loop && _any(f, s.body), code)

function item_text(item::Item; head = "fn item(slot: i32) -> i32", result = :i32)
    code = structured(item)
    p = Printer(IOBuffer(), copy(item.types))
    p.types[:go], p.types[:return] = :i32, result
    early = Set{Symbol}()
    places = _places!(Dict{Symbol,Set{Any}}(), code, :item, early)
    own = Set{Symbol}()
    for (name, all) in places
        set = [q for q in all if q isa Tuple && first(q) === :set]
        length(set) == 1 && !(name in early) && all_inside(all, last(only(set))) && push!(own, name)
    end
    println(p.io, head, " {")
    _any(s -> s isa Go, code) && println(p.io, "  var go: i32 = 0i;")
    for name in sort!([n for (n, all) in places if !(n in own) && any(q -> q isa Tuple && first(q) === :set, all)]; by = string)
        println(p.io, "  var ", name, ": ", _TYPE_NAMES[p.types[name]], ";")
    end
    _statements(p, code, own, 1)
    println(p.io, _ends(code) ? "}" : "  return 0i;\n}")
    String(take!(p.io))
end
all_inside(all, place) = Base.all(q -> q isa Tuple && first(q) === :set || _inside(q, place), all)
