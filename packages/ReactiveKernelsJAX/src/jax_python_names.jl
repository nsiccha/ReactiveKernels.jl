# Which names in the text of a Python function are the module's. A function can have a
# parameter or a local with the name of one of the module's helpers. This follows Python's
# scopes for the statements that the translation and the package's own helpers write.

# `text` with its strings and comments blank, at the same positions.
_py_unquoted(text::AbstractString) = String(replace(text, _PY_QUOTED => quoted -> " "^ncodeunits(quoted)))
# For each byte of `code`, which has no strings, how many brackets are open there. An opening
# bracket and its closing one count as inside.
function _py_depths(code::String)
    depths = Vector{Int}(undef, ncodeunits(code))
    depth = 0
    for (i, c) in enumerate(codeunits(code))
        opens, closes = c in (UInt8('('), UInt8('['), UInt8('{')), c in (UInt8(')'), UInt8(']'), UInt8('}'))
        depth += opens
        depths[i] = depth
        depth -= closes
    end
    depths
end
# Where the bracket at `open` closes.
_py_closing(depths::Vector{Int}, code::String, open::Int) =
    something(findnext(i -> depths[i] == depths[open] && codeunit(code, i) in (UInt8(')'), UInt8(']'), UInt8('}')),
                       eachindex(depths), open), length(depths) + 1)
_py_closing(code::AbstractString, open::Int) = _py_closing(_py_depths(String(code)), String(code), open)

# The parameters written in `from:to`, as the ranges of their names. A default and an
# annotation belong to the scope around the function.
function _py_parameters(code::String, depths::Vector{Int}, from::Int, to::Int, depth::Int)
    found = UnitRange{Int}[]
    start = from
    for i in from:to+1
        i <= to && !(codeunit(code, i) == UInt8(',') && depths[i] == depth) && continue
        m = match(r"^[\s*]*([A-Za-z_]\w*)", SubString(code, start, i - 1))
        m === nothing || push!(found, start + m.offsets[1] - 1 .+ (0:ncodeunits(m[1])-1))
        start = i + 1
    end
    found
end

# The names that the statements in `code`, the body of one function without the functions in
# it, give a value.
function _py_assigned(code::String)
    names, outer = Set{String}(), Set{String}()
    depths = _py_depths(code)
    targets(text) = for m in eachmatch(r"(?<![\w.])[A-Za-z_]\w*(?!\w|\s*[.\[(])", replace(text, r"\[[^\[\]]*\]" => "[]"))
        push!(names, m.match)
    end
    from = 1
    for i in 1:length(depths)+1
        i <= length(depths) && !(depths[i] == 0 && codeunit(code, i) in (UInt8('\n'), UInt8(';'))) && continue
        statement = SubString(code, from, i - 1)
        m = match(r"^\s*(?:global|nonlocal)\s+(.*)$"s, statement)
        if m !== nothing
            union!(outer, (x.match for x in eachmatch(_PY_NAME, m[1])))
        elseif occursin(r"^\s*(?:import|from)\b", statement)
            for part in eachsplit(replace(statement, r"^.*?\bimport\b"s => ""), ',')
                bound = match(r"(?:\bas\s+(\w+)|^[\s(]*(\w+))[\s)]*$", part)
                bound === nothing ? targets(first(eachsplit(part, '.'))) : push!(names, something(bound[1], bound[2]))
            end
        else
            m = match(r"^\s*(?:async\s+)?for\s+(.*?)\s+in\b"s, statement)
            m === nothing || targets(m[1])
            m = match(r"^\s*(?:def|class)\s+(\w+)", statement)
            m === nothing || push!(names, m[1])
            m = match(r"^\s*(\w+)\s*:[^=:]*=(?!=)", statement)
            m === nothing || m[1] in ("else", "try", "finally") || push!(names, m[1])
            startswith(lstrip(statement), r"with\b|except\b") &&
                foreach(x -> targets(x[1]), eachmatch(r"\bas\s+(\(.*?\)|\w+)", statement))
            start = from
            for k in from:i-1
                depths[k] == 0 || continue
                c = codeunit(code, k)
                if c == UInt8(':')
                    start = k + 1
                elseif c == UInt8('=')
                    before = k > from ? codeunit(code, k - 1) : UInt8(' ')
                    compares = before in (UInt8('='), UInt8('!'), UInt8('<'), UInt8('>'), UInt8(':')) ||
                        k < i - 1 && codeunit(code, k + 1) == UInt8('=')
                    target = SubString(code, start, k - 1)
                    compares || occursin(r"\blambda\b", target) || targets(target)
                    start = k + 1
                end
            end
        end
        from = i + 1
    end
    foreach(m -> push!(names, m[1]), eachmatch(r"([A-Za-z_]\w*)\s*:=", code))
    setdiff!(names, outer)
end

# The scopes in `code`: ranges of it, and the names that are not the module's there.
function _py_scopes(code::String)
    depths = _py_depths(code)
    scopes = Pair{UnitRange{Int},Set{String}}[]
    names_at(ranges) = Set{String}(code[r] for r in ranges)
    # Functions, from the last: the ones in a function are blank when its turn comes.
    remaining = Vector{UInt8}(code)
    for m in reverse(collect(eachmatch(r"^([ \t]*)(?:async\s+)?def\s+\w+\s*\("m, code)))
        open = m.offset + ncodeunits(m.match) - 1
        close = _py_closing(depths, code, open)
        parameters = _py_parameters(code, depths, open + 1, close - 1, depths[open])
        # The body ends before the next line that is not further to the right.
        header = last_line = something(findnext('\n', code, close), ncodeunits(code) + 1) - 1
        for line in eachmatch(r"^([ \t]*)\S.*$"m, SubString(code, header + 1))
            from = header + line.offset
            depths[from] == 0 && ncodeunits(line[1]) <= ncodeunits(m[1]) && break
            last_line = from + ncodeunits(line.match) - 1
        end
        body = close+1:last_line
        names = union!(names_at(parameters), _py_assigned(String(remaining[body])))
        push!(scopes, body => names)
        append!(scopes, (r => names for r in parameters))
        for i in open:last(body)
            remaining[i] == UInt8('\n') || (remaining[i] = UInt8(' '))
        end
    end
    for m in eachmatch(r"\blambda\b", code)
        depth = depths[m.offset]
        start = m.offset + 6
        colon = findnext(i -> depths[i] == depth && codeunit(code, i) == UInt8(':'), eachindex(depths), start)
        colon === nothing && continue
        stop = something(findnext(i -> depths[i] < depth || depths[i] == depth && (codeunit(code, i) == UInt8(',') ||
            (depth == 0 ? codeunit(code, i) == UInt8('\n') : codeunit(code, i) in (UInt8(')'), UInt8(']'), UInt8('}')))),
            eachindex(depths), colon), length(depths) + 1)
        parameters = _py_parameters(code, depths, start, colon - 1, depth)
        names = names_at(parameters)
        push!(scopes, colon+1:stop-1 => names)
        append!(scopes, (r => names for r in parameters))
    end
    # A comprehension's variables, in the brackets around it.
    for m in eachmatch(r"\bfor\s+([\w\s,()*]+?)\s+in\b", code)
        depth = depths[m.offset]
        depth == 0 && continue
        open = something(findprev(i -> depths[i] == depth && codeunit(code, i) in (UInt8('('), UInt8('['), UInt8('{')),
                                  eachindex(depths), m.offset))
        push!(scopes, open:_py_closing(depths, code, open) => Set{String}(x.match for x in eachmatch(_PY_NAME, m[1])))
    end
    scopes
end

# Where `text` reads one of the module's `names`: the ranges of the names in it, in order.
function _py_reads(text::AbstractString, names)
    any(name -> occursin(name, text), names) || return UnitRange{Int}[]
    code = _py_unquoted(text)
    depths = _py_depths(code)
    scopes = nothing
    found = UnitRange{Int}[]
    for m in eachmatch(r"(?<![\w.])[A-Za-z_]\w*", code)
        m.match in names || continue
        # The name of a definition, or of a keyword argument.
        occursin(r"\b(?:def|class)\s+$", SubString(code, max(1, m.offset - 8), m.offset - 1)) && continue
        after = m.offset + ncodeunits(m.match)
        depths[m.offset] > 0 && occursin(r"^\s*=(?!=)", SubString(code, after)) && continue
        scopes === nothing && (scopes = _py_scopes(code))
        _any_of(s -> m.offset in first(s) && m.match in last(s), scopes) && continue
        push!(found, m.offset:after-1)
    end
    found
end
