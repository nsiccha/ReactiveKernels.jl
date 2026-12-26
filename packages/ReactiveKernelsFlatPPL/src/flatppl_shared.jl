# Text in which long parts that repeat are written once.
#
# A Julia local is written out at each use, so nested uses multiply. FlatPPL
# has no local names. A further function takes the repeated parts as arguments.

# Definitions up to this length keep their plain form, as do shorter parts.
const PLAIN_LENGTH = 4000
const PART_LENGTH = 60
# These helpers scan all entries, and the engine runs each call that is written.
# If a definition repeats such a call, its parts are written once at any length.
const SCANS_ENTRIES = r"_(?:ordered|later)\("

identifiers(text) = Set(m.match for m in eachmatch(r"(?<![\w.])[A-Za-z_]\w*", text))

# Reads each parenthesized part, with the name in front of it, as one node.
# Equal parts are the same node. Its pieces are text and the nodes inside.
function text_nodes(code)
    nodes = Vector{Any}[]
    known = Dict{Vector{Any},Int}()
    open = [Any[]]
    from = 1
    for (i, c) in pairs(code)
        if c == '('
            # Text and names are ASCII, so indices are positions.
            j = i
            while j > from && (isletter(code[j-1]) || isdigit(code[j-1]) || code[j-1] in ('_', '.'))
                j -= 1
            end
            push!(last(open), code[from:j-1])
            push!(open, Any[])
            from = j
        elseif c == ')'
            node = push!(pop!(open), code[from:i])
            k = get!(known, node) do
                push!(nodes, node)
                length(nodes)
            end
            push!(last(open), k)
            from = i + 1
        end
    end
    nodes, push!(only(open), code[from:end])
end

function share_parts(definition)
    m = match(r"^(\w+)\(([^()]*)\) = (.*)$"s, definition)
    (m === nothing || !isascii(m[3])) && return [definition]
    length(m[3]) > PLAIN_LENGTH || count(SCANS_ENTRIES, m[3]) > 1 || return [definition]
    name, formals = m[1], split(m[2], ", ")
    nodes, root = text_nodes(m[3])
    uses = zeros(Int, length(nodes))
    foreach(node -> foreach(x -> x isa Int && (uses[x] += 1), node), [nodes; [root]])
    # A part's level is one above the parts that it reads.
    text, level, parts = String[], Int[], Tuple{Int,String,String}[]
    write_node(node) = join(x isa Int ? text[x] : x for x in node)
    for (k, node) in enumerate(nodes)
        code = write_node(node)
        l = maximum(x -> x isa Int ? level[x] : 0, node; init=0)
        if uses[k] > 1 && (length(code) > PART_LENGTH || occursin(SCANS_ENTRIES, code))
            l += 1
            push!(parts, (l, "shared$(length(parts) + 1)", code))
            code = parts[end][2]
        end
        push!(text, code)
        push!(level, l)
    end
    isempty(parts) && return [definition]
    # The last function holds the result. Each earlier one adds one level.
    out = String[]
    body = write_node(root)
    needed = identifiers(body)
    order = [formals; getindex.(parts, 2)]
    for l in maximum(first, parts):-1:1
        here = filter(p -> first(p) == l, parts)
        arguments = filter(in(needed), order)
        push!(out, "$(name)_shared$l($(join(arguments, ", "))) = $body")
        given = Dict(p[2] => p[3] for p in here)
        actual = [get(given, x, x) for x in arguments]
        body = "$(name)_shared$l($(join(actual, ", ")))"
        needed = identifiers(body)
    end
    push!(out, "$name($(m[2])) = $body")
end
