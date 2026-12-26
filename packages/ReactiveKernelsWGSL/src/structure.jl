# Blocks as nested statements. The method is that of N. Ramsey, "Beyond Relooper"
# (2022): a block with several ways in follows the statement that holds all of
# them, and a loop goes around the blocks it leads to. WGSL can leave only the
# innermost loop, and has no other jump. A way past statements that follow, or
# out of several loops, notes in `go` where it leads: what lies between is skipped.

struct If
    condition::Any
    yes::Vector{Any}
    no::Vector{Any}
end
struct Loop
    body::Vector{Any}
end
struct Leave end
struct Repeat end
struct Go
    to::Int
end

mutable struct Frame
    loop::Bool
    block::Int
    # Whether `go` may lead here, and whether it may lead past.
    sought::Bool
    passed::Bool
end
struct Shape
    item::Item
    order::Order
    frames::Vector{Frame}
    # Blocks outside a loop to which only a block inside leads.
    exits::Set{Int}
end

structured(item::Item) = _tree(Shape(item, _order(item), Frame[], Set{Int}()), 1)

function _tree(s::Shape, b::Int)
    b in s.order.headers || return _within(s, b)
    members = _loop(s, b)
    exits = [c for c in 2:length(s.item.blocks) if s.order.above[c] in members && !(c in members) && !(c in s.exits)]
    union!(s.exits, exits)
    follow = _follow!(s, exits)
    frame = Frame(true, b, false, false)
    push!(s.frames, frame)
    body = _within(s, b)
    pop!(s.frames)
    frame.sought && push!(body, If(_op(:(==), :go, b), Any[Go(0), Repeat()], Any[]))
    _ends(body) || push!(body, Leave())
    _followed!(s, Any[Loop(body)], follow)
end
# The blocks of the loop that begins with `b`: those from which a way leads back.
function _loop(s::Shape, b::Int)
    members, queue = Set{Int}(b), [a for a in s.order.ways_in[b] if s.order.place[a] >= s.order.place[b]]
    while !isempty(queue)
        a = pop!(queue)
        a in members || (push!(members, a); append!(queue, s.order.ways_in[a]))
    end
    members
end
function _follow!(s::Shape, blocks)
    frames = [Frame(false, c, false, false) for c in sort!(blocks; by = c -> s.order.place[c])]
    append!(s.frames, reverse(frames))
    frames
end
# `code`, then the blocks that follow it in turn.
function _followed!(s::Shape, code, follow)
    for frame in follow
        pop!(s.frames)
        next = _tree(s, frame.block)
        frame.sought && pushfirst!(next, Go(0))
        if frame.passed
            here = _op(:(==), :go, 0)
            push!(code, If(frame.sought ? _op(:||, here, _op(:(==), :go, frame.block)) : here, next, Any[]))
        else
            append!(code, next)
        end
    end
    code
end
_ends(code) = !isempty(code) && _ends_with(last(code))
_ends_with(s) = s isa Union{Leave,Repeat,Finish}
_ends_with(s::If) = _ends(s.yes) && _ends(s.no)

_forward(s::Shape, b) = count(a -> s.order.place[a] < s.order.place[b], s.order.ways_in[b])
function _within(s::Shape, b::Int)
    follow = _follow!(s, [c for c in 2:length(s.item.blocks) if s.order.above[c] == b && _forward(s, c) > 1 && !(c in s.exits)])
    block = s.item.blocks[b]
    code = Any[block.code...]
    append!(code, _last(s, b, block.last))
    _followed!(s, code, follow)
end
_last(s::Shape, b, last::Finish) = Any[last]
_last(s::Shape, b, last::Goto) = _way(s, b, last.to)
_last(s::Shape, b, last::Branch) = Any[If(last.condition, _way(s, b, last.yes), _way(s, b, last.no))]
function _way(s::Shape, b::Int, to::Int)
    back = s.order.place[to] <= s.order.place[b]
    back || _forward(s, to) > 1 || to in s.exits || return _tree(s, to)
    at = findlast(f -> f.loop == back && f.block == to, s.frames)
    frame, crossed = s.frames[at], s.frames[end:-1:at+1]
    inner = findfirst(f -> f.loop, crossed)
    if inner === nothing
        back && return Any[Repeat()]
        isempty(crossed) && return Any[]
        left = crossed
    else
        # `break` leaves the innermost loop, and with it all that follows inside.
        left = crossed[inner+1:end]
        !back && isempty(left) && return Any[Leave()]
    end
    foreach(f -> f.passed = true, left)
    frame.sought = true
    inner === nothing ? Any[Go(to)] : Any[Go(to), Leave()]
end
