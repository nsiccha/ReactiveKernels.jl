# What a refusal of `gradient_kernel` is about, shared by the census and the scoreboard.

"The cause of a refusal in a few words, so that equal causes can be counted."
function cause(message::AbstractString)
    message = replace(message, r"^(`[^`]*`(, )?)+: " => "")
    for (pattern, name) in (
            # Three forms that need the same work: a whole array kept for every pass.
            r"^a scan that carries" => "an array kept for every pass (scan)",
            r"^a loop that carries" => "an array kept for every pass (loop)",
            r"^an array whose values the gradient needs again" => "an array kept for every pass (written over)",
            r"^a plate" => "plate", r"^a scan" => "scan", r"^a loop \(`(\w+)`\)" => s"loop: \1",
            r"^the kernel `([^`]*)` is called inside" => s"kernel called inside an expression",
            r"^no derivative is known for `([^`]*)`" => s"no rule: \1",
            r"^no reverse is written for `([^`]*)`" => s"no array rule: \1",
            r"^`([^`]*)` has no derivative in" => s"no rule in one argument: \1",
            r"^the result of `([^`]*)` is a .*no gradient is followed" => s"result is no array or number: \1",
            r"^the type of the result of `([^`]*)`" => s"type does not follow: \1",
            r"^the call of `([^`]*)` with keyword" => s"keywords or splat: \1",
            r"^the call of `([^`]*)` with a function written in place" => s"function written in place: \1",
            r"^a call of `([^`]*)`, which is not a function known" => s"call of a value",
            r"^the type of the input" => "census call: input type not declared",
            r"^the kernel has the results" => "census call: several results",
            r"^the input `[^`]*` is a " => "census call: the input is no floating-point number or array",
            r"^the type of `[^`]*` does not follow from its inputs' types" => "type does not follow from the inputs",
            r"^one expression with several results" => "several results of one expression",
            r"^`([^`]*)` and others come from one call" => "several results of one expression",
            r"^a read of (.+) at (.+)$" => s"read of a \1 at \2", r"^an `if` without `else`" => "`if` without `else`",
            r"^the assignment" => "assignment to more than one name",
            r"^an operation of type" => "an operation without source",
            r" \((\w+)\)$" => s"syntax: \1")
        m = match(pattern, message)
        m === nothing && continue
        name isa String && return name
        return replace(m.match, pattern => name) |> strip
    end
    first(replace(message, r"\s+" => " "), 80)
end
