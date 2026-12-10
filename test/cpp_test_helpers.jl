# Read the registered primal names from the emitted ABI rather than depending
# on private names (portable helpers are named by their complete definitions).
cpp_registered_rules(source) = unique([m.captures[1] for m in
    eachmatch(r"\b__enzyme_register_gradient_(\w+)\[3\]", source)
    if !endswith(m.captures[1], "_emit")])
