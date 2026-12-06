# The random draws of `src/random.jl` have no JavaScript translation yet
# (todo 0gaa6l9). Name the call rather than fail inside the native Threefry
# implementation, which the emitter would otherwise try to translate.
for f in (random_uniform, random_fold)
    @eval _js_function_call(ir::_JsIR, ::typeof($f), args, T) =
        _js_error(ir.fn.mod, "`", $(string(f)), "` and the other random draws have no ",
                  "JavaScript translation yet; `cpp_source` and `jax_source` translate them")
end
