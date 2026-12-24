"""
    ReactiveKernelsJS

The JavaScript back end of ReactiveKernels. Load it to call
`ReactiveKernels.js_source` and `ReactiveKernels.js_run`. A translation of a
function of your own is a method of `translate_call(ir::Context, f, args, T)`,
where `T` is the Julia type of the result. `default_node()` is the Node.js
`js_run` starts, or `nothing` where there is none.
"""
module ReactiveKernelsJS

import ReactiveKernels
using ReactiveKernels: js_source, js_run, JSEmissionError, JSRunError, JSOutcome
using ReactiveKernels: JSTarget

export js_source, js_run, JSEmissionError, JSRunError, JSOutcome

# The generator's files are still in the core, so each name is bound to the
# core's private function: a method added here is a method there. When the files
# move into this package, these names stay as they are.
const RK = ReactiveKernels

# What a translation is a method of.
const translate_call = RK._js_function_call

# What it is given.
const Context = RK._JsIR

# What it is written with.
const default_node = RK._js_default_node

end
