# The public functions that ask a source target for code. Each passes its request
# on through `Emission.emit`; the target's package has the answer and its
# documentation. A package may add methods for types of its own.

function jax_source end
function jax_driver end
function cpp_source end
function cpp_header end
function cpp_entry end
function cpp_data_split end
function cpp_r_bindings end
function cpp_r_registration end
function cpp_wasm_bindings end
function cpp_wasm_runtime end
function cpp_library end
function cpp_library_tools end
function js_source end
function js_run end
function js_driver end
function wgsl_source end
function wgsl_precision end
function wgsl_refusals end
function flatppl_source end
function flatppl_segments end

jax_source(program::Union{KernelSpec,Plan,Procedures.Procedure}; options...) =
    Emission.emit(:jax, jax_source, program; options...)::JAXSource
jax_driver(cut::Procedures.Cut; options...) = Emission.emit(:jax, jax_driver, cut; options...)::String

cpp_source(program::Union{KernelSpec,Plan}; options...) =
    Emission.emit(:cpp, cpp_source, program; options...)::String
cpp_header(program::Union{KernelSpec,Plan,CppEntry}; options...) =
    Emission.emit(:cpp, cpp_header, program; options...)::String
cpp_header(source::AbstractString) = Emission.emit(:cpp, cpp_header, source)::String
cpp_entry(program::Union{KernelSpec,Plan}; options...) =
    Emission.emit(:cpp, cpp_entry, program; options...)::CppEntry
cpp_data_split(spec::KernelSpec; options...) =
    Emission.emit(:cpp, cpp_data_split, spec; options...)::CppDataSplit
cpp_r_bindings(entries; options...) = Emission.emit(:cpp, cpp_r_bindings, entries; options...)::String
cpp_r_registration(entries; options...) = Emission.emit(:cpp, cpp_r_registration, entries; options...)::String
cpp_wasm_bindings(entries; options...) =
    Emission.emit(:cpp, cpp_wasm_bindings, entries; options...)::NamedTuple{(:c, :js)}
cpp_wasm_runtime() = Emission.emit(:cpp, cpp_wasm_runtime)::String
cpp_library(source::AbstractString; options...) = Emission.emit(:cpp, cpp_library, source; options...)::String
cpp_library_tools() = Emission.emit(:cpp, cpp_library_tools)::NamedTuple{(:clang, :opt, :plugin)}

js_source(program::Union{KernelSpec,Plan,PreparedKernel,_ShapedKernel}; options...) =
    Emission.emit(:js, js_source, program; options...)::String
js_run(source::AbstractString, entry::Union{Symbol,AbstractString}, cases::AbstractVector; options...) =
    Emission.emit(:js, js_run, source, entry, cases; options...)
js_driver(cut::Procedures.Cut; options...) = Emission.emit(:js, js_driver, cut; options...)::String

wgsl_source(program::Union{KernelSpec,Procedures.Procedure}, inputs...; options...) =
    Emission.emit(:wgsl, wgsl_source, program, inputs...; options...)::WGSLSource
wgsl_precision(program::Union{KernelSpec,Procedures.Procedure}, items; options...) =
    Emission.emit(:wgsl, wgsl_precision, program, items; options...)::WGSLPrecision
wgsl_refusals(spec::KernelSpec, inputs...; options...) =
    Emission.emit(:wgsl, wgsl_refusals, spec, inputs...; options...)::WGSLRefusals

flatppl_source(program::Union{KernelSpec,Plan}, inputs; options...) =
    Emission.emit(:flatppl, flatppl_source, program, inputs; options...)::FlatPPLSource
flatppl_segments(groups::Union{Vector{Vector{Float64}},Vector{Vector{Int}}}) =
    Emission.emit(:flatppl, flatppl_segments, groups)
