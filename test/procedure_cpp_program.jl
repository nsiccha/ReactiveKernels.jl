# A client of the portable C++ entries, shared with the WebAssembly test.
c_type(::Type{Int}) = "int64_t"
c_type(::Type{Float64}) = "double"
initial(x::Number, arrays) = repr(x)
initial(x::Tuple, arrays) = string("{", join((initial(y, arrays) for y in x), ", "), "}")
function initial(x::AbstractArray, arrays)
    push!(arrays, "const $(c_type(eltype(x))) a$(length(arrays) + 1)[] = {$(join(isempty(x) ? ["0"] : repr.(vec(x)), ", "))};")
    string("{a", length(arrays), ", ", join(size(x), ", "), "}")
end
# Room for a result, and the lines that print it: its sizes, then its entries.
function received(path, x::AbstractArray, lines, prints)
    name = string("out", length(lines) + 1)
    push!(lines, "$(c_type(eltype(x))) $name[64]; $path = {$name, 64};")
    sizes = x isa AbstractMatrix ? ["$path.rows", "$path.cols"] : ["$path.length"]
    foreach(s -> push!(prints, "std::printf(\" %d\", (int)$s);"), sizes)
    push!(prints, "for (int i = 0; i < $(join("(int)" .* sizes, " * ")); ++i) std::printf(\" %.17g\", (double)$name[i]);")
end
received(path, x::Number, lines, prints) = push!(prints, "std::printf(\" %.17g\", (double)$path);")
received(path, x::Tuple, lines, prints) = foreach(i -> received("$path.item_$i", x[i], lines, prints), eachindex(x))
flat(x::Number) = [Float64(x)]
flat(x::AbstractArray) = Float64[size(x)...; vec(x)]
flat(x::Union{Tuple,NamedTuple}) = reduce(vcat, map(flat, values(x)))

# Print the status and results for each input of each procedure in the program.
function cpp_program_text(cases)
    sources, main = String[], IOBuffer()
    for (name, source, inputs, expected) in cases
        push!(sources, string(source))
        for (given, e) in zip(inputs, expected)
            arrays, lines, prints = String[], String[], String[]
            values_in = initial(given, arrays)
            e isa NamedTuple ? foreach(n -> received("r.rk_result.rk_$n", e[n], lines, prints), keys(e)) :
                e === nothing || received("r.rk_result", e, lines, prints)
            println(main, "  { ", join(arrays, " "), "\n    $(name)_inputs in = $values_in; $(name)_outputs r = {}; ",
                join(lines, " "), "\n    std::printf(\"%d\", (int)$name(&in, &r)); ", join(prints, " "), " std::printf(\"\\n\"); }")
        end
    end
    "#include <cstdio>\n" * join(sources, "\n") * "\nint main() {\n" * String(take!(main)) * "}\n"
end
