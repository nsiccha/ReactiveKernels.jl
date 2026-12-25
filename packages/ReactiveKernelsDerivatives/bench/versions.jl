# Which source a result comes from: the loaded packages and these scripts can be
# of different commits.

function commit_at(dir)
    dir === nothing && return "not from a package"
    try
        head = readchomp(pipeline(`git -C $dir rev-parse HEAD`; stderr = devnull))
        isempty(readchomp(`git -C $dir status --porcelain -- $dir`)) ? head : head * " with changes"
    catch e
        e isa InterruptException && rethrow()
        "a release, not a git checkout"
    end
end
version_of(pkg) = string(pkgversion(pkg), " ", commit_at(pkgdir(pkg)))

# Enzyme's Julia source and its native library come from two places. An environment
# without its preferences runs patched source on the registered library, and times
# taken there belong to neither.
function native_library(enzyme; libraries = Base.Libc.Libdl.dllist())
    place(path) = join(last(splitpath(string(path)), 3), "/")
    if !isdefined(enzyme, :dogfood_libenzyme)
        # The released library is an artifact; a preference can name another one.
        in_process = filter(p -> startswith(basename(p), "libEnzyme-"), libraries)
        released = !isempty(in_process) && all(p -> "artifacts" in splitpath(p), in_process)
        return string(released ? "registered" : "NOT THE RELEASED LIBRARY", ", loaded ", isempty(in_process) ? "none" : join(place.(in_process), " and "))
    end
    (; declared, loaded, matches) = enzyme.dogfood_libenzyme()
    path = loaded === nothing ? "none" : place(loaded)
    string(matches === true ? "matches" : "DOES NOT MATCH", ", declared ", declared, ", loaded ", path)
end
