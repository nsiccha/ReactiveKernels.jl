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
function native_library(enzyme)
    isdefined(enzyme, :dogfood_libenzyme) || return "registered"
    (; declared, loaded, matches) = enzyme.dogfood_libenzyme()
    path = loaded === nothing ? "none" : join(last(splitpath(string(loaded)), 3), "/")
    string(matches === true ? "matches" : "DOES NOT MATCH", ", declared ", declared, ", loaded ", path)
end
