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
