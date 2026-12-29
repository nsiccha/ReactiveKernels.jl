# file_times.py FOLDER...: gives every file a time that follows from its contents. Julia 1.10 compiles a package again if a source file has another time than
# when it was compiled, and every checkout gives its files new times. With these, only a file with other contents has another time.
import hashlib, os, sys
for root in sys.argv[1:]:
    for folder, folders, files in os.walk(root):
        if ".git" in folders: folders.remove(".git")
        for f in files:
            p = os.path.join(folder, f)
            if os.path.isfile(p) and not os.path.islink(p):
                with open(p, "rb") as g: t = 10**9 + int(hashlib.sha1(g.read()).hexdigest()[:7], 16)
                os.utime(p, (t, t))
