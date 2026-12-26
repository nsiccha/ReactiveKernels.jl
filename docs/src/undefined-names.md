# Undefined names

Julia looks a global name up when the code that reads it runs. A misspelled
function in a kernel therefore fails at the first call that reaches it.
`prepare` finds such names earlier. By default it logs a warning, once per
process for each name and place, and still returns the kernel. With
`unbound_names = :error` it refuses:

```@example undefined_names
using ReactiveKernels

@kernel misspelled(x) = begin
    y = sqroot(x + 1)
end
try
    prepare(misspelled; unbound_names = :error)
catch err
    showerror(stdout, err)
end
```

A warning is the default because the kernel can still be right: the name may be
defined before the first call, or be read only by a branch that no call takes.
To refuse in a whole project, including the kernels its packages prepare, set
the preference once and restart Julia:

```text
using Preferences, ReactiveKernels
set_preferences!(ReactiveKernels, "unbound_names" => "error")
```

The check reads the kernel's own code: its recipes, plate cells, scan steps,
nested functions and child kernels. It does not read the ordinary functions the
kernel calls. A child kernel that a nested function calls with keyword arguments
is prepared at its first call, and checked then. Code that tests a name first,
as in `(@isdefined f) ? f(x) : x`, is not reported.
