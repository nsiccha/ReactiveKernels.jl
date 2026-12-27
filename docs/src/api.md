# Core API

Exported interfaces are grouped by kind. The entries below come from the revision used to build this site.

## Types

```@autodocs
Modules = [ReactiveKernels, ReactiveKernelsJS, ReactiveKernelsFlatPPL, ReactiveKernelsCpp, ReactiveKernelsWGSL]
Order = [:type]
Public = true
Private = false
```

The error and result types of `ReactiveKernelsJS`:

```@docs
ReactiveKernels.JSEmissionError
ReactiveKernels.JSRunError
ReactiveKernels.JSOutcome
```

## Functions

For a Julia kernel that fills a caller's array, see the [alternating-buffer example](nonallocating.md#Caller-owned-outputs).

```@autodocs
Modules = [ReactiveKernels, ReactiveKernelsJS, ReactiveKernelsFlatPPL, ReactiveKernelsCpp, ReactiveKernelsWGSL, ReactiveKernelsJAX]
Order = [:function]
Public = true
Private = false
```

## Macros

```@autodocs
Modules = [ReactiveKernels, ReactiveKernelsJS, ReactiveKernelsFlatPPL, ReactiveKernelsCpp, ReactiveKernelsWGSL]
Order = [:macro]
Public = true
Private = false
```

## Constants and modules

```@autodocs
Modules = [ReactiveKernels, ReactiveKernelsJS, ReactiveKernelsFlatPPL, ReactiveKernelsCpp, ReactiveKernelsWGSL]
Order = [:constant, :module]
Public = true
Private = false
```

## Additional exports

These exported bindings have no separate docstring. Their definitions are linked below.

```@eval
Main.Tutorials.export_index(Main.ReactiveKernels; undocumented=true)
```
