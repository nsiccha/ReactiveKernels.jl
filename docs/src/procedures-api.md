# Method form API

The [guide](procedures.md) introduces these with examples.

## Steps, callees and transforms

```@autodocs
Modules = [ReactiveKernels.Procedures]
Order = [:module, :type, :function]
Public = true
Private = false
```

## C++ printer

```@autodocs
Modules = [ReactiveKernelsCpp.ProceduresCpp]
Order = [:module, :type, :function]
Public = true
Private = false
```

## JAX printer

```@autodocs
Modules = [ReactiveKernelsJAX.ProceduresJAX]
Order = [:module, :type, :function]
Public = true
Private = false
```

## JavaScript driver

[`js_driver`](@ref ReactiveKernels.js_driver) is on the [core API](api.md#Functions) page.

## Device form

```@autodocs
Modules = [ReactiveKernels.ProceduresDevice]
Order = [:module, :type, :function]
Public = true
Private = false
```

## WebGPU printer

[`wgsl_source`](@ref ReactiveKernels.wgsl_source), [`wgsl_precision`](@ref ReactiveKernels.wgsl_precision) and [`wgsl_refusals`](@ref ReactiveKernels.wgsl_refusals) of `ReactiveKernelsWGSL` are on the [core API](api.md#Functions) page.
