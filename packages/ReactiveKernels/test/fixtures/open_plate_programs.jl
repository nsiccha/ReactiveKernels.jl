# Count syntax at each call site, including nested plate bodies. Leave the
# original expression intact for comparisons with the emitted program.
_open_plate_programs(p::ReactiveKernels._PlateProgram) = _open_plate_programs(p.ast)
_open_plate_programs(ex::Expr) = Expr(ex.head, map(_open_plate_programs, ex.args)...)
_open_plate_programs(x) = x
