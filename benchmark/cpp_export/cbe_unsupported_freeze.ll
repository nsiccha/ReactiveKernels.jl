; This instruction must produce a useful export error until CBE supports its
; poison/undef semantics. Substituting the load directly is not equivalent.
define i32 @unsupported_freeze(ptr %p) {
entry:
  %value = load i32, ptr %p
  %stable = freeze i32 %value
  ret i32 %stable
}
