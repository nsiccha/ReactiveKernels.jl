; The exporter must refuse this freeze with a useful error: a scalable vector
; has no element count that the generated C could loop over. Supported freeze
; operands are covered by cbe_freeze.ll, and integers that are not 8, 16, 32,
; 64 or 128 bits wide by check_cbe_int_widths.sh.
define void @unsupported_freeze(ptr %out, ptr %in) {
entry:
  %value = load <vscale x 2 x i32>, ptr %in
  %stable = freeze <vscale x 2 x i32> %value
  store <vscale x 2 x i32> %stable, ptr %out
  ret void
}
