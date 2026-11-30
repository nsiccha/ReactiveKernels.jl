; The exporter must refuse this freeze with a useful error. An i100 lives in a
; 128-bit C integer, so its frozen value would have to be reduced to 100 bits,
; and CBE does not compute integers of 65 to 127 bits correctly to begin with.
; Supported freeze operands are covered by cbe_freeze.ll.
define void @unsupported_freeze(ptr %out, ptr %in) {
entry:
  %value = load i100, ptr %in
  %stable = freeze i100 %value
  store i100 %stable, ptr %out
  ret void
}
