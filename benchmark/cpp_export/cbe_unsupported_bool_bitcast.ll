; llvm-cbe-bool-vectors.patch refuses a bitcast of a scalable vector of i1.
; Without it, llvm-cbe exported this function without a diagnostic.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define <vscale x 16 x i1> @unsupported_bool_bitcast(<vscale x 2 x i8> %bytes) {
  %mask = bitcast <vscale x 2 x i8> %bytes to <vscale x 16 x i1>
  ret <vscale x 16 x i1> %mask
}
