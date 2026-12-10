; llvm-cbe-vector-gep.patch refuses a getelementptr over a scalable vector: C
; has no type for a vector whose length is only known at run time.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define <vscale x 2 x ptr> @unsupported_gep_scalable(<vscale x 2 x ptr> %p, <vscale x 2 x i64> %i) {
  %g = getelementptr i8, <vscale x 2 x ptr> %p, <vscale x 2 x i64> %i
  ret <vscale x 2 x ptr> %g
}
