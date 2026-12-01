; Reduced exporter regression for the prototypes llvm-cbe prints for calls
; that an intrinsic is lowered to. LLVM's IntrinsicLowering erases some
; intrinsics, llvm.lifetime.start and llvm.lifetime.end among them, and
; replaces others, such as llvm.memset, with a call. Only a call the lowering
; made may get such a prototype: one printed for the call after an erased
; intrinsic omits the static of an internal function, and C compilers reject
; the module (static declaration follows non-static declaration).
;
; after_lifetime: llvm.lifetime.start directly before a call to an internal
;   function, as in an Enzyme gradient that calls its internal augmented
;   forward pass.
; first_in_block: the same as the first instructions of a block.
; after_memset: llvm.memset, lowered to a call to memset, directly before a
;   call to an internal function.
; Each returns 3 * x + 1, computed by the internal function; after_memset also
; adds the bytes it set. The lifetime intrinsics have their LLVM 21 form, with
; a size, as Clang 21 emits them; LLVM 22 reads that form.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i32 @after_lifetime(i32 %x) {
  %slot = alloca i32, align 4
  call void @llvm.lifetime.start.p0(i64 4, ptr %slot)
  %r = call i32 @affine(i32 %x)
  store volatile i32 %r, ptr %slot, align 4
  %v = load volatile i32, ptr %slot, align 4
  call void @llvm.lifetime.end.p0(i64 4, ptr %slot)
  ret i32 %v
}

define i32 @first_in_block(i32 %x, i1 %c) {
entry:
  %slot = alloca i32, align 4
  br i1 %c, label %then, label %else
then:
  call void @llvm.lifetime.start.p0(i64 4, ptr %slot)
  %r = call i32 @affine(i32 %x)
  store volatile i32 %r, ptr %slot, align 4
  %v = load volatile i32, ptr %slot, align 4
  call void @llvm.lifetime.end.p0(i64 4, ptr %slot)
  ret i32 %v
else:
  %w = call i32 @affine(i32 %x)
  ret i32 %w
}

define i32 @after_memset(i32 %x) {
  %bytes = alloca [8 x i8], align 1
  call void @llvm.memset.p0.i64(ptr %bytes, i8 2, i64 8, i1 true)
  %r = call i32 @affine(i32 %x)
  %b = getelementptr inbounds i8, ptr %bytes, i64 5
  %byte = load volatile i8, ptr %b, align 1
  %wide = zext i8 %byte to i32
  %s = add i32 %r, %wide
  ret i32 %s
}

define internal i32 @affine(i32 %x) noinline {
  %t = mul i32 %x, 3
  %r = add i32 %t, 1
  ret i32 %r
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
