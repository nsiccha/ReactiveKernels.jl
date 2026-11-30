; Reduced exporter regression: allocsize is zero based in LLVM, i1 is bool,
; and an internal alwaysinline function needs the C inline keyword.
target triple = "x86_64-unknown-linux-gnu"
declare ptr @allocate_one(i64) allocsize(0)
declare ptr @allocate_two(i64, i64) allocsize(0, 1)
declare void @free(ptr)
define internal i64 @bump(i64 %x) alwaysinline {
  %next = add i64 %x, 1
  ret i64 %next
}
define i64 @exercise() {
  %p = call ptr @allocate_one(i64 8)
  %q = call ptr @allocate_two(i64 1, i64 8)
  store i64 7, ptr %p
  store i64 34, ptr %q
  %a = load i64, ptr %p
  %b = load i64, ptr %q
  %c = call i64 @bump(i64 %a)
  %answer = add i64 %c, %b
  call void @free(ptr %p)
  call void @free(ptr %q)
  ret i64 %answer
}
define i1 @lowbit(i64 %value) {
  %bit = trunc i64 %value to i1
  ret i1 %bit
}
