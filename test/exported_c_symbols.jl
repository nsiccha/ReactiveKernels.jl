# What C written by the maintainer C exporter (benchmark/cpp_export/export.py
# --cbe) may leave to the platform: the C allocator and memory functions, and
# thread-local storage of a shared object. The C compiler adds the linker's
# `_GLOBAL_OFFSET_TABLE_` and, where its stack protector is on by default
# (Ubuntu's gcc), `__stack_chk_fail`. Where `_FORTIFY_SOURCE` is on by default
# at -O2 (Ubuntu's gcc again), it calls a memory function's checked form when
# it sees the destination's size, as for a copy into a block just allocated.
# None of these comes from the source.
const EXPORTED_C_SYMBOLS = Set(["malloc", "calloc", "realloc", "free", "memcpy", "memmove", "memset", "__tls_get_addr",
    "_GLOBAL_OFFSET_TABLE_", "__stack_chk_fail", "__memcpy_chk", "__memmove_chk", "__memset_chk"])
