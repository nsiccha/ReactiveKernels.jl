// Keep this exact instruction sequence independent of Julia's code generator.
extern "C" bool has_avx() { return __builtin_cpu_supports("avx"); }

// A 128-bit VEX write clears the upper half of the 256-bit destination.
// Put it in a block with no explicit YMM operands. With QBDI 0.12's default
// context switching, the last store can write the two old upper elements.
extern "C" void clear_vector(double *values) {
    asm volatile("vmovupd (%0), %%ymm0\n\t"
                 "jmp 1f\n1:\n\t"
                 "vxorpd %%xmm0, %%xmm0, %%xmm0\n\t"
                 "jmp 2f\n2:\n\t"
                 "vmovupd %%ymm0, (%0)\n\t"
                 "vzeroupper"
                 : : "r"(values) : "ymm0", "memory");
}
