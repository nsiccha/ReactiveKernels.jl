// Backend-only reproduction, no ReactiveKernels or Julia needed: in split mode
// static Enzyme calls a registered augmented forward with `ptr undef` as the
// shadow of an active argument. See repro_enzyme_rule_undefined_shadow.md.
//
// The rule asks which arguments are active, by comparing each shadow with its
// primal, as a registration that serves every activity has to: Enzyme passes a
// constant argument its own primal pointer as the shadow. The program prints
// the gradient of (3 q0 q1)^2 at (2, 5), exactly (900, 360), and exits 0 when
// it is right.
#include <cstdint>
#include <cstdio>

extern "C" {
__attribute__((noinline)) static void scaled(const double* s, double* out) { *out = 3.0 * *s; }
static void* scaled_augment(const double* s, const double* ds, double* out, double* dout) {
    (void)dout;
    *out = 3.0 * *s;
    return reinterpret_cast<void*>(static_cast<std::intptr_t>(ds != s ? 1 : 0));
}
static void scaled_reverse(const double* s, const double* ds, double* out, double* dout, void* tape) {
    (void)s;
    (void)out;
    const double c = *dout;
    *dout = 0;
    if (tape != nullptr) *const_cast<double*>(ds) += 3.0 * c;
}
__attribute__((used)) void* __enzyme_register_gradient_scaled[3] =
    {(void*)scaled, (void*)scaled_augment, (void*)scaled_reverse};
extern int enzyme_dup;
}

// Not inlined, so that Enzyme differentiates it in split mode. `s` and `r` are
// slots of floats, whose shadows Enzyme makes only in the reverse pass.
__attribute__((noinline)) static double inner(const double* q) {
    double s = q[0] * q[1], r = 0;
    scaled(&s, &r);
    return r;
}
static double f(const double* q) {
    const double v = inner(q);
    return v * v;
}
template <typename... T> void __enzyme_autodiff(void*, T...);

int main(int argc, char**) {
    double q[2] = {1.0 + argc, 5.0}, dq[2] = {0, 0};
    __enzyme_autodiff((void*)f, enzyme_dup, q, dq);
    const bool ok = dq[0] == 900 && dq[1] == 360;
    std::printf("%g %g (exact 900 360) %s\n", dq[0], dq[1], ok ? "ok" : "WRONG");
    return ok ? 0 : 1;
}
