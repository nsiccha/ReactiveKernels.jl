// Static reverse of a helper returning a record, as in an outlined plan_czt.
// Clang 21 stores the zero prefix with one memset into the return slot.
#include <cstddef>
#include <cstdio>

struct Record {
    std::nullptr_t first, second;
    double zeros[2];
    double value;
};

// Keep the return slot even when this is the only call site.
[[gnu::noinline]] static Record make_record(double x) {
    return {nullptr, nullptr, {}, x * x};
}

static double loss(double x) {
    return make_record(x).value;
}

extern "C" double __enzyme_autodiff(void *, ...);

int main() {
    for (double x = -3; x <= 3; x += 0.5) {
        double dx = __enzyme_autodiff((void *)loss, x);
        if (dx != 2 * x) {
            std::fprintf(stderr, "gradient(%g) = %g, expected %g\n", x, dx, 2 * x);
            return 1;
        }
    }
}
