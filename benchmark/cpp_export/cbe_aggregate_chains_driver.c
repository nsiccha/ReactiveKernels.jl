/* Driver for cbe_aggregate_chains.ll. It links either against the C that
 * llvm-cbe generated from that module or against the module compiled by LLVM
 * itself (the reference). Both print the same results; each is also checked
 * against the value the module defines. */
#include <stdint.h>
#include <stdio.h>

struct tail { double real; unsigned char flag; };
struct wide { double values[64]; uint64_t count; struct tail tail; };
struct triple { uint64_t a, b, c; };
struct cell { uint32_t word; uint16_t shorts[3]; };
struct nest { struct cell cells[2]; double real; };
struct holed { uint32_t first, last; };

void wide_chain(struct wide *out, double x);
void shared_member(struct triple *first, struct triple *second, uint64_t a,
                   uint64_t b);
void loop_chain(struct triple *out, uint64_t n);
void branch_chain(struct triple *out, unsigned char c, uint64_t x);
void phi_chain(struct triple *out, uint64_t n);
void nested_chain(struct nest *out, uint32_t a, uint16_t b);
void empty_chain(struct holed *out, uint32_t a, uint32_t b);

static int failures;

static void expect(const char *what, double got, double want) {
  printf("%s = %.17g\n", what, got);
  if (got != want) {
    fprintf(stderr, "FAIL %s: got %.17g, expected %.17g\n", what, got, want);
    ++failures;
  }
}

static void expect_triple(const char *what, struct triple got, uint64_t a,
                          uint64_t b, uint64_t c) {
  char name[64];
  snprintf(name, sizeof name, "%s.a", what);
  expect(name, (double)got.a, (double)a);
  snprintf(name, sizeof name, "%s.b", what);
  expect(name, (double)got.b, (double)b);
  snprintf(name, sizeof name, "%s.c", what);
  expect(name, (double)got.c, (double)c);
}

int main(void) {
  char name[64];
  struct wide w;
  wide_chain(&w, 0.75);
  for (int i = 0; i < 64; ++i) {
    snprintf(name, sizeof name, "wide.values[%d]", i);
    expect(name, w.values[i], i == 0 ? 0.75 : i == 63 ? 1.5 : i + 0.5);
  }
  expect("wide.count", (double)w.count, 64);
  expect("wide.tail.real", w.tail.real, -1.0);
  expect("wide.tail.flag", w.tail.flag, 1);

  struct triple first, second;
  shared_member(&first, &second, 5, 6);
  expect_triple("shared.first", first, 5, 6, 3);
  expect_triple("shared.second", second, 5, 6, 4);

  struct triple rows[5];
  loop_chain(rows, 5);
  for (uint64_t i = 0; i < 5; ++i) {
    snprintf(name, sizeof name, "loop[%llu]", (unsigned long long)i);
    expect_triple(name, rows[i], i, i * i, 300);
  }

  struct triple branch;
  branch_chain(&branch, 1, 9);
  expect_triple("branch.yes", branch, 9, 1, 11);
  branch_chain(&branch, 0, 9);
  expect_triple("branch.no", branch, 9, 2, 22);

  struct triple total;
  phi_chain(&total, 6);
  expect_triple("phi", total, 15, 6, 5);

  struct nest n;
  nested_chain(&n, 41, 42);
  expect("nest.cells[0].word", n.cells[0].word, 41);
  expect("nest.cells[0].shorts[0]", n.cells[0].shorts[0], 42);
  expect("nest.cells[0].shorts[1]", n.cells[0].shorts[1], 2);
  expect("nest.cells[0].shorts[2]", n.cells[0].shorts[2], 3);
  expect("nest.cells[1].word", n.cells[1].word, 41);
  expect("nest.cells[1].shorts[0]", n.cells[1].shorts[0], 8);
  expect("nest.cells[1].shorts[1]", n.cells[1].shorts[1], 9);
  expect("nest.cells[1].shorts[2]", n.cells[1].shorts[2], 42);
  expect("nest.real", n.real, 0.25);

  struct holed h;
  empty_chain(&h, 12, 13);
  expect("holed.first", h.first, 12);
  expect("holed.last", h.last, 13);

  return failures != 0;
}
