#!/usr/bin/env python3
"""Write the integer-width regression for the C exporter.

    python3 cbe_int_widths.py OUTPUT_DIRECTORY [GROUP | -GROUP ...] [widths=W,W,...]

writes int_widths.ll and int_widths_driver.c, by default for every group and
width below, and one int_widths_refused_*.ll per construct the exporter must
refuse; each of those starts with the diagnostic it must produce. -GROUP
leaves a group out: an exporter without a freeze lowering needs -freeze.
check_cbe_int_widths.sh runs the comparison.

Every test function of the module has the C signature

    void NAME(const uint64_t in[4], uint64_t out[8]);

`in` holds two 128-bit operands a and b (low word first) and `out` is 64 bytes
that the driver fills with 0xA5 before each call and hashes after it. The
driver calls each function with the edge values of its integer width and with
fixed pseudo-random operands, and prints one line per function. The same
driver is linked once with LLVM's own code for the module and once with each
C build of the exported module; the printed lines must be equal.

The functions avoid undefined inputs: divisors are never zero, the signed
minimum is never divided by -1, shift amounts are reduced below the width,
and conversions from floating point stay in range. The module is written for
x86-64: it assumes little-endian memory and 64-bit pointers.
"""
import sys
from pathlib import Path

WIDTHS = [2, 7, 8, 13, 16, 17, 24, 31, 32, 33, 40, 48, 63, 64, 65, 96, 100, 127, 128]
BINOPS = ["add", "sub", "mul", "udiv", "sdiv", "urem", "srem",
          "shl", "lshr", "ashr", "and", "or", "xor"]
PREDICATES = ["eq", "ne", "ugt", "uge", "ult", "ule", "sgt", "sge", "slt", "sle"]
MINMAX = ["smax", "smin", "umax", "umin"]
SATURATING = ["uadd.sat", "usub.sat", "sadd.sat", "ssub.sat"]
OVERFLOW = ["uadd", "usub", "sadd", "ssub", "umul", "smul"]
GROUPS = ["binop", "icmp", "cast", "narrow", "select", "loop", "store", "load",
          "array", "struct", "aggregate", "gep", "pointer", "global", "call",
          "abi", "fp", "minmax", "abs", "count", "bswap", "bitreverse",
          "saturating", "overflow", "funnel", "expect", "switch", "vector",
          "mask", "freeze"]
# Modules the exporter must refuse, with the text its diagnostic must contain.
REFUSED = {
    "vector": ("vectors of integers that are not 8, 16, 32, 64 or 128 bits wide",
               """define void @refused(ptr %in, ptr %out) {
  %a = load <2 x i48>, ptr %in
  %s = add <2 x i48> %a, %a
  store <2 x i48> %s, ptr %out
  ret void
}"""),
    "too_wide": ("integers wider than 128 bits are not supported",
                 """define void @refused(ptr %in, ptr %out) {
  %a = load i129, ptr %in
  %s = add i129 %a, 1
  store i129 %s, ptr %out
  ret void
}"""),
    "constant_expression": ("constant expressions of an integer that is not",
                            """@anchor = global i8 0
define i48 @refused() {
  ret i48 ptrtoint (ptr @anchor to i48)
}"""),
    "bitcast": ("this conversion of an integer that is not",
                """define <3 x i16> @refused(i48 %a) {
  %v = bitcast i48 %a to <3 x i16>
  ret <3 x i16> %v
}"""),
    "volatile": ("volatile and atomic loads of an integer that is not",
                 """define i64 @refused(ptr %in) {
  %a = load volatile i48, ptr %in
  %wide = zext i48 %a to i64
  ret i64 %wide
}"""),
}


def mask(width):
    return (1 << width) - 1


def store_size(width):
    return (width + 7) // 8


class Function:
    """One test function; `width` selects the operand edge values."""

    def __init__(self, module, name, width, linkage=""):
        self.module, self.name, self.width = module, name, width
        self.lines, self.counter = [], 0
        self.header = f"define {linkage}void @{name}(ptr %in, ptr %out) {{"

    def emit(self, text):
        self.lines.append("  " + text)

    def label(self, name):
        self.lines.append(f"{name}:")

    def ins(self, text):
        self.counter += 1
        name = f"%t{self.counter}"
        self.emit(f"{name} = {text}")
        return name

    def word(self, pointer, index):
        return self.ins(f"getelementptr i64, ptr {pointer}, i64 {index}")

    def byte(self, pointer, index):
        return self.ins(f"getelementptr i8, ptr {pointer}, i64 {index}")

    def operand(self, index, width):
        """Operand `index` (0 is a, 1 is b) reduced to `width` bits."""
        low = self.ins(f"load i64, ptr {self.word('%in', 2 * index)}")
        if width < 64:
            return self.ins(f"trunc i64 {low} to i{width}")
        if width == 64:
            return low
        high = self.ins(f"load i64, ptr {self.word('%in', 2 * index + 1)}")
        low_wide = self.ins(f"zext i64 {low} to i{width}")
        high_wide = self.ins(f"zext i64 {high} to i{width}")
        shifted = self.ins(f"shl i{width} {high_wide}, 64")
        return self.ins(f"or i{width} {low_wide}, {shifted}")

    def result(self, value, width, slot=0):
        """Store an integer result zero-extended into out[slot], out[slot+1]."""
        if width < 64:
            low, high = self.ins(f"zext i{width} {value} to i64"), "0"
        elif width == 64:
            low, high = value, "0"
        else:
            low = self.ins(f"trunc i{width} {value} to i64")
            shifted = self.ins(f"lshr i{width} {value}, 64")
            high = self.ins(f"trunc i{width} {shifted} to i64")
        self.emit(f"store i64 {low}, ptr {self.word('%out', slot)}")
        self.emit(f"store i64 {high}, ptr {self.word('%out', slot + 1)}")

    def finish(self):
        self.emit("ret void")
        self.module.functions.append(self)

    def text(self):
        return "\n".join([self.header, *self.lines, "}"])


class Module:
    def __init__(self):
        self.functions, self.declarations, self.globals, self.helpers = [], set(), [], []
        self.raw = []

    def declare(self, text):
        self.declarations.add(text)

    def text(self):
        parts = ["; Generated by cbe_int_widths.py; do not edit.",
                 'target triple = "x86_64-unknown-linux-gnu"',
                 *self.globals, *sorted(self.declarations), *self.helpers]
        parts += [function.text() for function in self.functions]
        return "\n".join(parts) + "\n"


def nonzero(f, value, width):
    zero = f.ins(f"icmp eq i{width} {value}, 0")
    return f.ins(f"select i1 {zero}, i{width} 1, i{width} {value}")


def binop(module, op, width):
    f = Function(module, f"binop_{op}_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    if op in ("udiv", "urem", "sdiv", "srem"):
        b = nonzero(f, b, width)
    if op in ("sdiv", "srem"):
        minimum = f.ins(f"icmp eq i{width} {a}, {1 << (width - 1)}")
        minus_one = f.ins(f"icmp eq i{width} {b}, {mask(width)}")
        overflow = f.ins(f"and i1 {minimum}, {minus_one}")
        b = f.ins(f"select i1 {overflow}, i{width} 1, i{width} {b}")
    if op in ("shl", "lshr", "ashr"):
        b = f.ins(f"urem i{width} {b}, {width}") if width > 2 else f.ins(f"and i{width} {b}, 1")
    f.result(f.ins(f"{op} i{width} {a}, {b}"), width)
    f.finish()


def icmp(module, predicate, width):
    f = Function(module, f"icmp_{predicate}_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    f.result(f.ins(f"icmp {predicate} i{width} {a}, {b}"), 1)
    f.finish()


def casts(module, narrow, wide):
    f = Function(module, f"cast_trunc_{wide}_{narrow}", wide)
    f.result(f.ins(f"trunc i{wide} {f.operand(0, wide)} to i{narrow}"), narrow)
    f.finish()
    for op in ("zext", "sext"):
        f = Function(module, f"cast_{op}_{narrow}_{wide}", narrow)
        f.result(f.ins(f"{op} i{narrow} {f.operand(0, narrow)} to i{wide}"), wide)
        f.finish()


def narrow_compare(module, small, width):
    """A sign-extended or converted value compared for equality.

    C promotes operands narrower than int, so a signed and an unsigned
    expression with equal bits can compare unequal."""
    f = Function(module, f"narrow_sext_{small}_{width}", width)
    a, b = f.operand(0, small), f.operand(1, width)
    f.result(f.ins(f"icmp eq i{width} {f.ins(f'sext i{small} {a} to i{width}')}, {b}"), 1)
    f.finish()
    f = Function(module, f"narrow_fptosi_{small}_{width}", width)
    a, b = f.operand(0, small), f.operand(1, width)
    real = f.ins(f"sitofp i{small} {a} to double")
    f.result(f.ins(f"icmp ne i{width} {f.ins(f'fptosi double {real} to i{width}')}, {b}"), 1)
    f.finish()


def select(module, width):
    f = Function(module, f"select_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    odd = f.ins(f"trunc i{width} {f.ins(f'xor i{width} {a}, {b}')} to i1")
    f.result(f.ins(f"select i1 {odd}, i{width} {a}, i{width} {b}"), width)
    f.finish()


def loop(module, width):
    """A counted loop whose counter and accumulator have the tested width."""
    f = Function(module, f"loop_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    bound = f.ins(f"urem i{width} {a}, 3") if width == 2 else f.ins(f"urem i{width} {a}, 37")
    f.emit("br label %head")
    f.label("head")
    f.emit(f"%i = phi i{width} [ 0, %entry ], [ %next, %body ]")
    f.emit(f"%sum = phi i{width} [ {mask(width)}, %entry ], [ %accumulated, %body ]")
    f.emit(f"%more = icmp ult i{width} %i, {bound}")
    f.emit("br i1 %more, label %body, label %done")
    f.label("body")
    f.emit(f"%scaled = mul i{width} %i, {b}")
    f.emit(f"%accumulated = sub i{width} %sum, %scaled")
    f.emit(f"%next = add i{width} %i, 1")
    f.emit("br label %head")
    f.label("done")
    f.result("%sum", width)
    f.finish()
    f.lines.insert(0, "entry:")


def store(module, width):
    """Store at an odd address: bytes beyond the store size must survive."""
    f = Function(module, f"store_{width}", width)
    a = f.operand(0, width)
    target = f.byte("%out", 17)
    f.emit(f"store i{width} {a}, ptr {target}, align 1")
    f.result(f.ins(f"load i{width}, ptr {target}, align 1"), width)
    if width % 8:  # the padding bits of the last stored byte are unspecified
        last = f.byte("%out", 17 + store_size(width) - 1)
        kept = f.ins(f"and i8 {f.ins(f'load i8, ptr {last}')}, {mask(width % 8)}")
        f.emit(f"store i8 {kept}, ptr {last}")
    f.finish()


def load(module, width):
    """Load a whole number of bytes from an odd address inside the operands."""
    f = Function(module, f"load_{width}", width)
    f.result(f.ins(f"load i{width}, ptr {f.byte('%in', 3)}, align 1"), width)
    f.finish()


def array(module, width):
    f = Function(module, f"array_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    slots = f.ins(f"alloca [3 x i{width}]")
    pointers = [f.ins(f"getelementptr [3 x i{width}], ptr {slots}, i64 0, i64 {k}")
                for k in range(3)]
    f.emit(f"store i{width} {a}, ptr {pointers[0]}")
    f.emit(f"store i{width} {b}, ptr {pointers[1]}")
    f.emit(f"store i{width} {f.ins(f'xor i{width} {a}, {b}')}, ptr {pointers[2]}")
    first = f.ins(f"load i{width}, ptr {pointers[0]}")
    second = f.ins(f"load i{width}, ptr {pointers[1]}")
    third = f.ins(f"load i{width}, ptr {pointers[2]}")
    f.result(f.ins(f"sub i{width} {f.ins(f'add i{width} {first}, {third}')}, {second}"), width)
    f.finish()


def struct(module, width):
    f = Function(module, f"struct_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    kind = f"{{ i8, i{width}, i8, i{width} }}"
    slot = f.ins(f"alloca {kind}")
    fields = [f.ins(f"getelementptr {kind}, ptr {slot}, i64 0, i32 {k}") for k in range(4)]
    f.emit(f"store i8 -1, ptr {fields[0]}")
    f.emit(f"store i8 -1, ptr {fields[2]}")
    f.emit(f"store i{width} {a}, ptr {fields[1]}")
    f.emit(f"store i{width} {b}, ptr {fields[3]}")
    head = f.ins(f"zext i8 {f.ins(f'load i8, ptr {fields[0]}')} to i64")
    tail = f.ins(f"zext i8 {f.ins(f'load i8, ptr {fields[2]}')} to i64")
    f.result(f.ins(f"load i{width}, ptr {fields[1]}"), width, 0)
    f.result(f.ins(f"load i{width}, ptr {fields[3]}"), width, 2)
    f.emit(f"store i64 {f.ins(f'add i64 {head}, {tail}')}, ptr {f.word('%out', 4)}")
    f.finish()


def aggregate(module, width):
    """An odd field inside a struct value: its spare bytes may hold anything."""
    kind = f"{{ i8, i{width} }}"
    module.helpers.append(
        f"define internal {kind} @pair_{width}(i{width} %x) noinline {{\n"
        f"  %head = insertvalue {kind} poison, i8 3, 0\n"
        f"  %both = insertvalue {kind} %head, i{width} %x, 1\n  ret {kind} %both\n}}")
    f = Function(module, f"aggregate_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    slot = f.ins(f"alloca {kind}")
    field = f.ins(f"getelementptr {kind}, ptr {slot}, i64 0, i32 1")
    f.emit(f"store i8 0, ptr {slot}")
    f.emit(f"store i{c_bits(width)} -1, ptr {field}")  # set every byte of the field
    f.emit(f"store i{width} {a}, ptr {field}")
    loaded = f.ins(f"load {kind}, ptr {slot}")
    f.result(f.ins(f"extractvalue {kind} {loaded}, 1"), width, 0)
    returned = f.ins(f"call {kind} @pair_{width}(i{width} {b})")
    f.result(f.ins(f"extractvalue {kind} {returned}, 1"), width, 2)
    f.finish()


def gep(module, width):
    """A signed index of the tested width selects the byte that is written."""
    bits = min(width - 1, 5)
    f = Function(module, f"gep_{width}", width)
    a = f.operand(0, width)
    low = f.ins(f"and i{width} {a}, {mask(bits)}")
    index = f.ins(f"sub i{width} {low}, {1 << (bits - 1)}")
    target = f.ins(f"getelementptr i8, ptr {f.byte('%out', 32)}, i{width} {index}")
    f.emit(f"store i8 7, ptr {target}")
    f.finish()


def pointer(module, width):
    """Pointer to integer: the distance of two addresses, reduced to the width."""
    f = Function(module, f"pointer_{width}", width)
    a = f.operand(0, 6)
    offset = f.ins(f"zext i6 {a} to i64")
    far = f.ins(f"getelementptr i8, ptr %out, i64 {offset}")
    here = f.ins(f"ptrtoint ptr %out to i{width}")
    there = f.ins(f"ptrtoint ptr {far} to i{width}")
    f.result(f.ins(f"sub i{width} {there}, {here}"), width)
    if width >= 48:  # user-space addresses fit; write through the round trip
        back = f.ins(f"inttoptr i{width} {there} to ptr")
        f.emit(f"store i8 9, ptr {back}")
    f.finish()


def expect(module, width):
    f = Function(module, f"expect_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    hinted = intrinsic(module, f, "expect", width, [f"i{width} {a}", f"i{width} 1"])
    f.result(f.ins(f"xor i{width} {hinted}, {b}"), width)
    f.finish()


def freeze(module, width):
    """A frozen defined value keeps its bits, for signed and unsigned uses."""
    f = Function(module, f"freeze_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    frozen = f.ins(f"freeze i{width} {f.ins(f'mul i{width} {a}, {b}')}")
    halved = f.ins(f"ashr i{width} {frozen}, 1")
    f.result(f.ins(f"xor i{width} {halved}, {frozen}"), width)
    f.finish()


def patterned(width):
    """A constant with its sign bit and a spread of other bits set."""
    return (0xC3A5_5A3C_F00F_0FF0_1234_5678_9ABC_DEF1 >> (128 - width)) | (1 << (width - 1))


def global_constant(module, width):
    module.globals.append(f"@constant_{width} = internal global i{width} {patterned(width)}")
    f = Function(module, f"global_{width}", width)
    a = f.operand(0, width)
    stored = f.ins(f"load i{width}, ptr @constant_{width}")
    mixed = f.ins(f"xor i{width} {a}, {patterned(width) ^ mask(width)}")
    f.result(f.ins(f"add i{width} {stored}, {mixed}"), width)
    f.finish()


def call(module, width):
    module.helpers.append(
        f"define internal i{width} @callee_{width}(i{width} %x, i{width} %y) noinline {{\n"
        f"  %d = sub i{width} %x, %y\n  ret i{width} %d\n}}")
    f = Function(module, f"call_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    f.result(f.ins(f"call i{width} @callee_{width}(i{width} {a}, i{width} {b})"), width)
    f.finish()


def c_bits(width):
    """Bits of the C integer type that carries an LLVM integer of `width` bits."""
    return next(bits for bits in (8, 16, 32, 64, 128) if width <= bits)


def abi(module, width):
    """Exported functions with an integer parameter of the tested width.

    The driver calls them directly through the exporter's C types. A plain
    parameter receives bits above the width, which LLVM leaves unspecified; a
    signext or zeroext parameter receives the extension LLVM's ABI promises,
    and a signext or zeroext result must carry it."""
    module.raw.append((f"raw_plain_{width}", width, "plain", 64))
    widen = f"zext i{width} %x to i64" if width < 64 else "add i64 %x, 0"
    module.helpers.append(
        f"define i64 @raw_plain_{width}(i{width} %x) noinline {{\n"
        f"  %wide = {widen}\n  ret i64 %wide\n}}")
    for extension in ("signext", "zeroext"):
        module.raw.append((f"raw_{extension}_{width}", width, extension, c_bits(width)))
        module.helpers.append(
            f"define {extension} i{width} @raw_{extension}_{width}(i{width} {extension} %x) noinline {{\n"
            f"  %next = add i{width} %x, 1\n  ret i{width} %next\n}}")
        f = Function(module, f"abi_call_{extension}_{width}", width)
        a = f.operand(0, width)
        f.result(f.ins(f"call {extension} i{width} @raw_{extension}_{width}"
                       f"(i{width} {extension} {a})"), width)
        f.finish()


def floating(module, width):
    """Integer to double and back, with values that double represents exactly."""
    bits = min(width - 1, 52)
    for signed in (False, True):
        to_fp, to_int = ("sitofp", "fptosi") if signed else ("uitofp", "fptoui")
        f = Function(module, f"fp_{to_fp}_{width}", width)
        a, b = f.operand(0, width), f.operand(1, width)
        value = f.ins(f"and i{width} {a}, {mask(bits)}")
        if signed:
            negate = f.ins(f"trunc i{width} {b} to i1")
            negated = f.ins(f"sub i{width} 0, {value}")
            value = f.ins(f"select i1 {negate}, i{width} {negated}, i{width} {value}")
        real = f.ins(f"{to_fp} i{width} {value} to double")
        f.emit(f"store double {real}, ptr {f.word('%out', 2)}")
        halved = f.ins(f"fmul double {real}, 5.000000e-01")
        f.result(f.ins(f"{to_int} double {halved} to i{width}"), width)
        f.finish()


def intrinsic(module, f, name, width, arguments, result=None):
    result = result or f"i{width}"
    signature = ", ".join(argument.split(" ")[0] for argument in arguments)
    module.declare(f"declare {result} @llvm.{name}.i{width}({signature})")
    return f.ins(f"call {result} @llvm.{name}.i{width}({', '.join(arguments)})")


def minmax(module, op, width):
    f = Function(module, f"minmax_{op}_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    f.result(intrinsic(module, f, op, width, [f"i{width} {a}", f"i{width} {b}"]), width)
    f.finish()


def absolute(module, width):
    f = Function(module, f"abs_{width}", width)
    a = f.operand(0, width)
    f.result(intrinsic(module, f, "abs", width, [f"i{width} {a}", "i1 false"]), width)
    f.finish()


def count(module, op, width):
    f = Function(module, f"count_{op}_{width}", width)
    arguments = [f"i{width} {f.operand(0, width)}"] + ([] if op == "ctpop" else ["i1 false"])
    f.result(intrinsic(module, f, op, width, arguments), width)
    f.finish()


def unary_intrinsic(module, op, width):
    f = Function(module, f"{op}_{width}", width)
    f.result(intrinsic(module, f, op, width, [f"i{width} {f.operand(0, width)}"]), width)
    f.finish()


def saturating(module, op, width):
    f = Function(module, f"saturating_{op.replace('.', '_')}_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    f.result(intrinsic(module, f, op, width, [f"i{width} {a}", f"i{width} {b}"]), width)
    f.finish()


def overflow(module, op, width):
    f = Function(module, f"overflow_{op}_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    pair = f"{{ i{width}, i1 }}"
    both = intrinsic(module, f, f"{op}.with.overflow", width,
                     [f"i{width} {a}", f"i{width} {b}"], pair)
    f.result(f.ins(f"extractvalue {pair} {both}, 0"), width, 0)
    f.result(f.ins(f"extractvalue {pair} {both}, 1"), 1, 2)
    f.finish()


def funnel(module, op, width):
    f = Function(module, f"funnel_{op}_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    amount = f.ins(f"lshr i{width} {b}, {width // 2}")
    f.result(intrinsic(module, f, op, width,
                       [f"i{width} {a}", f"i{width} {b}", f"i{width} {amount}"]), width)
    f.finish()


def switch(module, width):
    f = Function(module, f"switch_{width}", width)
    a = f.operand(0, width)
    cases = sorted({0, 1, mask(width), 1 << (width - 1), mask(width - 1), patterned(width)})
    f.emit(f"switch i{width} {a}, label %other [")
    for index, case in enumerate(cases):
        f.emit(f"  i{width} {case}, label %case{index}")
    f.emit("]")
    for index in range(len(cases)):
        f.label(f"case{index}")
        f.emit("br label %done")
    f.label("other")
    f.emit("br label %done")
    f.label("done")
    incoming = ", ".join(f"[ {index + 1}, %case{index} ]" for index in range(len(cases)))
    f.emit(f"%hit = phi i64 [ 0, %other ], {incoming}")
    f.emit("store i64 %hit, ptr %out")
    f.finish()
    f.lines.insert(0, "entry:")


def vector(module, width):
    f = Function(module, f"vector_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    kind = f"<2 x i{width}>"
    left = f.ins(f"insertelement {kind} poison, i{width} {a}, i32 0")
    left = f.ins(f"insertelement {kind} {left}, i{width} {b}, i32 1")
    right = f.ins(f"insertelement {kind} poison, i{width} {b}, i32 0")
    right = f.ins(f"insertelement {kind} {right}, i{width} {patterned(width)}, i32 1")
    total = f.ins(f"add {kind} {left}, {right}")
    product = f.ins(f"mul {kind} {total}, {left}")
    f.result(f.ins(f"extractelement {kind} {product}, i32 0"), width, 0)
    f.result(f.ins(f"extractelement {kind} {product}, i32 1"), width, 2)
    f.finish()


def bool_mask(module, width):
    """Bitcasts between an integer and the vector of i1 with one element per bit."""
    kind = f"<{width} x i1>"
    f = Function(module, f"mask_{width}", width)
    a, b = f.operand(0, width), f.operand(1, width)
    left = f.ins(f"bitcast i{width} {a} to {kind}")
    right = f.ins(f"bitcast i{width} {b} to {kind}")
    f.result(f.ins(f"bitcast {kind} {f.ins(f'xor {kind} {left}, {right}')} to i{width}"), width, 0)
    lanes = "0"
    for position, lane in enumerate((0, width // 2, width - 1)):
        bit = f.ins(f"zext i1 {f.ins(f'extractelement {kind} {left}, i32 {lane}')} to i64")
        lanes = f.ins(f"or i64 {lanes}, {f.ins(f'shl i64 {bit}, {position}')}")
    f.emit(f"store i64 {lanes}, ptr {f.word('%out', 2)}")
    # Whether any lane is set, as a vectorized loop with an early exit asks.
    any_lane = f.ins(f"icmp ne i{width} {f.ins(f'bitcast {kind} {right} to i{width}')}, 0")
    f.emit(f"store i64 {f.ins(f'zext i1 {any_lane} to i64')}, ptr {f.word('%out', 3)}")
    f.finish()


def compare_mask(module, lanes):
    """The mask of a comparison of `lanes` doubles as an integer of `lanes` bits."""
    kind, bools = f"<{lanes} x double>", f"<{lanes} x i1>"
    f = Function(module, f"mask_compare_{lanes}", 128)
    values = "poison"
    for lane in range(lanes):
        word = f.ins(f"load i64, ptr {f.word('%in', lane)}")
        number = f.ins(f"bitcast i64 {word} to double")
        values = f.ins(f"insertelement {kind} {values}, double {number}, i32 {lane}")
    ones = ", ".join(["double 1.0"] * lanes)
    below = f.ins(f"fcmp olt {kind} {values}, <{ones}>")
    f.result(f.ins(f"bitcast {bools} {below} to i{lanes}"), lanes, 0)
    unordered = f.ins(f"fcmp uno {kind} {values}, zeroinitializer")
    any_lane = f.ins(f"icmp ne i{lanes} {f.ins(f'bitcast {bools} {unordered} to i{lanes}')}, 0")
    f.emit(f"store i64 {f.ins(f'zext i1 {any_lane} to i64')}, ptr {f.word('%out', 2)}")
    f.finish()


def build(groups, widths=WIDTHS):
    module = Module()
    for width in widths:
        if "binop" in groups:
            for op in BINOPS:
                binop(module, op, width)
        if "icmp" in groups:
            for predicate in PREDICATES:
                icmp(module, predicate, width)
        if "cast" in groups:
            for narrow in [1] + [other for other in widths if other < width]:
                casts(module, narrow, width)
        if "narrow" in groups:
            for small in [other for other in widths if other < width <= 16]:
                narrow_compare(module, small, width)
        if "select" in groups:
            select(module, width)
        if "loop" in groups:
            loop(module, width)
        if "store" in groups:
            store(module, width)
        if "load" in groups and width % 8 == 0:
            load(module, width)
        if "array" in groups:
            array(module, width)
        if "struct" in groups:
            struct(module, width)
        if "aggregate" in groups:
            aggregate(module, width)
        if "gep" in groups:
            gep(module, width)
        if "pointer" in groups:
            pointer(module, width)
        if "global" in groups:
            global_constant(module, width)
        if "call" in groups:
            call(module, width)
        if "abi" in groups and width <= 64:
            abi(module, width)
        if "fp" in groups:
            floating(module, width)
        if "minmax" in groups:
            for op in MINMAX:
                minmax(module, op, width)
        if "abs" in groups:
            absolute(module, width)
        if "count" in groups:
            for op in ("ctpop", "ctlz", "cttz"):
                count(module, op, width)
        if "bswap" in groups and width % 16 == 0:
            unary_intrinsic(module, "bswap", width)
        if "bitreverse" in groups:
            unary_intrinsic(module, "bitreverse", width)
        if "saturating" in groups:
            for op in SATURATING:
                saturating(module, op, width)
        if "overflow" in groups:
            for op in OVERFLOW:
                overflow(module, op, width)
        if "funnel" in groups:
            for op in ("fshl", "fshr"):
                funnel(module, op, width)
        if "expect" in groups:
            expect(module, width)
        if "switch" in groups:
            switch(module, width)
        if "vector" in groups and width == c_bits(width):
            vector(module, width)  # other element widths are refused, see REFUSED
        if "mask" in groups and width != c_bits(width):
            bool_mask(module, width)  # the C widths belong to the vectors-of-i1 patch
        if "freeze" in groups:
            freeze(module, width)
    if "mask" in groups:
        for lanes in (2, 4):
            compare_mask(module, lanes)
    return module


DRIVER = r"""/* Generated by cbe_int_widths.py; do not edit. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef void test_function(const uint64_t *in, uint64_t *out);
struct test { const char *name; test_function *call; unsigned width; };
struct raw_test { const char *name; uint64_t (*call)(uint64_t); unsigned width; };
@DECLARATIONS@
static const struct test tests[] = {
@TESTS@
};
static const struct raw_test raw_tests[] = {
@RAW_TESTS@
  {0, 0, 0}
};

/* The 128-bit operand `kind` of a width: its edge values, then patterns. */
static void edge(unsigned width, unsigned kind, uint64_t value[2]) {
  uint64_t ones[2] = {~UINT64_C(0), ~UINT64_C(0)}, top[2] = {0, 0};
  if (width < 64) ones[0] = (UINT64_C(1) << width) - 1, ones[1] = 0;
  else if (width > 64 && width < 128) ones[1] = (UINT64_C(1) << (width - 64)) - 1;
  if (width <= 64) ones[1] = 0;
  top[(width - 1) / 64] = UINT64_C(1) << ((width - 1) % 64);
  value[0] = value[1] = 0;
  switch (kind) {
  case 0: break;
  case 1: value[0] = 1; break;
  case 2: value[0] = 2; break;
  case 3: value[0] = ones[0], value[1] = ones[1]; break;                 /* -1 */
  case 4: value[0] = ones[0] - 1, value[1] = ones[1]; break;             /* -2 */
  case 5: value[0] = top[0], value[1] = top[1]; break;                   /* minimum */
  case 6: value[0] = ones[0] ^ top[0], value[1] = ones[1] ^ top[1]; break; /* maximum */
  case 7: value[0] = top[0] | 1, value[1] = top[1]; break;
  case 8: value[0] = UINT64_C(0x5555555555555555), value[1] = value[0]; break;
  case 9: value[0] = UINT64_C(0xAAAAAAAAAAAAAAAA), value[1] = value[0]; break;
  case 10: value[0] = UINT64_C(0xFFFFFFFF00000000), value[1] = UINT64_C(0x00000000FFFFFFFF); break;
  default: value[0] = UINT64_C(0x0123456789ABCDEF), value[1] = UINT64_C(0xFEDCBA9876543210); break;
  }
}
enum { EDGES = 12, RANDOM = 80 };

static uint64_t random_state;
static uint64_t next_random(void) {
  random_state ^= random_state >> 12;
  random_state ^= random_state << 25;
  random_state ^= random_state >> 27;
  return random_state * UINT64_C(0x2545F4914F6CDD1D);
}

static uint64_t mix(uint64_t hash, const unsigned char *bytes, size_t count) {
  for (size_t i = 0; i < count; i++) hash = (hash ^ bytes[i]) * UINT64_C(0x100000001B3);
  return hash;
}

int main(int argc, char **argv) {
  const char *trace = argc > 1 ? argv[1] : 0;
  for (size_t t = 0; t < sizeof tests / sizeof *tests; t++) {
    uint64_t hash = UINT64_C(0xCBF29CE484222325), in[4], out[8];
    unsigned cases = 0;
    random_state = UINT64_C(0x9E3779B97F4A7C15) + tests[t].width;
    for (unsigned i = 0; i < EDGES * EDGES + RANDOM; i++) {
      if (i < EDGES * EDGES) edge(tests[t].width, i / EDGES, in), edge(tests[t].width, i % EDGES, in + 2);
      else for (int k = 0; k < 4; k++) in[k] = next_random();
      memset(out, 0xA5, sizeof out);
      tests[t].call(in, out);
      hash = mix(hash, (const unsigned char *)out, sizeof out);
      cases++;
      if (trace && !strcmp(trace, tests[t].name)) {
        printf("  in %016llx%016llx %016llx%016llx out",
               (unsigned long long)in[1], (unsigned long long)in[0],
               (unsigned long long)in[3], (unsigned long long)in[2]);
        for (int k = 0; k < 8; k++) printf(" %016llx", (unsigned long long)out[k]);
        puts("");
      }
    }
    printf("%s %u cases %016llx\n", tests[t].name, cases, (unsigned long long)hash);
  }
  for (size_t t = 0; raw_tests[t].name; t++) {
    uint64_t hash = UINT64_C(0xCBF29CE484222325), value[2];
    for (unsigned i = 0; i < 2 * EDGES; i++) {
      edge(raw_tests[t].width, i % EDGES, value);
      /* The second round sets every bit above the width. */
      if (i >= EDGES && raw_tests[t].width < 64) value[0] |= ~UINT64_C(0) << raw_tests[t].width;
      uint64_t result = raw_tests[t].call(value[0]);
      hash = mix(hash, (const unsigned char *)&result, sizeof result);
      if (trace && !strcmp(trace, raw_tests[t].name))
        printf("  in %016llx out %016llx\n", (unsigned long long)value[0], (unsigned long long)result);
    }
    printf("%s %u cases %016llx\n", raw_tests[t].name, 2u * EDGES, (unsigned long long)hash);
  }
  return 0;
}
"""


def driver(module):
    declarations = [f"test_function {function.name};" for function in module.functions]
    tests = [f'  {{"{function.name}", {function.name}, {function.width}}},'
             for function in module.functions]
    raw_tests = []
    for name, width, extension, result_bits in module.raw:
        bits = c_bits(width)
        argument = f"(uint{bits}_t)x"
        if extension == "zeroext" and width < bits:
            argument = f"(uint{bits}_t)(x & ((UINT64_C(1) << {width}) - 1))"
        if extension == "signext" and width < bits:  # sign-extend bit width-1 within the C type
            argument = (f"(uint{bits}_t)(((x & ((UINT64_C(1) << {width}) - 1)) ^ (UINT64_C(1) << {width - 1}))"
                        f" - (UINT64_C(1) << {width - 1}))")
        declarations.append(f"uint{result_bits}_t {name}(uint{bits}_t);")
        declarations.append(f"static uint64_t call_{name}(uint64_t x) {{ return {name}({argument}); }}")
        raw_tests.append(f'  {{"{name}", call_{name}, {width}}},')
    return (DRIVER.replace("@DECLARATIONS@", "\n".join(declarations))
            .replace("@TESTS@", "\n".join(tests))
            .replace("@RAW_TESTS@", "\n".join(raw_tests)))


def main(arguments):
    if not arguments:
        sys.exit(__doc__)
    output, widths = Path(arguments[0]), WIDTHS
    named = [argument for argument in arguments[1:] if not argument.startswith("widths=")]
    for argument in arguments[1:]:
        if argument.startswith("widths="):
            widths = [int(width) for width in argument[len("widths="):].split(",")]
    excluded = [argument[1:] for argument in named if argument.startswith("-")]
    groups = [argument for argument in named if not argument.startswith("-")] or GROUPS
    unknown = sorted(set(groups + excluded) - set(GROUPS))
    if unknown:
        sys.exit(f"unknown group(s) {unknown}; known: {GROUPS}")
    groups = [group for group in groups if group not in excluded]
    module = build(groups, widths)
    output.mkdir(parents=True, exist_ok=True)
    (output / "int_widths.ll").write_text(module.text())
    (output / "int_widths_driver.c").write_text(driver(module))
    for name, (diagnostic, body) in REFUSED.items():
        (output / f"int_widths_refused_{name}.ll").write_text(
            f"; expect: {diagnostic}\ntarget triple = \"x86_64-unknown-linux-gnu\"\n{body}\n")
    print(f"{len(module.functions) + len(module.raw)} functions over widths {widths}")


if __name__ == "__main__":
    main(sys.argv[1:])
