# Vector ALU Family

The vector ALU family is the lane-wise compute core: 374 rows that read the
vector register file, optionally combine it with a scalar register, a lane mask
or an inline constant, and write a vector register or a mask. This chapter
covers what the rows share - the two machine formats, the source selector,
destination tuples, the modifier fields, mask gating, condition results, the
floating-point policy, the conversion rules and the matrix rows. The rows
themselves are in the [vector index](../../instructions/vector-alu.md).

## Forms

Two machine formats carry 372 of the 374 rows. The other two, `v_bperm.sm.b32`
and `v_perm.sm.b32`, take the shared-memory format and form their byte selection
through the workgroup path rather than from the operand words alone.

| Form | Format | Opcode bits | Sources | Destination | Literal | Rows |
|------|--------|-------------|---------|-------------|---------|-----:|
| Register | `vop` | `INST_HI[27:14]` | Zero to three selectors | `VD8` or `RD8` | None | 265 |
| Immediate | `vop-imm` | `INST_HI[27:18]` | One selector | `INST_HI[15:8]` | `INST_LO[31:0]` | 107 |

| Bits | Field | Role |
|------|-------|------|
| `INST_LO[7:0]`, `INST_HI[2:0]` | `GJ11` | First source selector, 11 bits |
| `INST_LO[15:8]`, `INST_HI[5:3]` | `GK11` | Second source selector, 11 bits |
| `INST_LO[23:16]`, `INST_HI[8:6]` | `GA11` | Third source selector, 11 bits |
| `INST_LO[31:24]` | `VD8` | Vector destination |
| `INST_LO[31:24]` | `RD8` | Scalar or lane-mask destination |
| `INST_LO[23:16]` | `RD8` | Second result: carry, borrow or condition |
| `INST_HI[10:9]` | `M.mod2` | Instruction modifier |
| `INST_HI[11]` | `M.clmp1` | Instruction modifier |
| `INST_HI[13:12]` | `PJ2` | Mask selector |
| `INST_LO[31:0]` | `IK32`, `IJ32` | 32-bit literal, immediate form only |
| `INST_HI[7:0]` | `VJ8` | Vector source, immediate form only |
| `INST_HI[15:8]` | `VD8` or `RD8` | Destination, immediate form only |
| `INST_HI[17:16]` | `PJ2` | Mask selector, immediate form only |

The immediate form moves the destination into the high word because the low
word holds the literal, and it carries no `M.mod2` or `M.clmp1`: its arithmetic
policy is the row's and not selectable. A row that uses fewer source selectors
than its format provides names no operand in the unused slot, so those bits are
neither fixed nor an operand and a producer MUST write zero there.

## Source selectors

An 11-bit selector names one register or one inline constant and carries two
per-source value modifiers:

| Bits | Meaning |
|------|---------|
| `[7:0]` | Register number, or the base encoding of an inline constant |
| `[8]` | Set: vector register. Clear: scalar register or inline constant. |
| `[9]` | Magnitude of the source: the sign bit is cleared |
| `[10]` | Negation of the source: the sign bit is flipped |

With bit 8 clear, the low byte selects from the scalar file or the constant
table: `0x00`-`0x65` are `s0`-`s101`; `0x66` is integer zero and `0x67` the
zero of a 64-bit source's high half; `0x7c`-`0x7f` are `p0`-`p3`; `0x80` is
`SCC`; `0xa0`-`0xdf` are the integers 1 to 64 and `0xe0`-`0xef` the integers -1
to -16; and `0xf0`-`0xfa` are 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, pi,
e and 1/(2 pi). The remaining bases, `0x68`-`0x7b`, `0x81`-`0x9f` and
`0xfb`-`0xff`, have no assigned meaning and a producer MUST NOT use them.

The two modifier bits apply to an inline constant as well as to a register, so
a negated literal is still one selector. They act on the value before the row's
operation and are visible only where the row exposes the sign. `v_max.u32`
documents the pair directly: `0x200` clears the sign bit, turning `0x80000000`
into `0x00000000`, and `0x400` flips it, moving the same pattern to the other
end of the unsigned order. `v_mov.b32` documents them as a magnitude or a
negation of any 32-bit pattern, floating point and NaN included. Where the
operation discards the bit the modifier acts on, the modifier is inert: on
`v_mul24.i32` and its siblings the reduction drops bit 31, so neither bit can
negate the result.

A source whose layout says `x2` is 64 bits wide: an even-aligned vector pair
whose base occupies the selector a single register would use, or one inline
constant replicated into both halves. The suffix adds no encoding bit of its
own.

## Destination tuples

`VD8` names a vector register. A destination whose layout says `x2` writes two
consecutive registers and its base MUST be even; the suffix states the width a
reader must honour, not an extra field, and the field always carries the base.

`RD8` names a register in the scalar file: `0x00`-`0x65` an ordinary scalar
register, `0x7c`-`0x7f` a mask register. A comparison uses that field in either
role. Naming a mask register selects the predicate form, which gates a later
instruction per lane.

Naming an ordinary scalar register writes the **per-lane bitmap**: bit *i* is
lane *i*'s compare result, and the word is intersected with the mask the
instruction runs under. At 32 lanes, `v_cmp.eq.u32 p0, s5, s4, v0`
reads back `0x00000001` for `s4 = 0` and `0x80000000` for `s4 = 31`, the same
`0x80000000` comes out of the predicate form (`p1`), `v_cmp.lt.u32` with
`s4 = 16` gives `0xfffe0000` (so the first source is compared against the
second), and `s4 = 31` under `p0 = 0x0000ffff` gives `0x00000000`. A producer MAY
read the word as a ballot over the active lanes. The sixteen-lane case vectors
hold `0x0000ffff` for an all-true comparison because sixteen lanes are active
there, not because the word is fixed.

In the alu-carry rows this field means something else again: the [carry
word](../execution.md#the-carry-word), one scalar-file register holding the
per-lane carry or borrow bitmap.

Ten rows carry a second result at `INST_LO[23:16]`, the byte a third source
would otherwise use:

| Rows | Second result |
|------|---------------|
| `v_add.u32`, `v_add.i32` | Per-lane carry out |
| `v_sub.u32`, `v_subrev.u32` | Per-lane borrow out |
| `v_sub.i32` | Assigned; its content is UNRESOLVED |
| `v_addc.u32`, `v_subb.u32`, `v_subbrev.u32` | Carry or borrow state, read and written |
| `v_absdiff.i32`, `v_absdiff.u32` | Per-lane condition; content UNRESOLVED |

The second result occupies the scalar-file register `RD8` names: one 32-bit
word, bit *i* = lane *i*, lanes 16..31 included. See [the carry
word](../execution.md#the-carry-word).

`v_firstv2s.b32` is the other shape of scalar destination: it copies one active
lane's word to a scalar register unchanged and leaves no vector result.

A gated compare writes `gate & cond`, already intersected, into
either destination form, and leaves the gate unchanged. `8 < lane` is true for
lanes 9..31, `0xfffffe00`; under `p1 = 0xffff0000` the word written was
`0xffff0000`, under `p1 = 0x0000ffff` it was `0x0000fe00`, and the same
compare into the ordinary scalar `s5` under `0xffff0000` also wrote
`0xffff0000`.

A gated vector write leaves the excluded lanes holding their
previous value. With `p1 = 0x0000ffff` and the destination preloaded to
`0xdeadbeef`, `v_add.u32` gave lanes 0..15 `0xdeadbeef + lane` and lanes
16..31 `0xdeadbeef`, `v_mov.b32 v10, 0` gave lanes 0..15 zero and lanes 16..31
`0xdeadbeef`, and a gated flat load from a cell holding `0x5a5a5a5a` gave lanes
0..15 `0x5a5a5a5a` and lanes 16..31 `0xdeadbeef`. The zeros a gated
`v_mov.b32` leaves are its own value in the selected lanes, not a clear.

`v_select.b32` reads its condition operand from a mask register or from an
ordinary scalar holding the same word, interchangeably: with `p1 = 0x0000ffff`,
`v8 = lane` and `v12 = 0x100 + lane`, the two forms gave lanes 0..15 =
`0x0..0xf` and lanes 16..31 = `0x110..0x11f` alike, so no copy is required.

## Modifiers

Every register-form row carries `M.mod2` at `INST_HI[10:9]` and `M.clmp1` at
`INST_HI[11]`; no immediate-form row carries either. They are the
GCN-lineage output modifier and clamp, and both are measured on this family
by the `vop-mod-clamp` and `vop-int-mod` arms:

- `M.mod2` scales the result - `0` x1, `1` x2, `2` x4, `3` /2. `v_add.f32`
  of 2.0 + 1.5 lands 3.5 / 7.0 / 14.0 / 1.75, and the compiler spells the
  three nonzero values `mul2`, `mul4` and `div2`. An integer row ignores it:
  `v_add.u32` of 6 + 2 lands 8 for every value.
- `M.clmp1` clamps a float result to [0.0, 1.0] - 3.5 lands 1.0 and -3.5
  lands 0.0 - and it runs after the scaling, since 0.75 with `M.mod2` = `1`
  lands 1.0 rather than 1.5. The infinities land on the ends (+inf gives 1.0,
  -inf gives 0.0) and a NaN lands 0.0 whichever sign it carries, while the
  same row without the clamp passes the NaN through as `0x7fc00000`. An
  integer row ignores it: 3 + 5 lands 8.
- Both fields default to `0`, which is the identity, so a stream that writes
  zero gets the unscaled, unclamped result - the reason they went unnoticed
  for so long. A producer that is not deliberately testing them writes zero.

## Conditions and masks

On LG200 CPIPE with all 32 lanes active, bit *i* of s6
belongs to lane *i*, including lanes 16–31. The unsigned register forms
`v_add.u32`, `v_sub.u32` and `v_subrev.u32` write the carry or borrow
bitmap to s6. The forms `v_addc.u32`, `v_subb.u32` and `v_subbrev.u32`
read the input bits from s6 before replacing them with their output bits.
The reversed forms compute the borrow for the second operand minus the first.
All six used `p0, v8, v4, v5, s6` (the carry word), zero modifiers 
and an independently seeded s7. All retained s7 —
the neighbouring word is not part of the operand. A one-hot input of 0x80000000 affected only
lane 31. A carry generated only in lane 31 wrote 0x80000000 to s6.

The sixteen-lane reference vectors cover lanes 0–15. With uniform arithmetic
operands the shared vector readback of the consuming forms combines lane
results by OR. The 32-lane measurement used one address per lane.

With the same six register forms and a partial p0, s6 received
the computed carry or borrow bitmap AND p0. Every excluded lane retained its
previous v8 value and contributed a zero bit to s6, including when its input
bit was one. Two complementary s6 seeds and eight p0 values exercised empty,
full, alternating, boundary and single-lane masks. s7 and p0 retained the
installed mask.
[Per-lane readback](../../appendices/verification.md#rd8-per-lane-readback-on-cpipe)

A mask selector names one of `p0`-`p3` and gates the instruction; the field is
`INST_HI[13:12]` in the register form and `INST_HI[17:16]` in the immediate
form. The selected mask is an absolute lane set, not a predicate the instruction
evaluates per lane, and the instruction does not modify it. A lane the mask
excludes keeps its previous destination value, so a merge MAY be built from two
gated writes whose masks union to the parent mask (see [destination
tuples](#destination-tuples)). The selector table is in
[Execution](../execution.md).

A comparison is the family's mask producer, in the two destination forms
described above. It reads its operands as the row's width and signedness; a NaN
operand makes an ordered predicate false, and the ordered and unordered
spellings are separate rows.

## Floating point

The policy is fixed by the row, not selected by a field: there is no rounding
mode, no flush control and no denormal-mode bit anywhere in the family.

| Behaviour | Value |
|-----------|-------|
| Rounding | Nearest, ties to even |
| Denormal input | Treated as zero |
| Denormal result | Flushed to a signed zero |
| Derived NaN | `0x7fc00000` |
| Propagated NaN | Keeps the source sign and payload, quieted if signalling |
| Overflow | Infinity, never a clamped finite maximum |

A NaN arriving on an operand is propagated rather than replaced; only a NaN the
operation itself creates takes the canonical pattern. `v_min.f32` and
`v_max.f32` propagate a NaN from either position and return it, so the ordering
is not total: a NaN candidate wins against a numeric one. Equal-magnitude zeros
resolve to the negative zero for the lesser selection and to the positive zero
for the greater.

The remaining special cases are per row. Infinity added to negative infinity and
zero multiplied by infinity both give `0x7fc00000`. `v_sqrt.f32` returns
`0xffc00014` for a negative source that is neither zero nor NaN, and negative
zero returns negative zero. `v_fma.f32` keeps the product exact and rounds once,
so a sum that cancels the leading bits of the product keeps the residual; its
NaN precedence is the addend, then the first multiplicand.

Reciprocal, reciprocal square root, square root, logarithm, exponential, sine
and cosine are approximations. The accuracy away from the points their rows fix
is UNRESOLVED, so a correctly rounded result needs a refinement step.

## Conversions

Conversion rows move between integer widths, between integer and floating point,
and between floating-point widths. The direction decides the failure mode:

- Integer to float rounds to nearest, ties to even, and cannot overflow.
  `v_fcvt.f32.i32` sends `0x7fffffff` to `0x4f000000`, the encoding of 2^31,
  and converts `0x80000000` exactly.
- Float to integer rounds to nearest, ties to even, and clamps at both ends of
  the destination range. `v_fcvt.i32.f32` leaves `0x7fffffff` and `0x80000000`;
  `v_fcvt.u32.f32` leaves `0xffffffff` for a source at or above 2^32 and zero
  for a negative source.
- Narrowing floats round once. `v_fcvt.f16.f32` keeps a result below the
  half-precision normal range as a subnormal instead of flushing it, and an
  out-of-range result becomes an infinity rather than a saturated maximum.
- Widening `v_fcvt.f32.f16` is exact for every binary16 value that survives the
  flush, but the flush decision is taken on the source format, so the binary16
  subnormal `0x0001` becomes zero although it is an ordinary binary32 value.

The pack rows are not conversions. `v_pack.i16.i32` and `v_pack.u16.u32` place
the low 16 bits of each source side by side with no range check, so a source
wider than the field silently loses its top bits; the immediate forms of the
same names clamp the literal instead, so `0x10000` contributes `0x7fff` to the
signed form and `0xffff` to the unsigned one. `v_pack.i8.i32` clamps the first
source to the signed 8-bit range and inserts it into a byte of the third source
chosen by the second source modulo four. `v_pack.u8.u32` inserts the smaller of
the raw word and `0xff`, a pattern comparison and not a numeric clamp.
`v_sext.i32.i8` and its siblings extend the low element exactly, with no
rounding, saturation or flush.

## Matrix rows

Eight rows multiply a packed 8-bit matrix by a packed 8-bit matrix and add a
32-bit accumulator. Shape and signedness are opcode bits rather than operand
fields, so every member is a separate row:

| Shape | Product | Operand tuples | Rows |
|-------|---------|----------------|-----:|
| `v_mma.8816.*` | 8x16 by 16x8, accumulated into 8x8 | `GJ11`, `GK11` one register each; `GA11`, `VD8` two-register tuples | 4 |
| `v_mma.323216.*` | 32x16 by 16x32, accumulated into 32x32 | `GJ11`, `GK11` four-register tuples; `GA11`, `VD8` thirty-two-register tuples | 4 |

The signedness pair occupies two adjacent opcode bits inside `INST_HI[27:14]`.
The first name component describes `GJ11` and the second describes `GK11`.
`i8_i8` sets both bits, `u8_u8` leaves both clear, `i8_u8` sign-extends only
the first source, and `u8_i8` sign-extends only the second. The mixed direction
is fixed by the 323216 probe with `0xfe` and `0x02` operands. The first mixed
form returns `0xfffffff0`, while the second returns `0x000007f0`.

For the 8816 shape, with `byte` the byte index inside a lane:

```text
GJ11: 8x16, row = lane / 4, k = 4 * (lane % 4) + byte
GK11: 16x8, k as above,     j = lane / 4
VD8:  8x8 i32, row = lane / 4, j = 2 * (lane % 4) + word
```

For the 323216 shape, `r` is the register index relative to the operand's
tuple base. `byte` starts at the least significant byte of each word.

```text
GJ11: A[row, k] with row = 8*r + lane/4, k = 4*(lane%4) + byte
GK11: B[k, col] with col = 8*r + lane/4, k = 4*(lane%4) + byte
GA11/VD8: C/D[row, col] with row = 8*(r/8) + lane/4,
                             col = 8*((r%8)/2) + 2*(lane%4) + r%2
```

Each destination word adds the 16 products for its row and column to
the accumulator at the same register and lane, modulo 2^32.
[HW-observed] CPIPE `csp mma 144..147` compares all 1024 words per
signedness variant against the full-wave CPU oracle with nonuniform A, B
and C. This observation covers a full 32-lane wave, disjoint register
tuples and the default modifiers. Cases `80..143` isolate packed byte
pairs for the unsigned variant.

The accumulator is an operand, so a contraction is a chain of ordered steps from
a defined start, and the chain wraps modulo 2^32: it neither saturates nor
faults, so an overflowing accumulation is silent. Both sources are read as bytes
of the declared signedness, so a packed unsigned field in a signed member needs
sign-extension or re-packing first.

Cooperative matrices do not travel through these rows. The supported path holds
a cooperative matrix as eight eight-component vectors, one per row, and expands
the multiply into ordinary lane-wise operations over a thirty-two-lane subgroup.
A producer that wants the matrix rows MUST emit them directly.

## Matrix reads

`load.sm.matrix.x1`, `load.sm.matrix.x2` and `load.sm.matrix.x4` read a matrix
plane from the launch-persistent matrix file into a contiguous register tuple.
`VJ8` holds the byte address as a single vector register even in the wide forms,
`VD8` is the tuple start, and no shared-memory base register is encoded because
the launch supplies the segment.

For the single-plane form, with `s` the per-lane address stride in words:

```text
word = base + (lane & 3) + s * (lane >> 2)
```

Lane *n* receives element *n* of a four-column matrix whose row pitch is the
caller's stride. The mapping follows the stride and not each lane's own address:
a constant added to every lane's address shifts the whole result and changes
nothing else. The 16-bit field at `INST_HI[15:0]` is inert - writing small
values into it leaves the result bit-identical - and the opcode field
`INST_HI[26:18]` carries `0x031`, `0x032` and `0x033` for the three widths.

For the 32-lane CPIPE launch with a four-byte stride, successive planes
read words eight positions apart. The x2 and x4 forms wrote two and four
consecutive VGPRs starting at v12. Guard registers through v19 retained
their values across all 32 lanes. The exact launch and the remaining
address questions are recorded in the [memory family](memory.md#shared-memory).

## Family map

| Group | Behaviour |
|-------|-----------|
| Comparisons | 160 rows over 16-, 32- and 64-bit integers and floats, ordered and unordered. Each writes a mask word. |
| Conversions | 23 `v_fcvt.*` rows between integer and float widths, and between float widths. |
| Multiply | `v_mul_*`, `v_mul24_*`, `v_mul_hi.*`, `v_mac.*` and the four `v_dp4a.*` dot products. |
| Add, subtract, difference | `v_add.*`, `v_sub.*`, `v_subrev.*`, `v_absdiff.*`, and the carry and borrow forms. |
| Minimum and maximum | `v_min.*`, `v_max.*` and the three-way `v_min3.*`, `v_med3.*`, `v_max3.*`. |
| Logic and bit field | And, or, xor, not, bit-field extract and insert, count, scan, reverse. |
| Shifts and rotates | Shift, rotate, reversed and immediate forms; the count is masked. |
| Packing | Pack and unpack between widths, saturating and normalized variants. |
| Data movement | Move, permute, byte permute, lane broadcast, quad and shared-memory permute. |
| Matrix | Packed 8-bit multiply-accumulate, matrix plane read. |
| Special values | Cube-face selection, exponent and mantissa manipulation, derivatives. |

## Open questions

- Whether `M.mod2` reaches any row outside the float ALU ones (it is inert on
  the integer add measured above).
- Whether the two per-source modifier bits compose as a negated magnitude when
  both are set.
- Whether a carry is produced for a lane the row's tuple width leaves unwritten;
  a lane the mask excludes contributes a zero bit to the carry word
  ([the carry word](../execution.md#the-carry-word)).
- The second result of `v_sub.i32`, and the condition result of the absolute
  difference rows.
- The accuracy of the approximation rows beyond the points their cases fix.
- The plane addressing of matrix reads including the register count of `x4`.
- Which lane `v_firstv2s.b32` selects when several are active.
