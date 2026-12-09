# Execution

This chapter defines lane selection, the mask and condition registers, branch
targets and ordering. Encodings are in [Encoding](encoding.md) and the selector
space these instructions draw on is in [Operands](operands.md).

## Mask selector

A gated instruction carries a 2-bit selector, PJ2. Its position depends on the
machine format:

| Format | PJ2 position |
|--------|--------------|
| `vop` | `INST_HI[13:12]` |
| `vop-imm`, `flat`, `tex-buffer`, `shared-memory`, `jump-stack` | `INST_HI[17:16]` |
| `sio-id`, `sio-imm` | `INST_HI[21:20]` |
| `sop`, `sop-imm-control`, `smem`, `prefix` | none |

PJ2 = k selects `pk`, so 0 selects `p0`. The instruction reference writes this selection as `@pk` before the mnemonic. The selected mask is an absolute lane set: it is not
intersected with `p0` or with the mask that was live before it. A format without
the field cannot be gated, and a non-zero selector on such an instruction is an
encoding error, not a silent fall back to `p0`.

## Gating

PJ2 gates the vector, flat, buffer, image and shared-memory families, including
the shared-memory loads, stores and atomics. The scalar formats have no field and
execute wave-wide. A gated store writes only the selected lanes and a gated load
updates only the selected destinations. A gated instruction reads the selected
register and does not define it; only an instruction that names `pk` as a
destination changes a mask register (see the measurement below).

An unselected lane keeps its previous value after a gated write.
Measured on LG200 CPIPE at 32 lanes, `p1 = 0x0000ffff`, destination preloaded to
`0xdeadbeef`, one observation each: `v_add.u32` left lanes 0..15 at
`0xdeadbeef + lane` and lanes 16..31 at `0xdeadbeef`; `v_mov.b32 v10, 0` left
lanes 0..15 zero and lanes 16..31 at `0xdeadbeef`; a gated `load.v.flat.b32`
from a cell holding `0x5a5a5a5a` left lanes 0..15 at `0x5a5a5a5a` and lanes
16..31 at `0xdeadbeef`. The claim that a gated vector write clears them -- that
`v_mov.b32` writes zero -- is refuted: the zeros are the instruction's own
value written to the lanes it selected. An `arch` sweep under
`LGPU_CS_GROUP=32,1,1`; the 24-lane control is the same sweep at 24 lanes.

Consequence: the two arms' writes are sequential, so they compose only because
an excluded lane keeps its value; on that retention, which is what was measured,
a merge MAY be built from one gated write per arm whose masks union to the parent
mask, and a value MAY be updated in place under a narrowed mask. Union alone does
not make the join. `v_select.b32` is still the form to use when neither arm's
value already sits in the destination.

## The mask registers

`p0..p3` occupy the scalar selector numbers `0x7c..0x7f`. They are ordinary
scalar registers with distinguished numbers.

| Selector | Register | Content at wave entry |
|---------:|----------|-----------------------|
| `0x7c` | `p0` | the launch lane mask |
| `0x7d` | `p1` | uninitialised: no rule, and not the launch mask (reads `0xffffffff` at launch, later whatever the last dispatch left) |
| `0x7e` | `p2` | uninitialised: no rule (`0x00000003` on the first run, afterwards what the last dispatch left) |
| `0x7f` | `p3` | uninitialised: no rule (`0x00000009` on the first run, `0xcccccccc` after a dispatch wrote it) |

A mask is one 32-bit word with one bit per lane, so one register covers one wave
of 32 lanes; the sources do not establish a wider wave. A shader MUST capture the
launch mask from `p0` before it writes `p0`: nothing else records which lanes were
active at entry. Keeping the live mask in `p0` is a convention, not a requirement,
because PJ2 names any of the four.

`p0` is the launch's lane set: 32 lanes read `0xffffffff`, 24
lanes `0x00ffffff`, 16 lanes `0x0000ffff`. The other three carry no value: a
first measurement read `p1 = 0xffffffff`, `p2 = 0x00000003`, `p3 = 0x00000009`,
but reading them again after other dispatches returned the constants those
dispatches had written into the same registers, and repeated launches into one
context kept returning them. So `p1`..`p3` are not initialised at wave start,
are not the launch mask, and MUST be written before they are read: `p1`
materialised as a parent mask would wrongly include the inactive lanes, and an
allocator MUST NOT treat any of the three as a free register whose contents a
previous dispatch might still supply.

A mask word is an ordinary operand for the scalar logic ops: `s_and.b32`,
`s_andn2.b32`, `s_or.b32` and `s_xor.b32` take masks as both sources and as
destination, compute the bitwise result in place and leave their sources
unchanged, and `s_andn2.b32 d, a, b` is `a & ~b` -- `0xf000f000`, not the
reversed `0x0f000f00`.

A vector compare writes `RD8`: a mask register, or an SGPR holding the 32-bit
lane mask. `s_wqm.b32` widens each non-zero quad to `0xf`; `s_quadmask.b32`
reduces each to one bit in bits 0..7, so the two are not inverses.

A gated compare writes `gate & cond`, already intersected, into either
destination form and does not modify the gate (see [Gating](#gating)).
`v_select.b32` reads its condition from a mask register or from an ordinary
scalar holding the same word, interchangeably: the two forms gave identical
per-lane results.

Any instruction whose scalar destination names `0x7c..0x7f` writes that
register. `s_mov.b32` copies a mask as an ordinary scalar irrespective of the
mask in effect, so a mask saved to an SGPR and reloaded later is the same lane
set.

A mask register is also encodable in a vector form's 11-bit general-source field,
`GJ11` or `GK11`: the field carries the same selector byte as the 8-bit source
fields, so `0x7c..0x7f` encode there as they do in an 8-bit operand.

Read as **vector data** a mask register supplies its whole 32-bit
word to every lane, not bit *i* to lane *i*: with `p1 = 0x0000ffff`, both
`v_mov.b32 v10, p1` and `v_add.u32 v10, p1, zero` wrote `0x0000ffff` into all 32
lanes, and `v_cmp.eq.u32 p1, zero` under the same value wrote an empty mask (the
word is not zero, on any lane) rather than the `0xffff0000` a per-lane read would
give. A control arm moving `0x11111111` from an ordinary scalar wrote that word to
every lane, so the table is not what made the values uniform. Consequence: a 1-bit
select lowered as `(true & m) | (false & ~m)` answers the true arm on every lane,
and a mask that must become per-lane data has to go through `v_select.b32` with
the mask as its *condition* operand.

## Condition register

SCC is a single system register at selector `0x80`, outside both ordinary
register files. Only one SCC value can be live at a time: a consumer MUST sit
between its producer and the next SCC write.

The immediate compare family writes SCC implicitly. Elsewhere SCC is an ordinary
selector: `s_addc.u32` and `s_subb.u32` take their carry or borrow from a
selected register, `s_select.b32` selects on one, and `cb`/`czb` test one.
Naming SCC is a choice, not an implicit input.

UNRESOLVED: the value a writer leaves. One family's reference gives `0xffff` for
true, the immediate family's gives 1. Consumers test zero against non-zero and
MUST NOT compare SCC with a particular non-zero value.

## The carry word

The alu-carry rows carry a second result at `INST_LO[23:16]`, and the same byte
is their third source. It names **one scalar-file word** — an ordinary scalar
register or a mask register — holding the per-lane carry or borrow bitmap:

| Rows | Role of the word |
|------|------------------|
| `v_add.u32`, `v_add.i32` | Carry-out bitmap, written |
| `v_sub.u32`, `v_subrev.u32` | Borrow-out bitmap, written |
| `v_addc.u32`, `v_subb.u32`, `v_subbrev.u32` | Carry or borrow bitmap, read as the third source and written back |

- Bit *i* is lane *i*, lanes 16..31 included. A partial `PJ2`
  mask writes zero into the bits of the lanes it excludes; in the same
  measurement those lanes kept their previous vector destination. That is one
  observation on these six forms at 32 lanes, and it agrees with the retention
  [Gating](#gating) records for three further shapes.
- The word is one 32-bit register, named by the field like any other scalar
  operand. 
- A mask register is a legal base because the mask file is four more 32-bit
  scalar words (see [the mask registers](#the-mask-registers)); only
  `0x7c..0x7f` can be named by `PJ2`, so a bitmap held in an ordinary scalar
  gates nothing until it is copied into one of those four.
- It is a wave register, not a per-lane one. Above a single wave the merge is
  unmodelled: two waves writing one word leave whichever stored last.
- `RD8` means this word only in the alu-carry rows. A compare uses the same byte
  for a single register: a mask register for the predicate form, an ordinary
  scalar for the per-lane ballot, intersected with the mask in effect (see the
  destination notes in the [vector family](families/vector.md#destination-tuples)).
- A carry word and a compare result are therefore both plain per-lane bitmaps in
  scalar-file registers, and a producer MAY keep independent chains in different
  registers: the field names the register, and no base is privileged
  (`v_add.u32` with `a = 0xffffffff`, `b` = lane index writes
  `0xfffffffe` into `s6`, into `s10` and into `p1` alike).

## Branches and the program counter

An instruction is two dwords, eight bytes. A branch carries a signed 32-bit
displacement in `INST_LO[31:0]`, counted in eight-byte instructions from the
instruction after the branch:

```text
target = address(branch) + 8 + displacement * 8
```

It spans -2^31..2^31-1 instructions. There is no delay slot and no NOP padding
after a branch.

| Mnemonic | Condition | Taken when |
|----------|-----------|------------|
| `b` | none | always |
| `cb` | selector in `INST_HI[7:0]` | the 32-bit condition is non-zero |
| `czb` | selector in `INST_HI[7:0]` | the 32-bit condition is zero |

The condition selector may name an SGPR, an inline constant, a mask register or
SCC. A mask condition is one 32-bit value, so the branch is a wave-wide decision
taken when any bit is set, not a per-lane branch. That is why divergence uses a
narrowed mask and an unconditional branch. A branch terminates its block.

`jpush` and `jpop` push and pop a control-flow record on a jump stack and both
carry PJ2; `jirl` writes a return position to a scalar pair and jumps to a pair
plus a displacement, and `getpc` writes a control-flow position to a pair.
UNRESOLVED: whether PJ2 gates `jpush` and `jpop`, and which
instruction's position the `jirl` and `getpc` pairs hold, in byte or instruction
units.

## Divergence

A divergent region is a mask value, not a separate control-flow state. Entering a
region narrows the mask, every instruction in the region selects the narrowed
register, and leaving the region restores the parent mask. With P the parent
mask, cond the branch condition and r the lanes a break removes:

```text
if:       then = P & cond        else = P & ~cond        merge = P
loop:     header = P             exit = P                 back edge = latch mask
break:    V' = V & ~r            for every value V still live
uniform:  control flow changes, the mask does not
```

The `&` in that block costs no instruction: gating the compare
with `P` writes `P & cond` directly. `8 < lane` is true for lanes 9..31,
`0xfffffe00`; under `p1 = 0xffff0000` the word written was `0xffff0000`, under
`p1 = 0x0000ffff` it was `0x0000fe00`, and the gate was unchanged. The same
compare written into the ordinary scalar `s5` under `0xffff0000` also gave
`0xffff0000`. So the true mask needs no `s_and.b32` beside the compare. The else
mask costs one `s_andn2.b32` of the two masks, which is `a & ~b`. Both forms
cost one instruction each, because a mask destination is an ordinary scalar
destination.

Both arms of a divergent `if` lie on the wave's path, so every instruction of an
arm is reached even when no lane in its mask is active. A value written in an arm
and read after the merge MUST be rebuilt at the merge, in one of four forms,
cheapest first: a predicated update in place under the narrowed mask, which costs
no instruction because the lanes an arm excludes already hold the join value; one
gated write per arm, whose masks union to the parent mask, which also costs no
instruction because the second write leaves the first one's lanes alone; a
`v_select.b32` per destination, one instruction, for a value neither arm already
has in the destination; or a full-width rewrite once the parent mask is
restored. A value
only the arm reads needs no merge: every read of it runs under the same mask.

Four mask values can be resident at once; a value that cannot get a register is
copied into one before each instruction it gates, at one `s_mov.b32` per gate. A
compiler SHOULD keep at most four values live in a block.

## Ordering and barriers

`check` carries its domain in `INST_LO[3:0]`:

| Bit | Domain |
|----:|--------|
| 0 | kernel and scalar |
| 1 | vector memory, read |
| 2 | vector store, write |
| 3 | shared memory |

The bits combine; `0xf` names all four and is what a producer SHOULD use when the
pending class is unknown. `check` orders work already issued on the executing
path. It is not a lane rendezvous or a host fence, and a `check` before a
narrowed region does not order work issued inside it. It has no PJ2, so it cannot
be gated: the mask decides which lanes reach it, not what it orders.

`flag` has the same operand layout but updates execution-domain state, including
the memory (VM) selector, instead of ordering. `barrier` has no operand and no
PJ2. It synchronises the participating invocations of one workgroup and orders
the memory they share, and it is not a substitute for `check` on memory the
workgroup does not share.
