# Instruction Reference

The catalog contains 768 instruction rows. Each mnemonic identifies a row.
A row can admit several modifier settings and register selections. The seven
family indexes each contain one section per mnemonic.
[Encoding](encoding.md) covers the words and their masks, [Operands](operands.md)
the selector each field encodes, and each family chapter what its rows share.

## Reading a row

| Section | What it carries | Present |
|---------|-----------------|---------|
| Heading | The mnemonic as the assembler spells it, as a second-level heading of the index page. | always |
| `Syntax` | Operand roles in assembly order and supported modifier spellings. | always |
| `Description` | The operation, results and relevant boundary behaviour. | always |
| `Example` | One instance with concrete registers and immediates. | always |
| `Encoding and operands` | Bit fields, format and base encoding. | always |
| `Operation` | Reference pseudocode or the scope of the available model. | when available |
| `Latency` | Relative cost from the measurement table. | when measured |

`@pN` selects the execution mask. Its four spellings are `@p0` through
`@p3`. A bare `pN` in an operand position reads or writes the scalar
bitmap. For example, `@p2 v_cmp.lt.f32 p1, v4, v5` reads the execution
mask in `p2` and writes the comparison result to `p1`. For a jump-stack,
SIO or shared-copy instruction with an unconfirmed PJ role, `pj(pN)`
records the selector value without assigning it a gating effect.

Register ranges include both endpoints. `v[4:7]` and `s[4:7]` each name
four consecutive registers in their respective files. For a general source,
a vector range illustrates the width. The field's selector class determines
whether a scalar range or inline constant can also be supplied.
Square brackets around a trailing modifier mark it as optional.
Examples use the default modifier settings unless they print a modifier.
In register-form vector ALU instructions, `mod(bits)` gives the two bits
of `M.mod2` and `clmp(bit)` the bit of `M.clmp1`. The arithmetic
descriptions apply with both fields zero. Nonzero behaviour is unconfirmed.
Flat memory instructions show the scalar base explicitly. LACM assembly
can omit that base and writes the execution mask first after the mnemonic.

## Encoding and operands

Each word is drawn from bit 31 at the left, `INST_HI` above `INST_LO`. A span
is one field or one run of bits of a single class, with its bit range under the
label:

| Label | Meaning |
|-------|---------|
| field name | An encoded operand. The label is the name's leading capital letters, so `VD8` and `VD8x2` print `VD` and `GJ11` prints `GJ`; an `X` name keeps its index, so `X0_16` prints `X0`. A modifier drops the `M.` and abbreviates the stem: `M.dmask4` prints `DM`, `M.bl11` prints `B1`. |
| `F` | Fixed: the base word carries the required value. |
| `OP` | Opcode bit. |
| `R` | Reserved bit. |
| `PARAM` | A parameter position with no declared field. |
| `·` | Ignored bit. |

A bit is drawn in one class only. A named field wins over every mask, then
opcode, ignored, reserved, parameter and fixed; the fixed and opcode masks that
[Encoding](encoding.md) defines overlap in every row, so a bit that both claim
is drawn as `OP`.

Under the strip, `Base encoding` prints both words in hexadecimal, and the field
values are read from that word. Each active field then appears as a chip and in
a `Field / Encoded bits / Width` table, both carrying the field name, its bit
range and its width; the chip adds a role sentence keyed on the name prefix:
`PJ` a predicate selector, `V` a vector operand with `VD` as its destination,
`G` a general source, `R` a scalar operand or descriptor base with `RD` as a
result, `I` an immediate, `UO` an unsigned offset, `X` a field the row defines,
and `M.` a modifier. A name ending in `xN` prints as the base of an
`N`-register tuple.

The base word is not an identifier. `siordrot` and `v_pack.imm.snorm16.f32`
belong to different formats and print the same pair, `0x00000000` /
`0x01000000`; `siowrrot.id` and `v_cmp.imm.f.f16` print `0x00000000` /
`0x04800000`. Identify a row by its mnemonic and decode it through its format.

A declared field whose bits the row does not classify as parameter positions is
listed under inactive fields. The bit diagram shows their class. For example,
the buffered atomic `VQ8` bits are ignored, while the flat atomic `M.bl11`
bits are in the fixed and opcode masks. Three rows declare no field at all — `barrier`, `exit`, `nop` — and
print `No active operand fields in this row.`

## Families

| Family | Rows | Machine formats | Chapter | Index |
|--------|-----:|-----------------|---------|-------|
| Vector ALU | 374 | `vop` 265, `vop-imm` 107, `shared-memory` 2 | [Vector](families/vector.md) | [Index](../instructions/vector-alu.md) |
| Scalar ALU | 119 | `sop` 70, `sop-imm-control` 49 | [Scalar](families/scalar.md) | [Index](../instructions/scalar-alu.md) |
| Memory and image | 138 | `tex-buffer` 98, `shared-memory` 16, `flat` 14, `smem` 10 | [Memory](families/memory.md) | [Index](../instructions/memory-image.md) |
| Atomic | 97 | `tex-buffer` 39, `shared-memory` 32, `flat` 26 | [Atomic](families/atomic.md) | [Index](../instructions/atomic.md) |
| Control and ordering | 20 | `sop-imm-control` 13, `prefix` 3, `shared-memory` 2, `jump-stack` 2 | [Control](families/control.md) | [Index](../instructions/control-prefix.md) |
| SIO and export | 17 | `sio-id` 11, `sio-imm` 6 | [SIO](families/sio.md) | [Index](../instructions/sio-export.md) |
| Interpolation | 3 | `vop` 3 | [Interpolation](families/interpolation.md) | [Index](../instructions/interpolation.md) |

The seven indexes are disjoint and their entries sum to 768: every mnemonic
appears exactly once, in alphabetical order. A family is a documentation
grouping, not an encoding property; one format serves several families and one
family draws on several formats.

## Boundary rows

Four rows are the only rows of their families that use the `shared-memory`
format. The other 48 rows of that format serve the memory and atomic families:

| Row | Family | Encoded operands | Mechanism |
|-----|--------|------------------|-----------|
| `v_bperm.sm.b32` | Vector ALU | `VK8`, `VJ8`, `VD8`, `PJ2` | Byte selection formed through the workgroup shared-memory path. |
| `v_perm.sm.b32` | Vector ALU | `VK8`, `VJ8`, `VD8`, `PJ2` | Permutation through workgroup shared memory. |
| `copy.sm.from.global` | Control and ordering | `PJ2` | Block copy into workgroup shared memory. |
| `copy.sm.to.global` | Control and ordering | `PJ2` | Block copy out to global memory. |

The two permutes keep a vector-ALU page; the shared-memory path they use is
described in [Memory and image](families/memory.md). The two copies name no
address and no size: the extent, the addresses and the completion point come
from the launch, and `PJ2` is their only operand field. Their pages sit with
[Control and ordering](families/control.md). None of the four is listed under
the memory family.

## Open questions

- The fixed and opcode masks overlap in every row: 808 of the 1536 words carry
  a bit in both. Whether such a bit holds the value the base word shows or
  belongs to the opcode field is UNRESOLVED, so a decoder MUST NOT reject an
  encoding because that bit differs from the base word.
- 57 declared fields in 56 rows are printed as inactive, 40 of them the
  `M.bl11` field of a flat atomics row. Whether those bits are decoded at all
  is UNRESOLVED, and a decoder MUST NOT read the declared field as an encoded
  operand.
