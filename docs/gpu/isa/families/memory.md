# Memory and Image Family

The memory and image family moves data between memory and the register files, and
between the lanes of one workgroup. It has five address shapes: a buffer
descriptor, a flat address, an image descriptor, a shared-memory offset and a
scalar record. This chapter gives the fields that carry them, the extension rules
of the narrow forms, and what the encoding leaves open. The rows are in the
[memory index](../../instructions/memory-image.md); atomics are in the
[atomic family](atomic.md).

A per-lane row carries its execution mask in `PJ2` at `INST_HI[17:16]`, which
selects one of the four per-wave mask registers `p0`..`p3`; it is not an SGPR
number. A lane whose bit is clear performs no access. On the vector flat load the
excluded destination lanes keep their previous value: a `load.v.flat.b32` under
`p1 = 0x0000ffff` left lanes 16..31 at the preloaded `0xdeadbeef` while lanes
0..15 received `0x5a5a5a5a`. That is the suppression reading of a
gated load, not a clear (see [Gating](../execution.md#gating)). For the
buffer, image, sampler and shared-memory forms no such measurement exists and the
same question stays UNRESOLVED. The scalar loads carry no mask operand: they are
uniform across the wave.

## Address shapes

| Shape | Address source | Rows |
|-------|----------------|------|
| Vector buffer | Four-SGPR buffer descriptor, per-lane byte index, 12-bit constant offset | `load.v.buff.*`, `store.v.buff.*` |
| Flat | Absolute 64-bit address in an even-aligned VGPR pair | `load.v.flat.*`, `store.v.flat.*` |
| Image | Eight-SGPR image descriptor, four-SGPR sampler, coordinate window | `load.v.tex*`, `store.v.tex*`, `samp*`, `gather*`, `getlod`, `getresinfo` |
| Shared memory | 32-bit byte offset in one VGPR, inside the window the launch declares | `load.sm.*`, `store.sm.*` |
| Scalar | Two- or four-SGPR record plus a 20-bit constant offset | `load.s.*` |

Only the vector file is indexed per lane, and no row here writes an image into the
scalar file. A group is named by its base register, so the base MUST keep the
tuple inside its file: 102 scalar registers `s0`..`s101`, 256 vector registers per
lane.

## Buffer addressing

The table gives the effective addresses for these compute-pipe cases.

```text
address = descriptor base
        + UO12                      (always, whatever M.offen1 says)
        + the scalar in RK8 / RA8   (8-bit forms only)
        + the lane id               (8-bit forms only)
```

| Field | Bits | Role |
|-------|------|------|
| `RK8` / `RA8` | `INST_LO[7:0]` | Zero source, or a byte offset on the 8-bit forms |
| `RJ8x4` / `RK8x4` | `INST_LO[15:8]` | Buffer descriptor; a load names it in `RJ8`, a store in `RK8` |
| `VQ8` | `INST_LO[23:16]` | Per-lane byte index |
| `VD8` / `VJ8` | `INST_LO[31:24]` | Destination on a load, data on a store |
| `UO12` | `INST_HI[11:0]` | Constant byte offset, 0..4095 |
| `M.offen1`, `M.idxen1` | `INST_HI[13:12]` | Address modifiers interpreted for the specific form |
| `M.bl11`, `M.bl21` | `INST_HI[15:14]` | Behaviour controls; `M.bl11` MUST be set, `M.bl21` is set on the stream-out store and its effect is UNRESOLVED |
| `PJ2` | `INST_HI[17:16]` | Execution-mask register |

The descriptor supplies the base at `[47:0]` and the byte size at `[95:64]`. The
byte size is not enforced by the wide forms: reads and writes at offsets past it
land where the address points, with the size field at zero or at any other value.
An effective address need not be naturally aligned for a load: a 32-bit read at
base+1, +2 or +3 returns the four bytes that begin there, little-endian - not the
aligned word and not a split pair - and a 64-bit read behaves the same. A store
rounds the address down to its own width first, so a 32-bit store at base+1 writes
the aligned word that contains base, and a 16-bit store at base+3 writes the
aligned halfword that contains it.
[Buffer descriptor](../../shaders/descriptors.md#buffer-descriptor) lists the rest.

The zero source is encoded as the selector `0x66` in a scalar or a vector slot. A
load names its descriptor in `RJ8x4` and the zero source in `RK8`; a store swaps
the two slots. With `M.bl11` clear the word is encodable but does not perform the
access.

In the memory matrix, changing the enables preserved the constant-offset
address. The fixture sets the index VGPR to zero when `idxen=0`, and stages
lane times step when `idxen=1`. The 8-bit forms use the scalar slot and lane
id as described below.

On Vulkan CPIPE, `load.v.buff.b32` (HI/LO `29bc5000/04031066`) and
`store.v.buff.b32` (`29d45000/03051066`) both use the per-lane byte offset
in `VQ8`. These forms set HI[27], offen and bl1, clear idxen and bl2, and
use scalar zero and UO12=0. In a 64-invocation workgroup, lane i read index
word i and stored its payload at the word named by that index. Changing only
the index table moved every payload to its new location. The individual
effects of HI[27], the modifiers and the descriptor configuration across
the two carriers are UNRESOLVED.

Several lanes of one store writing one location leave the bitwise OR of their data
in it rather than one lane's value, which is what a writer must not rely on when
two lanes can compute one address.

## Sub-word access

| Row | Index field | Result |
|-----|-------------|--------|
| `load.v.buff.u8`, `_i8` | None named | `0x80` becomes `0x00000080`, or `0xffffff80` when signed |
| `load.v.buff.u16`, `_i16` | `VQ8` | `0xbeef` becomes `0x0000beef`, or `0xffffbeef` when signed |
| `store.v.buff.b8` | `RA8` | The low eight bits of the source |
| `store.v.buff.b16` | `VQ8` | The low sixteen bits of the source |

The 8-bit load names no index register at all, so how a lane's byte offset reaches
it is UNRESOLVED; the 8-bit store puts its byte offset in `RA8`, the slot the wider
stores use for the zero source, and that pair's meaning is UNRESOLVED. Buffer
halfwords are little-endian with respect to the two register bytes: the byte at the
effective address is the low byte. A byte access has no alignment requirement, and
neither does a halfword one: a halfword read at an odd address returns the two
bytes that begin there, little-endian and zero-extended, with no rounding to the
two-byte boundary. The extension is exact for every value of the
source width, so a producer that needs another numeric domain scales after the
load.

## Flat addressing

The address is the per-lane 64-bit vector pair plus the wave-uniform scalar base
pair (`RK8x2` on a load or atomic, `RA8x2` on a store). `0x66` selects the zero
source and prints as `zero`; that makes the base zero, so the vector pair is the
absolute per-lane address and the access has no descriptor. A non-zero pair is
the private-segment base the hardware adds to the vector address; `0x00` names
`s0:s1`, not "no base". A producer that does not use the base MUST encode `0x66`
or a pair whose value is zero, not leave the field zero. A flat store names its
data in `VJ8`, its address pair in `VK8x2`, and its scalar base in `RA8x2`. On
the flat rows the two modifiers sit at
`INST_LO[31:30]`, not at `INST_HI[15:14]` as elsewhere.

The pair is the per-lane address, so the lanes do step: four lanes whose pairs hold
base+lane\*4 read four consecutive words, and the same holds for a store or an
atomic.  A load is byte-granular - a read at an odd address returns the bytes that
begin there, and an 8- or 16-bit element is extended as its mnemonic names - while a
store rounds the address down to its own width first, except the byte store.  Lanes
that write one location leave the bitwise OR of their data in it, and lanes that
reach one atomic address serialise in lane order, each returning what the previous
lane left.

UNRESOLVED: the word order of the pair and its lane mapping, whether an unmapped
address returns zeros, drops the access or faults, whether the scalar-base addition
carries at bit 63, and how the base interacts with the scratch aperture; page and
cache-line splitting was not measured either.

## Image addressing

The image descriptor is eight SGPRs in `RK8x8` at `INST_LO[15:8]`, the sampler four
SGPRs in `RA8x4` at `INST_LO[7:0]`, the coordinate window `VJ8x8` at
`INST_LO[23:16]`, and the result the four-register tuple `VD8x4` at
`INST_LO[31:24]`, whose base MUST be four-register aligned.

The window is an upper bound, not a count. Each variant consumes a prefix fixed by
the image type: `u` for 1D, `u` and `v` for 2D, three components for 3D and cube,
and an appended integer layer for an array. A sampler form adds the four-register
sampler and widens the window to hold bias, offset, compare and gradients, from
three slots up to ten.

For a linear image (tiling zero) the address is the base plus the element stride times
`y`*pitch + `x`: the stride follows the data format - one byte for R8, two for R16,
four for R32 and sixteen for R32G32B32A32 - and the pitch counts elements, so row 1 of
a pitch-16 R32 image starts 64 bytes in. Neither the width nor the height bounds the
access: a coordinate past either reads whatever the memory holds, so a fetch outside
the image's own bytes returns the neighbouring memory rather than a clamped edge texel
or a fault, and zero when that memory is zero.

The channel mask compacts: the selected components land consecutively from the
destination base, so a mask of two writes the `Y` component into the first
destination register and leaves the others untouched, and a zero mask writes nothing.
The conversions are the buffer ones - UINT and SINT return the integer, UNORM the
element over the format maximum as a float, SNORM a float clamped at -1, FLOAT the
bits unchanged. A level form reads level zero for a zero `lod` and returns zero when
the level lies outside the descriptor's single level.

A tiling index of zero (or eight) addresses linearly. Indices 1 and 9 keep `x` linear
inside a four-element group but place each group sixteen elements apart, and 2-7 and
10-15 store the surface in four-by-two-element tiles: inside a tile `x` contributes
`4*((x&3)>>1) + (x&1)` and `y` contributes `2*(y&1)`, each four-column group is
sixteen elements apart and each two-row group eight. Whether the upper bits of the
field select anything else is UNRESOLVED.

`M.dmask4` at `INST_HI[3:0]` selects which result components are written; a zero
mask writes nothing, and the gather forms require a non-zero mask. `M.un1` at
`INST_HI[10]` reads coordinates in texels instead of `[0,1)`. The effects of
`M.na1` at `INST_HI[9]` and `M.rsz1` at `INST_HI[11]` are UNRESOLVED. The level
form borrows `INST_HI[11]` for the ninth bit of its descriptor selector (`RK9x8`),
so it has no `M.rsz1` and no result-size control.

An image store names its descriptor in `RA8x8`, its coordinates in `VK8x8` and its
data in `VJ8x4`, and reads no sampler. `getresinfo` reads the descriptor alone;
which component reports the width, the height, the depth or the level count is
UNRESOLVED. A gather reads the 2x2 block around the coordinate, growing toward
decreasing `v`, and writes four 32-bit components at an implicit level; a lane
outside the image reads the neighbouring memory rather than the edge texel (see
above), which is zero when that memory is zero. Its offset forms take one
packed value whose `x` and `y` are signed six-bit fields, so a constant offset lies
in [-32, 31].

The fields these rows consume are the base at `[39:0]`, the width and height at
`[77:64]` and `[91:78]`, the base and last level at `[111:108]` and `[115:112]`, and
the base and last array at `[172:160]` and `[185:173]`
([Image descriptor](../../graphics/texture.md#image-descriptor)).

## Format conversion

A width-only load extends and does not interpret: the buffer `_u8`, `_i8`, `_u16`
and `_i16` rows are the only narrow loads whose extension is established, and a
byte is never read as a floating-point element. A formatted load (`*_fmtdesc_*`)
takes its format from the buffer descriptor — `Data Format` at `[114:111]`,
`Number Format` at `[110:108]`, destination selects at `[107:96]` — and its
`_c1`..`_c4` suffix is the number of components. An instruction-formatted load
(`*_fmtinst_*`) carries no format in the instruction word: the format is the
variant's own opcode. A packed image load (`load.v.tex.pck`, `_mip_pck` and the `_sgn` forms) returns each
stored component as an integer rather than applying the number format: `_pck`
zero-extends it and `_pck_sgn` sign-extends it, so the byte `0x80` that a plain load
returns as `-1.0` under SNORM comes back as `0x00000080` and `0xFFFFFF80`. A format
with several components converts component by component, and `M.dmask4` selects the
destination components.

On the buffer side the element width follows the descriptor's data format - R8 reads
one byte at the effective address, R16 a halfword, R32 a word - and the returned
component is the destination select: with the four selects zero the row returns zero
for any staged data, and a select naming a component the format does not carry
returns zero as well.  The instruction-formatted rows carry their format in the
opcode instead, and no descriptor setting reached them.

The image descriptor's format fields are wider than the buffer descriptor's: `Data
Format` is six bits at `[57:52]`, `Number Format` four at `[61:58]`. Which
conversion a format pair selects, whether a destination word is a float or an
integer, the mapping of a normalized component, and whether an out-of-range
conversion saturates or wraps are UNRESOLVED. A `_sgn` form keeps the sign of an
integer or signed-normalized component.

## Shared memory

The workgroup's shared memory is a segment the launch declares, not a descriptor. A
row carries a 32-bit byte offset in one VGPR and no base register; because the
offset is in bytes, a dword index is multiplied by four before use. The window is a
launch field
([Memory system](../../architecture/memory-system.md#segment-apertures)).

| Row group | Opcode `INST_HI[26:18]` | Address | Data |
|-----------|-------------------------|---------|------|
| `load.sm.u8`, `_i8`, `_u16`, `_i16`, `_b32`, `_b64` | `0x020`..`0x025` | `VJ8` | `VD8`, one or two registers |
| `store.sm.b8`, `_b16`, `_b32`, `_b64` | `0x028`..`0x02b` | `VK8` | `VJ8`, one or two registers |
| `load.sm.interp` | `0x030` | `RJ8` scalar base, plus `UO8` | `VD8` |
| `load.sm.matrix.x1`, `_x2`, `_x4` | `0x031`..`0x033` | `VJ8` | `VD8`, one to four registers |
| `load.sm.swizzle.b64` | `0x037` | `VJ8` | `VD8` pair |
| `store.sm.swizzle.b64` | `0x03a` | `VK8` | `VJ8` pair |

The load and store rows swap their two register fields: a load takes the address in
`VJ8` and writes `VD8`, a store takes the data in `VJ8` and the address in `VK8`.
The address stays a single register in every form, including the 64-bit ones, so
only the data operand grows.

A 16-bit field `X0_16` sits at `INST_HI[15:0]` on the load and store rows. No
operand names it, no established behaviour depends on it, and its effect is
UNRESOLVED; a producer SHOULD encode zero. Unlike the buffer forms, the shared
forms take a per-lane address: four lanes whose offset registers hold lane\*4 read
or write four consecutive words, and their stores are byte-granular too - a
halfword store at an odd address writes there, where the buffer store rounds down
to the aligned halfword. The narrow rows extend as the buffer
rows do, so `load.sm.u8` returns `0x00000080` for a stored `0x80` and `load.sm.i8`
returns `0xffffff80`. The byte order inside a halfword is UNRESOLVED, as are an odd
halfword address, an address outside the window, and whether a read of the last
byte differs from one past it. Two lanes that store to one element have no defined
order, so a reader that must see another lane's store needs a workgroup barrier
([Barriers](control.md#barriers)).

`load.sm.matrix.x1` reads one word per lane from the launch-persistent matrix file,
at

```text
word = base + (lane & 3) + s * (lane >> 2)
```

where `s` is the row pitch in words: lane `n` receives element `n` of a four-column
matrix, and the mapping follows the pitch rather than each lane's own address, so a
constant added to every lane shifts the whole result. In a 32-lane CPIPE launch with
`VJ8[lane] = 4*lane` bytes and 64 initialized LDS words, component `c` of
the x2 and x4 tuples read word `(lane & 3) + (lane >> 2) + 8*c`.
The destination started at v12. The registers following the tuple through
v19 kept their guard values in every lane. With x1, varying the byte
stride between 0, 4 and 16 changed the row pitch to 0, 1 and 4 words.
Arbitrary per-lane offsets and reads outside the initialized LDS region
remain UNRESOLVED.

`load.sm.swizzle.b64` and `store.sm.swizzle.b64` move eight bytes per lane through a
permutation, with no offset field. Which side, the address or the data, is
permuted, and the mapping itself, are UNRESOLVED, and the mapping is not established
to be its own inverse; both sides of a hand-off MUST use the same form, so a plain
`load.sm.b64` of a location written through the swizzle store cannot be relied on
to return the stored value.

`load.sm.interp` reads one 32-bit coefficient. Its base is a scalar register, uniform
across the wave, and `UO8` at `INST_HI[7:0]` selects a slot whose unit is
UNRESOLVED; an offset past the workspace is also UNRESOLVED
([interpolation](interpolation.md)).

## Scalar memory

The scalar forms read memory into the scalar file; the family has no scalar store.
Two record shapes exist: a four-SGPR buffer descriptor, or a two-SGPR absolute
address pair. A 20-bit unsigned offset is added to the record.

| Field | Bits | Role |
|-------|------|------|
| `RJ8x4` / `RJ8x2` | `INST_LO[7:0]` | Buffer descriptor, four SGPRs, or the absolute address pair, two |
| `UO20` | `INST_LO[27:8]` | Constant offset, 0..0xfffff |
| `X0_1` | `INST_LO[30]` | Single parameter bit; effect UNRESOLVED |
| `GK8` | `INST_HI[7:0]` | Architectural zero source |
| `RD8` | `INST_HI[15:8]` | Destination tuple, one to sixteen scalar registers |

The result lands in consecutive scalar registers, lowest first, and the `_w1` to
`_w16` suffix is the number of 32-bit words. `UO20` counts bytes and the address is
rounded down to four bytes: an offset of 1 or 2 reads the word that contains it and
6 reads the next word, where the vector buffer forms are byte-granular. The buffer
form's byte size is not enforced either. Whether the buffer form consults the
record's format fields is UNRESOLVED, as is the base a sixteen-register tuple needs,
because alignment is stated for four- and eight-register tuples only.

## Atomics

An atomic reads a location, computes and writes back, using the address shapes of
this chapter: a shared-memory atomic takes the same 32-bit byte offset in the same
window, a buffer atomic the four-SGPR descriptor with its per-lane offset source and
constant, a flat atomic the absolute pair with its scalar pair, and an image
atomic the image descriptor with a coordinate window. The operation list, the
two-destination contract, the counter forms and the ordering rules are in the
[atomic family](atomic.md).

On the compute pipe a buffer atomic follows the plain load and store of this
chapter rather than a path of its own: the address is the descriptor base plus
`UO12`, rounded down to the element width; the byte size is not enforced; the
per-lane index operand does not enter the address; and lanes that reach one
address are serialised in lane order, each returning what the previous lane left.
Four lanes adding 1 to one word left it at old+4 and returned old, old+1, old+2 and
old+3; four lanes adding 1, 2, 3 and 4 left it at old+10 with the same staircase.
The `inc` and `dec` counter forms take their bound in the data register: an incoming
0 wraps the first update to zero, and an incoming 0x20 lets four lanes walk 0, 1, 2
and 3.

Two facts cross the boundary. A shared-memory atomic addresses the same segment as
`load.sm.*`, so a workgroup that mixes them MUST order them with a barrier. The CPIPE matrix uses separate registers for the address, input data and
returned word. For `atomic.sm.add.u32` (HI/LO `20080000/0a1c0008`),
VJ8=v28 holds byte offset 0x10, VK8=v8 the addend and VD8=v10 the old word.
For `atomic.sm.cmpswap.eq.u32` (`20040000/0a1c0908`), VJ8=v28 again holds
the byte offset, VA8=v8 holds the comparison word, VK8=v9 the replacement
and VD8=v10 receives the old word. The comparison-match and comparison-miss
cases check both the returned words and the final shared cell. The matrix
also places the byte offset in VJ8 for the 32-bit shared sub, and, or, xor,
unsigned min/max, swap, inc and dec rows.

## Open questions

- Masking: whether a gated-off lane's destination keeps its previous value or is
  cleared, on the buffer, image, sampler and shared-memory forms; the vector flat
  load was measured to keep it.
- Buffer: which contribution the two enables gate; the effect of `M.bl21`; the index
  of the 8-bit load; `RA8` on the 8-bit store; an odd halfword address; an access
  outside the byte size.
- Flat: the word order and lane mapping of the address pair; alignment, splitting and
  unmapped behaviour; the extension of the narrow rows.
- Image: the effects of `M.na1` and `M.rsz1`; which component `getresinfo` reports
  each field in; the level a sampler-less fetch reads.
- Shared memory: `X0_16`; the byte order inside a halfword; an address outside the
  window; matrix reads with arbitrary per-lane offsets; the swizzle mapping and whether it is its own inverse; the unit of the
  interpolation slot.
- Scalar: whether `UO20` counts bytes or elements; `X0_1`; whether the buffer form
  reads the record's format; the base a sixteen-register tuple needs.
- Atomics: the address and data roles on shared variants outside the matrix rows above.
