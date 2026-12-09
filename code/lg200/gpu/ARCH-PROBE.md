# ARCH-PROBE: the five questions the compiler design depended on

`./build/lgpu-gpu arch` runs twenty arms on the compute pipe and records four
header words per arm plus, for the nine value-shape arms, the destination of one
vector register per lane. It exists to settle the questions the LCO v3
architecture document (`lco_arch_v3_design.md` §5.4) listed as design
dependencies: P-1, P-2, P-3, P-5; the entry contents of the mask file; and what
a mask register reads as when a vector row names it as data.

**Run one arm per submission** (`arch N`), not the whole set: an arm's header
cells and a later arm's cells are far enough apart, but the mask register file
is shared state (see the last section), so a dispatch that writes `p1`..`p3`
changes what the next dispatch reads there. Every number below is from an
`arch N` run, and the whole-set form is kept only for listings.

```sh
LGPU_CS_GROUP=32,1,1 LGPU_DRM_API=v2 ./build/lgpu-gpu arch
LGPU_CS_GROUP=24,1,1 LGPU_DRM_API=v2 ./build/lgpu-gpu arch 0   # entry-mask control
LGPU_CS_GROUP=32,1,1 ./build/lgpu-gpu arch --dry-run            # listing, no device
./run_arch.sh                                                   # both, with dmesg fences
```

## Arms

| # | arm | what runs |
|---:|---|---|
| 0 | `entry-masks` | `p0..p3` read through `s_mov.b32 s8..s11, pN` before anything writes a mask |
| 1 | `and-p2` | `s_and.b32 p2, p0, p1` with `p0=0xf0f0f0f0`, `p1=0x0ff00ff0` |
| 2 | `andn2-p2` | `s_andn2.b32 p2, p0, p1` |
| 3 | `or-p2` | `s_or.b32 p2, p0, p1` |
| 4 | `xor-p2` | `s_xor.b32 p2, p0, p1` |
| 5 | `cmp-gate-hi` | `@p1 v_cmp.lt.u32 p2, 8, v0` under `p1=0xffff0000` |
| 6 | `cmp-gate-lo` | the same under `p1=0x0000ffff` |
| 7 | `cmp-gate-s5` | the same as 5 with the ordinary scalar `s5` as destination (ballot form) |
| 8 | `keep-add` | `v10 = 0xdeadbeef`, then `@p1 v_add.u32 v10, v10, v0` under `p1=0x0000ffff` |
| 9 | `keep-mov` | `v10 = 0xdeadbeef`, then `@p1 v_mov.b32 v10, 0` |
| 10 | `keep-load` | `v10 = 0xdeadbeef`, then `@p1 load.v.flat.b32 v10` from cells holding `0x5a5a5a5a` |
| 11 | `sel-p1` | `v_select.b32 v10, v8, v12, p1` with `v8 = lane`, `v12 = 0x100 + lane`, `p1=0x0000ffff` |
| 12 | `sel-s12` | the same with the condition staged into `s12` first |
| 13 | `cmp-mask-src` | `v_cmp.eq.u32 p2, p1, zero` with `p1=0x0000ffff` |
| 14 | `add-mask-src` | `v_add.u32 v10, p1, zero`: a mask in a vector **data** position |
| 15 | `mov-mask-src` | `v_mov.b32 v10, p1` |
| 16 | `mov-scalar-ctl` | control: `v_mov.b32 v10, s16` with `s16 = 0x11111111` |
| 17 | `mov-mask-p2` | `v_mov.b32 v10, p2` with a second mask value, `0xdeadbeef` |
| 18 | `mask-write` | writes `p1..p3 = 0xaaaaaaaa/0xbbbbbbbb/0xcccccccc` and exits |
| 19 | `mask-write2` | writes `p1 = 0x12345678` and exits (second constant set) |

`8 < lane` is true for lanes 9..31, i.e. `0xfffffe00`, so arms 5 and 6 separate
"the written mask is intersected with the gate" from "the compare runs on every
lane". The preloaded sentinel (`0xdeadbeef` in the register, `0x5a5a5a5a` in the
memory cells) is what separates "the lane kept its value" from "the lane read
zero".

## Measured (LG200 CPIPE, 32 lanes, 2026-11-28)

```
arm            w0          w1          w2          w3
entry-masks    0xffffffff  0x0000ffff  0x0000fe00  0xcccccccc   (p0..p3; w1..w3 are leftovers, see below)
and-p2         0x00f000f0  0xf0f0f0f0  0x0ff00ff0  0x00000000   (w0=p2 w1=p0 w2=p1)
andn2-p2       0xf000f000  0xf0f0f0f0  0x0ff00ff0  0x00000000
or-p2          0xfff0fff0  0xf0f0f0f0  0x0ff00ff0  0x00000000
xor-p2         0xff00ff00  0xf0f0f0f0  0x0ff00ff0  0x00000000
cmp-gate-hi    0xffff0000  0xffff0000  0x00000000  0x00000000   (w0=p2 w1=p1 after)
cmp-gate-lo    0x0000fe00  0x0000ffff  0x00000000  0x00000000
cmp-gate-s5    0xffff0000  0x00000000  0x00000000  0x00000000   (w0=s5)
keep-add       lanes 0..15 = 0xdeadbeef+lane, lanes 16..31 = 0xdeadbeef
keep-mov       lanes 0..15 = 0x00000000,        lanes 16..31 = 0xdeadbeef
keep-load      lanes 0..15 = 0x5a5a5a5a,        lanes 16..31 = 0xdeadbeef
sel-p1         lanes 0..15 = 0x0..0xf,          lanes 16..31 = 0x110..0x11f
sel-s12        identical to sel-p1
cmp-mask-src   w0 = 0x00000000  (an empty mask: 0x0000ffff is not zero on any lane)
add-mask-src   all 32 lanes = 0x0000ffff
mov-mask-src   all 32 lanes = 0x0000ffff
mov-scalar-ctl all 32 lanes = 0x11111111
mov-mask-p2    all 32 lanes = 0xdeadbeef
mask-write     w0..w2 = 0xaaaaaaaa 0xbbbbbbbb 0xcccccccc  (the values it stored)
mask-write2    w0 = 0x12345678
# signal=0x0000000000000001
```

`p0` is the launch mask at three widths: 32 lanes `0xffffffff`, 24 lanes
`0x00ffffff`, 16 lanes `0x0000ffff`. `p1`..`p3` are **not** initialised: the
first measurement read `0xffffffff`, `0x3`, `0x9`, and later dispatches read
back the constants an earlier dispatch had written there (`0xaaaaaaaa`, ...),
with the immediately preceding dispatch's value returned in 12 of 12 trials.
An allocator must treat all four as written-before-read.

## What the five answers are

1. **Scalar logic does bitwise algebra on the mask file, in place, in one
   instruction.** `s_and.b32 p2, p0, p1` = `0x00f000f0`; `s_andn2.b32 d, a, b` is
   `a & ~b` (`0xf000f000`, not the reversed `0x0f000f00`); `s_or`/`s_xor` agree.
   Both sources are unchanged afterwards.
2. **A gated vector compare writes `gate & cond` already intersected**, for a
   mask-register destination and for an ordinary-scalar (ballot) destination
   alike, and it does not modify the gate. So a divergent region's `then` mask
   costs nothing beyond the compare itself; `else` costs one `s_andn2.b32`
   (`p3 = p0 & ~p2` works because `p2` already carries the parent mask).
3. **A gated write leaves the lanes it excludes holding their previous value**
   -- measured for a vector ALU write, for `v_mov.b32` with an inline zero and
   for a gated flat load. The earlier reading that a gated vector write *clears*
   them (that a gated move "writes zero") is refuted: the zeros belonged to the
   lanes the instruction did select. Consequence: a merge may be a predicated
   update in place, or one write per arm whose masks union to the parent mask;
   `v_select.b32` is the form to use when neither arm's value already sits in
   the destination.
4. **`v_select.b32`'s condition operand may name a mask register directly**
   (`GA11` is a general source selector): the per-lane result is identical to
   staging the same word into an ordinary scalar, so no copy is needed.
5. **Only `p0` is the launch mask; `p1`..`p3` are uninitialised and a dispatch's
   writes to them outlive it.** `p0` tracked the launch at 32/24/16 lanes
   (`0xffffffff`, `0x00ffffff`, `0x0000ffff`). `p1`..`p3` read as `0xffffffff`,
   `0x3`, `0x9` on the first run and as whatever an earlier dispatch had written
   on later ones: a dispatch that set `p1 = 0xaaaaaaaa` was followed by reads of
   `0xaaaaaaaa` in 12 of 12 trials, and one that set `0x12345678` left that word
   readable too. So (a) a mask other than `p0` must be written before it is read,
   (b) materialising `p1` as a parent mask would wrongly include inactive lanes,
   and (c) nothing may assume a mask register starts zeroed -- in particular an
   allocator must not treat `p1`..`p3` as free.
6. **A mask register read as vector data supplies its whole word to every lane.**
   With `p1 = 0x0000ffff`, `v_mov.b32 v10, p1` and `v_add.u32 v10, p1, zero` both
   wrote `0x0000ffff` into all 32 lanes, and `v_cmp.eq.u32 p2, p1, zero` wrote
   the empty mask (the word is non-zero on every lane). A control arm moving
   `0x11111111` from an ordinary scalar wrote that word to every lane, and a
   second mask value (`p2 = 0xdeadbeef`) did the same, so this is the operand
   class and not the value. A per-lane read would have given `0/1` per lane and
   a `0xffff0000` compare result.

## Side effect on the codec

The arms first had to spell mask operands as the probe-only raw selector
because the codec's general-source fields (`GJ8`, `GA11`) accepted scalar,
vector, zero and SCC but not the mask class. Since the hardware takes them
there (arms 1-4, 11), the fields now accept `0x7c..0x7f` (encode `0x7c + n`,
disassemble as `pN`), so `s_and.b32 p2, p0, p1` and `v_select.b32 ..., p1`
assemble directly. The named form reproduces the raw form's results bit for
bit.

## Health and two probe bugs this cost

Every submission completed with `signal=0x1`, `dmesg` unchanged before and after
in the batches checked, no fault, no reset, no timeout. Nothing here touches flat
atomics, which stay quarantined. One batch did print
`retaining tables/VMID after failed retirement (-16)` from the driver; it is a
teardown message, the following submissions still ran clean, and it is recorded
here rather than treated as clean.

Two of this probe's own bugs are worth keeping, because both looked like hardware
findings:

- **Cell stride.** With `0x100` between arms the last four cells fell outside the
  0x1000-byte readback, and the arms read back as zeros -- indistinguishable
  from "the instruction did not run". The stride is `0xc0` now (a lane record is
  `0x10 + 4*32 = 0x90`), so all twenty fit in `0xe80`.
- **Missing waits.** A flat store reads its data register and its address pair,
  and a vector move that consumes a just-written scalar needs a drain; with
  neither, an arm's store could retire after the next arm had overwritten the
  register, so cell N reported arm N+1's operand. `arch_store` now ends every
  store with a `check k vm vs sm` and arm 0 stores each mask immediately after
  reading it.
