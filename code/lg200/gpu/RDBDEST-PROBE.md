# rdbdest probe — the RD8 destination

Two open questions about the byte `RD8` names in different rows, answered by one
compute submission:

1. **Does the alu-carry class honour an arbitrary base?**  `v_add.u32` and
   friends write their carry/borrow bitmap into the scalar-file register `RD8`
   names.  The established carrier stages it in `s6`; the compiler in
   `src/mesa-v2-lco` puts it in a mask register (`v3, p8 = v_add.i32 …`).  If the
   hardware honoured only one fixed place, that compiler output would read a
   stale bitmap.
2. **What does a vector compare leave in an ordinary scalar destination?**  A
   mask-register destination is the predicate form.  An ordinary scalar
   destination is documented by sixteen-lane sources as the fixed word
   `0x0000ffff` / `0`, "not one bit per lane"; the carry word measured at 32
   lanes is per-lane, so the sixteen-lane claim may be an artifact of the
   reference width.

## Arms

`./build/lgpu-gpu rdbdest [arm] [--dry-run]`, 32-lane compute group
(`LGPU_CS_GROUP=32,1,1`).  Every arm installs its own `p0`, writes `0xdeadbeef`
into the destination word so "did not write" is distinguishable from "wrote
zero", runs one instruction, then stores the destination word and `p0`.

| arm | instruction | decided by |
|---|---|---|
| `add-s10` | `v_add.u32 p0, v10, v8, v12, s10` | bitmap `0xfffffffe` (a=0xffffffff, b=lane) ⇒ an arbitrary ordinary scalar is honoured |
| `add-p1` | same with the mask register `p1` | bitmap ⇒ a mask base is honoured (what LCO emits) |
| `add-s6-ctl` | same with `s6` | the established control; must be `0xfffffffe` |
| `cmp-eq0-s5` | `v_cmp.eq.u32 p0, s5, s4(=0), v0` | `0x00000001` ⇒ per-lane bitmap; `0x0000ffff` ⇒ the fixed word |
| `cmp-eq31-s5` | `s4 = 31` | `0x80000000` vs `0x0000ffff`: the two hypotheses differ in bit 31 |
| `cmp-eq31-p1` | `s4 = 31`, mask destination, then `s_mov.b32 s9, p1` | the predicate form's bitmap, as a control for the compare itself |
| `cmp-lt16-s5` | `v_cmp.lt.u32`, `s4 = 16` | direction check: measured `0xfffe0000`, i.e. the first source is compared against the second (`16 < lane`) |
| `cmp-eq31-half` | `s4 = 31`, `p0 = 0x0000ffff` | `0` ⇒ the compare's result is intersected with `p0`; `0x80000000` ⇒ not |

## Reading the table

    LGPU_CS_GROUP=32,1,1 timeout 120 ./build/lgpu-gpu rdbdest | tee build/rdbdest-$(date +%Y%m%dT%H%M%S).log
    python3 rdbdest_verdict.py build/rdbdest-*.log

`rdbdest_verdict.py` prints the candidate each row is consistent with.  The
answer to question 1 is settled by `add-s10` and `add-p1` against
`add-s6-ctl`; question 2 by the four `cmp-*` rows, with `cmp-eq31-p1` as the
control and `cmp-eq31-half` separating a gated result from an ungated one.

## Discipline

One submission per run, one process, `timeout 120`, `dmesg` tail captured before
and after.  A fault, a wedge report or an unexpected status stops the session and
the exact arm is recorded; the case is not retried.  The probe touches no flat
atomic (two earlier flat-atomic probes faulted the GPU).