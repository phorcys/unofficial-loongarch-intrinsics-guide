// v_select_b32 -- Selects one of two 32-bit lane values under a per-lane condition: `d = c ? A : b`. The vector destination is `VD8`, the two values are `GJ11` and `GK11`, and the condition is `GA11` - a general source selector, so it names an ordinary scalar register (the canonical form stages it in `s0`) or a lane-mask register.
//
// A is src[0], b is src[1], and c is src[2] - the GA11 operand, a general
// source selector, so it names either an ordinary scalar register (the
// canonical form stages it in s0) or a lane-mask register.  The condition is
// read per lane: bit <lane> set takes A, clear takes b.
//
// [HW-observed] LG200 CPIPE, 32 lanes, p0 = 0xffffffff: the condition may be a
// lane-mask register, and the result is per-lane identical to the same word
// staged in an ordinary scalar.  With p1 = 0x0000ffff, v8 = lane and
// v12 = 0x100 + lane, both forms gave lanes 0..15 = 0x0..0xf and lanes 16..31 =
// 0x110..0x11f.
//
dst[0] = select_b32(src[0], src[1], src[2]);
