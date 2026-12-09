// v_subrev_u32 -- Lane i writes the low 32 bits of `b - a` to the vector destination. Its output bit is one when b is less than a. In a fully active 32-lane LG200 CPIPE group with `p0, v8, v4, v5, s6` and zero modifiers, s6 receives all 32 output bits in lane order. Lane 31 uses bit 31. The adjacent s7 retains its value.
//
// [HW-observed] LG200 CPIPE, p0 = 0xffffffff, RD8 = s6, zero modifiers.
// Bit i of the new s6 holds lane i's borrow-out, including lanes 16..31.
// s7 retains its sentinel.
// With partial p0 on the same v8,v4,v5 tuple, excluded lanes retain v8
// and write zero to their s6 bits.
//
// The existing case-vector interface requests only the vector result.

dst[0] = src[1] - src[0];
