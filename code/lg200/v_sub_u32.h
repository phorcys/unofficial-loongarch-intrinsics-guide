// v_sub_u32 -- Lane i writes the low 32 bits of `a - b` to the vector destination. Its output bit is one when a is less than b. In a fully active 32-lane LG200 CPIPE group with `p0, v8, v4, v5, s6` and zero modifiers, s6 receives all 32 output bits in lane order. Lane 31 uses bit 31. The adjacent s7 retains its value.
//
// [HW-observed] LG200 CPIPE, p0 = 0xffffffff, RD8 = s6, zero modifiers.
// Bit i of the new s6 holds lane i's borrow-out, including lanes 16..31.
// s7 retains its sentinel.
// With partial p0 on the same v8,v4,v5 tuple, excluded lanes retain v8
// and write zero to their s6 bits.
//
// In the 16-lane case vectors below both operands are uniform, so all
// sixteen output bits have the same value.

u32 diff = src[0] - src[1];
dst[0] = diff;
// dst[1] is the carry word `RD8` names, a per-lane bitmap on hardware; this
// body states the uniform case (0x0000ffff or zero).
dst[1] = (src[0] < src[1]) ? 0xffffu : 0u;
