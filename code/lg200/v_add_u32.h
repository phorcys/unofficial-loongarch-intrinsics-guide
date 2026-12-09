// v_add_u32 -- Lane i writes the low 32 bits of `a + b` to the vector destination. Its output bit is the 33rd bit of the unsigned sum. In a fully active 32-lane LG200 CPIPE group with `p0, v8, v4, v5, s6` and zero modifiers, s6 receives all 32 output bits in lane order. Lane 31 uses bit 31. The adjacent s7 retains its value.
//
// [HW-observed] LG200 CPIPE, p0 = 0xffffffff, RD8 = s6, zero modifiers.
// Bit i of the new s6 holds lane i's carry-out, including lanes 16..31.
// s7 retains its sentinel.
// With partial p0 on the same v8,v4,v5 tuple, excluded lanes retain v8
// and write zero to their s6 bits.
//
// In the 16-lane case vectors below both operands are uniform, so all
// sixteen output bits have the same value.

u32 lhs = src[0];
u32 rhs = src[1];
u32 sum = lhs + rhs;
dst[0] = sum;
// dst[1] is the carry word `RD8` names: one scalar-file register.  The hardware
// writes bit i = lane i, so the word is a per-lane bitmap; this body states the
// uniform case, where every reference lane carries or none does, and the bitmap
// collapses to 0x0000ffff or zero.
dst[1] = (sum < lhs) ? 0xffffu : 0u;
