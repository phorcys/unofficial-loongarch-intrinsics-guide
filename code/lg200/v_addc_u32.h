// v_addc_u32 -- Lane i writes the low 32 bits of `a + b + c` to the vector destination. Its output bit is the 33rd bit of the unsigned sum. The input c is bit i of s6 before writeback. In a fully active 32-lane LG200 CPIPE group with `p0, v8, v4, v5, s6` and zero modifiers, s6 receives all 32 output bits in lane order. Lane 31 uses bit 31. The adjacent s7 retains its value.
//
// [HW-observed] LG200 CPIPE, p0 = 0xffffffff, RD8 = s6, zero modifiers.
// Each lane i reads bit i of s6 as its carry-in before writeback.
// Bit i of the new s6 holds lane i's carry-out, including lanes 16..31.
// s7 retains its sentinel.
// With partial p0 on the same v8,v4,v5 tuple, excluded lanes retain v8
// and write zero to their s6 bits.
//
// This reference body models the older 16-lane case vectors. Each lane
// stores to one shared cell, giving the OR of their vector results.
// dst[1] holds the scalar mask for those sixteen lanes.

// src[2] is the carry word (one scalar-file register).  This body reads the
// sixteen reference lanes; the hardware reads bit i for every lane of the wave.
u32 cin = src[2] & 0xffffu;
u32 s = src[0] + src[1];
// One cell per case and every lane stores to it, so this word is the OR over the
// sixteen lanes: s when no lane carries, s + 1 when all do, s | (s + 1) when
// only some do.  It is not the per-lane result.
dst[0] = (cin == 0u)      ? s
       : (cin == 0xffffu) ? s + 1u
       : (s | (s + 1u));

u32 carry = 0u;
for (u32 lane = 0u; lane < 16u; ++lane) {
  u64 wide = (u64)src[0] + src[1] + ((cin >> lane) & 1u);
  carry |= (u32)(wide >> 32) << lane;
}
dst[1] = carry;
