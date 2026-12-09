// v_subbrev_u32 -- Lane i writes the low 32 bits of `b - a - c` to the vector destination. Its output bit is one when b is less than the mathematical sum a + c. The input c is bit i of s6 before writeback. In a fully active 32-lane LG200 CPIPE group with `p0, v8, v4, v5, s6` and zero modifiers, s6 receives all 32 output bits in lane order. Lane 31 uses bit 31. The adjacent s7 retains its value.
//
// [HW-observed] LG200 CPIPE, p0 = 0xffffffff, RD8 = s6, zero modifiers.
// Each lane i reads bit i of s6 as its borrow-in before writeback.
// Bit i of the new s6 holds lane i's borrow-out, including lanes 16..31.
// s7 retains its sentinel.
// With partial p0 on the same v8,v4,v5 tuple, excluded lanes retain v8
// and write zero to their s6 bits.
//
// This reference body models the older 16-lane case vectors. Each lane
// stores to one shared cell, giving the OR of their vector results.
// dst[1] holds the scalar mask for those sixteen lanes.

u32 bin = src[2] & 0xffffu;
u32 r = src[1] - src[0];
dst[0] = (bin == 0u)      ? r
       : (bin == 0xffffu) ? r - 1u
       : (r | (r - 1u));

u32 borrow = 0u;
for (u32 lane = 0u; lane < 16u; ++lane) {
  u64 sub = (u64)src[0] + ((bin >> lane) & 1u);
  borrow |= (u32)((u64)src[1] < sub) << lane;
}
dst[1] = borrow;
