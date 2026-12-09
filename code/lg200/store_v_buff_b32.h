// store_v_buff_b32 -- Writes 32 bits of one vector register to a descriptor-addressed buffer location.
//
// buff-carrier store: the descriptor/address formation is part of the buffer contract; the CPU model passes the stored words through (wider tuples by their leading words).
//
// Address formation [HW 2026-12-01, memory-matrix carrier]: the descriptor base plus `UO12`,
// with the address rounded down to four bytes before the write; the descriptor's
// byte size bounds nothing and the per-lane index does not enter it.  Lanes that
// write one address leave the bitwise OR of their data in it, not one lane's value.
//
// [HW 2026-12-02, Vulkan CPIPE] With HI=0x29d45000, scalar zero and
// UO12=0, each lane adds its VQ8 byte offset to the descriptor base.

dst[0] = src[0];
