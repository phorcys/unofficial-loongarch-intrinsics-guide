// load_v_buff_b32 -- Reads a 32-bit bit pattern from a descriptor-addressed buffer into one vector register.
//
// buff-carrier load: the descriptor/address formation is part of the buffer contract; the CPU model passes the loaded words through (wider tuples by their leading words).
//
// Address formation [HW 2026-12-01, memory-matrix carrier]: the effective byte address is the
// descriptor base plus `UO12`, and nothing else contributes - `M.idxen1` and the
// `VQ8` register do not enter it, `M.offen1` does not gate `UO12`, and the
// descriptor's byte size bounds nothing.  The read is byte-granular: an unaligned
// address returns the four bytes that begin there, so the row imposes no alignment
// requirement of its own.
//
// [HW 2026-12-02, Vulkan CPIPE] With HI=0x29bc5000, scalar zero and
// UO12=0, each lane adds its VQ8 byte offset to the descriptor base.

dst[0] = src[0];
