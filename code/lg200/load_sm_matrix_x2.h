// load_sm_matrix_x2 -- Loads two consecutive 32-bit matrix planes from the launch-persistent workspace into a two-register tuple.
//
// The CPU oracle takes the fetched plane data as input. The CPIPE address and
// destination checks for this width are recorded in the memory family chapter.

u64 r = ((u64)src[0] | ((u64)src[0+1] << 32));
dst[0] = (u32)(r & 0xffffffffu);
dst[1] = (u32)(r >> 32);
