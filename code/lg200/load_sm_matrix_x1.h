// load_sm_matrix_x1 -- Loads one 32-bit matrix plane from the launch-persistent matrix workspace into a vector register.
//
// The CPU oracle takes the fetched plane data as input. The CPIPE address and
// destination checks for this width are recorded in the memory family chapter.

dst[0] = src[0];
