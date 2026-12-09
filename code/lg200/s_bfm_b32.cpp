// s_bfm_b32 -- CPU oracle and case vectors.
#include "ops/oracle_macros.hpp"

LG200_ORACLE_BEGIN(s_bfm_b32, 2)
#include "s_bfm_b32.h"
LG200_ORACLE_END(1)

LG200_CASE_BEGIN(s_bfm_b32)
CASE(shift, 0xf, 0x4, 0x7fff0)
CASE(top, 0xf, 0x1c, 0xf0000000)
CASE(width-at-word, 0x20, 0x0, 0x0)
CASE(offset-at-word, 0x4, 0x20, 0xf)
LG200_CASE_END
