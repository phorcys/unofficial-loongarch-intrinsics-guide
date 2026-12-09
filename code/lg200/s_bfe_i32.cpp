// s_bfe_i32 -- CPU oracle and case vectors.
#include "ops/oracle_macros.hpp"

LG200_ORACLE_BEGIN(s_bfe_i32, 3)
#include "s_bfe_i32.h"
LG200_ORACLE_END(1)

LG200_CASE_BEGIN(s_bfe_i32)
CASE(basic, 0xff, 0x4, 0x4, 0xffffffff)
CASE(neg, 0xffffffff, 0x0, 0x8, 0xffffffff)
CASE(offset-past-word, 0x80000080, 0x20, 0x8, 0xffffff80)
CASE(field-top-bit, 0x8, 0x3, 0x1, 0xffffffff)
CASE(width-at-word, 0x80000001, 0x0, 0x20, 0x0)
CASE(sign-fill-past-word, 0x80000000, 0x1c, 0x8, 0xfffffff8)
LG200_CASE_END
