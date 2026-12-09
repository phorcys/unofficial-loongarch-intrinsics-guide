// v_bfi_b32 -- CPU oracle and case vectors.
#include "ops/oracle_macros.hpp"

LG200_ORACLE_BEGIN(v_bfi_b32, 3)
#include "v_bfi_b32.h"
LG200_ORACLE_END(1)

LG200_CASE_BEGIN(v_bfi_b32)
CASE(mask, 0x0, 0xf, 0xf0, 0xf0)
CASE(insert, 0xf, 0xf0, 0xf0, 0xf0)
CASE(select-bits, 0x00ff00ff, 0xdeadbeef, 0xcafebabe, 0xcaadbaef)
CASE(all-mask, 0xffffffff, 0x12345678, 0x9abcdef0, 0x12345678)
CASE(no-mask, 0x0, 0x12345678, 0x9abcdef0, 0x9abcdef0)
CASE(mask-region, 0x0f0f0f0f, 0xffffffff, 0x0, 0x0f0f0f0f)
LG200_CASE_END
