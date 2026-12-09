// v_byteperm_b32 -- CPU oracle and case vectors.
#include "ops/oracle_macros.hpp"

LG200_ORACLE_BEGIN(v_byteperm_b32, 3)
#include "v_byteperm_b32.h"
LG200_ORACLE_END(1)

LG200_CASE_BEGIN(v_byteperm_b32)
CASE(identity, 0x11223344, 0x55667788, 0x3020100, 0x11223344)
CASE(reversed, 0x11223344, 0x55667788, 0x7060504, 0x55667788)
CASE(zero-fill, 0x11223344, 0x55667788, 0x8090a0b, 0x0)
CASE(mixed, 0x11223344, 0x55667788, 0x6040a01, 0x66880033)
CASE(index-seven, 0x11223344, 0x55667788, 0x7070707, 0x55555555)
CASE(index-eight, 0x11223344, 0x55667788, 0x8080808, 0x0)
CASE(index-twelve, 0x11223344, 0x55667788, 0xc0c0c0c, 0x0)
CASE(index-thirteen, 0x11223344, 0x55667788, 0xd0d0d0d, 0xffffffff)
CASE(boundary-twelve-thirteen, 0x11223344, 0x55667788, 0xd0c0b0a, 0xff000000)
LG200_CASE_END
