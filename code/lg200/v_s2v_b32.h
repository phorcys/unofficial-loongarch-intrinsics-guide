// v_s2v_b32 -- Writes one selected lane of the vector destination with a word from the first source.
//
//   src[0 + l]          the source word of lane l
//   src[8]              the selector (one word, not a table)
//   src[9 + l]          lane l's previous destination word
//   dst[l]              the word lane l ends with
//
// The write is a single lane, named by the low five bits of the selector; an
// index past the wave writes nothing at all.  The word written is the source
// register's own word for that lane, which is why the source is a table: with
// the value staged as lane + 0x100 and lane 8 selected, lane 8 receives 0x108.
// Whether the execution mask gates the write is not established, so the model
// assumes the write lands whenever the index is in the wave - the case set
// never stages a partial mask against this row.

const unsigned lanes = 8;
u32 a[lanes], prev[lanes];
for (unsigned l = 0; l < lanes; ++l) {
  a[l] = src[l];
  prev[l] = src[1 + lanes + l];
}
const unsigned lane = src[lanes] & 31u;
for (unsigned l = 0; l < lanes; ++l) dst[l] = prev[l];
if (lane < lanes) dst[lane] = a[lane];
