# Verification Corpus

Every machine row carries three things: a reference body that states what the row
does, a CPU oracle that computes the same result independently, and case vectors
that name an input and the result it must produce. This chapter states what that
corpus covers, because a vector set is only as good as the classes it stages.

## Coverage

A row is asked for a set of boundary classes derived from its own type: signed
zeros, the two infinities, both quiet and signalling NaN, the largest finite
magnitude, denormals, the integer extremes and the carry, borrow and wrap points.
A class counts as covered only when a vector stages it in a column the row's model
actually reads; an address or selector column is held inside its window, because a
boundary value there would test the window rather than the instruction.

| Measure | Value |
|---|---|
| machine rows | 768 |
| rows whose boundaries are expressible as an input value | 738 |
| rows carrying every required boundary class | **723** |
| rows still with gaps | **0** |
| rows with no result to compare | 15 |
| rows that need a launch shape rather than a case | 30 |
| rows the boundary grid is built for | 305 |
| vectors | **88,138** |
| generated vectors | 83,416 |
| hand-written cases | 4,722 |

The 15 rows without a result are the barrier, check, copy, exit, flag, nop, prefix,
return and trap forms: their oracle takes no inputs and returns none, so there is
nothing for a vector to assert. The 30 launch-shape rows read state the launch
supplies - the execution environment, the SIO channel file, the interpolator
coefficient window, the matrix file - and need a launch, not a datum.

## What the corpus does not ask

Three gaps in the question itself, stated here so that a zero above is not read as
more than it is.

The class space holds input literals only: it has no "tie at the rounding
boundary" and no "result a flush takes to zero". A row can therefore never be
reported missing either.

The judgement is per row, not per operand position. For a tagged row the audit
unions the inputs of the whole row, so a pair of rows that differ only in the order
of their operands counts as covered once.

The audit does not know which side of an instruction the float sits on, so a
conversion whose float is the RESULT is asked for float input classes.

## Evidence

A vector that has been compared against the oracle on both pipes is a measurement.
A vector the runner could not stage is recorded as an observation: the value the
hardware produced is kept, but no independent comparison backs it. The two are
counted separately, and an observation never fails.

The count is per row **and per pipe**, because the two launch environments are two
claims about the same row rather than two attempts at one: the graphics packet and
the compute dispatch stage different state, so a row the compute path grades is not
a reading merely because the graphics path cannot stage what it reads. The tally
therefore asks how many rows are compared on both pipes, on one pipe only, and on
neither.

Two ways of counting have been wrong here and are worth naming. A batch summary
used to report every case that did not fail as a pass, which is every case of an
observation-only program, so the compute matrix said a row passed all its vectors
when nothing had been compared; a pass now means a comparison. And the tally above
used to read the graphics matrix alone, which could not see the rows only the
compute pipe grades. Both were the same mistake in different places: a number that
described how much had been run rather than how much had been checked.

## Unresolved clauses

The verification notes cover **494** of the 768 rows with at least one UNRESOLVED clause, in **419**
distinct sentences and 673 occurrences in total. 276 of those rows name the limit
of the available evidence for every open clause.

## RD8 per-lane readback on CPIPE

A 32-lane workgroup ran 336 unsigned arithmetic cases with
`p0 = 0xffffffff` and RD8 selecting s6. Each lane wrote its vector result,
the two scalar words s6 and s7, and p0 to its own 16-byte slot. Single-bit
inputs distinguish bits 0–15 from bits 16–31, and separately generated
carry and borrow outputs distinguish scalar writeback from an unchanged seed.
The independent integer check covers the eight guard words and the input
buffer as well as the output. The captures from that campaign are not kept in
this repository.
The instruction forms are listed in [Conditions and masks](../isa/families/vector.md#conditions-and-masks).

## Masked wave and adjacent branch readback

On LG200 CPIPE, 96 arithmetic submissions exercised the six
RD8 forms above with eight p0 masks and two incoming s6 seeds. Sixteen LDS
submissions initialized one word per lane, overwrote it under p0, restored
the launch mask and read back the most recent enabled store for each lane.
Thirty-six branch submissions put a condition writer directly before cb or
czb, or separated them with a nop. Each branch skipped one marker move.
Every submission had its own process and output slot per lane. The buffer
pairs, complete instruction streams, device identity and independent offline
checker were captured in the round-4 campaign; they are not kept in this
repository.
