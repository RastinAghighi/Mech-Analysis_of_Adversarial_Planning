# Day 5E accounting policy

`day5e-reasoning-counter-v1` applies to new live observations from attempt 25
of `live-c14cf5cd5663d8a1` after verification of the Day 5E.6 receipt.
It leaves the scientific manifest and reward function unchanged.

Only an otherwise intact completed response whose sole anomaly is
`reasoning_exceeds_completion` qualifies. Verify HTTP 200, frozen route and
model, a unique nonblank completion ID, final content, normal stop, bounded
positive integer prompt and completion counts, their exact total, and coverage
by the reservation. Require the reported cost to equal the calculation at
the frozen rates and any reported upstream components to agree. A discount
without matching frozen pricing still requires review for this exception.
Other integrity failures and ambiguous dispatches continue to block progress.

Keep the raw counter and anomaly, mark the accounting policy, charge the
full reservation, and exclude the unreliable counter from reasoning statistics.
Record excluded attempt IDs in the stage report. Evaluate the answer normally
under both extraction policies, including failures and formatting errors.

Attempt 19 is separately adjudicated in the second receipt. Its historical
row retains the review flag. Derived reports use the preserved strict answer
and include a sensitivity analysis with attempt 19 unresolved. Attempts 13
and 15 stay unresolved. Preserve both receipts and retired markers. Supply
the independently approved latest receipt SHA-256 with `--receipt-pin`.
