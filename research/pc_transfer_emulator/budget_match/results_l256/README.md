# L256 matched photon budget comparison

Gadi run at commit `b70792acd5ead0abdaa6f5755f3a38a511cac677`.
The implementation SHA-256 reported by Gadi was
`65649ceada66d05f3bdfa210e777c2686e7f08864b9c5f5ff1df6b7f999d382a`.
Three initial conditions (107031, 107097, 107137) each cover 48 coevals
from redshift 20 to 3 in a 256 cMpc box with a 128³ ionization grid.

| Archived file | Records | Provenance |
| --- | ---: | --- |
| budget_audit.csv | 720 | Gadi export supplied as 粘贴的文本 (1)(20261206-170549).txt |
| per_epoch.csv | 288 | Gadi export supplied as 粘贴的文本 (2)(20261206-170617).txt |
| primary_power.csv | 120 | Gadi export supplied as 粘贴的文本 (3)(20261206-170625).txt |
| matched_power.csv | 1,920 | Gadi export supplied as matched_power.csv |
| by_redshift.csv | 96 | Reconstructed from per_epoch.csv, averaging the three paired differences at each redshift and arm |
| summary.json | 1 | Reconstructed from the four source CSV files, with code identity transcribed from the supplied Gadi summary |

The four supplied CSV files retain their uploaded bytes. Verify the checkout
with `sha256sum -c SHA256SUMS` in this directory. Raw simulation cubes and
per-coeval score receipts reside in the original Gadi campaign directory.

The matched arm scales POP2_ION separately for each source slope, seed and
redshift to match the flat-slope cumulative photon supply. Field differences
are rising (+0.5) minus falling (−0.5). ES ionized atoms per emitted photon
uses the density-weighted ionized fraction. The PC inventory includes photons
absorbed, escaped from the finite transport domain and unresolved. The spectrum
uses the real-space field B = xHI × (1 + δ). Ratios at fixed volume-weighted
neutral fraction use powers interpolated separately in each model's history.

Archive verification reproduced every seed-level difference from budget_audit.csv
and every primary-shell threshold count and extremum from matched_power.csv.
The reconstructed maximum relative budget mismatch (1.19319618e−7), maximum
relative source L1 mismatch (1.72474316e−7), maximum absolute PC relative
ledger (5.11054396e−16) and 120 interpolated crossings agree with the Gadi summary.
