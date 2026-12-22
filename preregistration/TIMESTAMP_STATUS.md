# OpenTimestamps Proof Status (`preregistration/`)

All 19 historical `PREREGISTRATION_v1*.md` files are preserved **byte-for-byte** so their OpenTimestamps (`.ots`) file commitments remain cryptographically valid (`19/19` commitment match).

- **Bitcoin-anchored proofs (10/19):** `PREREGISTRATION_v1.md.ots`, `AMENDMENT_01`–`06`, `AMENDMENT_08`–`10`.
- **Pending calendar attestations (9/19 — upgrade required before citing final on-chain time):** `AMENDMENT_07`, `AMENDMENT_11`, `AMENDMENT_11_NOTE`, `AMENDMENT_11_NOTE2`, `AMENDMENT_11_NOTE4`, `AMENDMENT_12`, `AMENDMENT_12_NOTE`, `AMENDMENTS_11_12_NOTE3`, `AMENDMENT_13`.

To upgrade pending proofs once the `opentimestamps-client` (`ots`) tool is installed:

```bash
ots upgrade preregistration/*.ots
ots verify preregistration/PREREGISTRATION_v1_AMENDMENT_13.md.ots
```
