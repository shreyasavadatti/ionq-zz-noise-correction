# ZZ-gate learning experiment on IonQ Forte (qpu.forte-1)

This experiment was run on 17 November 2026 with `python3 zzchar.py submit --backend qpu.forte-1`
and `python3 zzchar.py collect`, using 20 circuits at 500 shots each with debiasing off. The
k = 0 circuits were shared between the two angles. The machine-readable result is
`zz_channel_forte1_2026-11-17.json`.

## Measured signals

| Family | θ (turns) | k = 0 | k = 16 | k = 64 |
|---|---|---|---|---|
| ZZ | 0.2 | 1.0000 | 0.9320 | 0.7840 |
| ZZ | 0.1 | 1.0000 | 0.9200 | 0.8560 |
| XX | 0.2 | 0.9920 | 0.9400 | 0.8080 |
| XX | 0.1 | 0.9920 | 0.8840 | 0.8560 |
| XI | 0.2 | 0.9920 | 0.2840 | -0.0280 |
| XI | 0.1 | 0.9920 | -0.5680 | -0.5800 |
| YI | 0.2 | -0.0560 | 0.8280 | -0.6760 |
| YI | 0.1 | -0.0560 | -0.7800 | -0.6720 |

## Learned parameters

| θ (turns) | p_d | p_z | p_zz | coherent shift (turns) | shift / θ | total incoherent error |
|---|---|---|---|---|---|---|
| 0.1 | 0.00257 | -0.00003 | -0.00046 | +0.00385 | +3.9% | 0.0020 |
| 0.2 | 0.00367 | -0.00017 | 0.00122 | -0.00083 | -0.4% | 0.0045 |

## What the data show

The incoherent error is small and grows with the gate angle: about 0.20% per gate at θ = 0.1
and 0.45% at θ = 0.2, so the error divided by the angle is nearly constant (a spread of 1.11).
This differs from IonQ's simulator, whose `forte-1` noise model gave about 1.2% per gate at
both angles. The dephasing rates are consistent with zero, and the incoherent error is
described by the depolarizing term.

The gate has a clear coherent angle error at θ = 0.1. The phase of ⟨X⟩ + i⟨Y⟩ on the first
ion advances by about 18° more than ideal after 16 gates and about 85° more after 64 gates,
which gives an over-rotation of roughly 0.0035 to 0.0039 turns per gate, or about 4% of the
requested angle. At θ = 0.2 the shift is small and negative. The same phase would appear if
the gate added a single-ion z rotation instead, but such a rotation would also make ⟨XX⟩ on
|++⟩ oscillate. ⟨XX⟩ after 64 gates (0.856) equals ⟨ZZ⟩ (0.856), which rules this out at the
level of about 0.001 turns per gate, so the shift is an error in the ZZ angle itself.

Readout error on the two ions was too small to measure at this shot count: all 500 shots of
the k = 0 ZZ circuit, and of an earlier one-circuit test (job
01a1e9ea-8a40-7157-9728-bb961f99e352), returned 00.

These parameters describe the ion pair used by this two-qubit job on the day of the run.

## Job identifiers

| Circuit | Job ID |
|---|---|
| ZZ_k0 | 01a1ea19-f732-75a5-b41c-da84989156b5 |
| ZZ_t0.1_k16 | 01a1ea19-f841-7411-a3fb-715a7eafd3f5 |
| ZZ_t0.1_k64 | 01a1ea19-f957-7664-bfdb-05f8a14dca80 |
| XX_k0 | 01a1ea19-fa99-7052-944b-56625015b6e8 |
| XX_t0.1_k16 | 01a1ea19-fbba-70ab-ab3b-c3a0da7b6c08 |
| XX_t0.1_k64 | 01a1ea19-fd07-7290-adce-230d5865ab54 |
| XI_k0 | 01a1ea19-fe0f-7149-b1c3-c8098c4f4722 |
| XI_t0.1_k16 | 01a1ea19-ff85-7166-a9ec-bb5f465cc3bc |
| XI_t0.1_k64 | 01a1ea1a-008f-76b4-95e8-d520d0134f08 |
| YI_k0 | 01a1ea1a-01c8-7715-9be2-08bc5daa91ae |
| YI_t0.1_k16 | 01a1ea1a-0372-7275-83c3-cc8f8a264ea5 |
| YI_t0.1_k64 | 01a1ea1a-0476-7470-ae22-9fa340423fd9 |
| ZZ_t0.2_k16 | 01a1ea1a-0577-7574-9dc3-2d8b3fa8f9cf |
| ZZ_t0.2_k64 | 01a1ea1a-0698-77f3-a21f-5b97ca01535a |
| XX_t0.2_k16 | 01a1ea1a-07ec-703c-9a54-1f1c18c4302b |
| XX_t0.2_k64 | 01a1ea1a-0a5d-7501-bd0d-23e74bc59c15 |
| XI_t0.2_k16 | 01a1ea1a-0b63-73f8-ae16-dfec4b258200 |
| XI_t0.2_k64 | 01a1ea1a-0c80-77de-973d-caddf0880c97 |
| YI_t0.2_k16 | 01a1ea1a-0d96-71cc-9d9f-21aaed2e78b8 |
| YI_t0.2_k64 | 01a1ea1a-0eb5-716b-83a3-c117424bc62f |
