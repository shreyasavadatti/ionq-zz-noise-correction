# ZZ-gate learning experiment on IonQ's cloud simulator

This experiment was run on 15 November 2026 with `python3 zzchar.py submit` and
`python3 zzchar.py collect`. It used the `simulator` backend with the `forte-1` noise model and
the native gate set, with 32 circuits at 500 shots each.

## Measured signals

Each value is the measured expectation of the family's observable after `k` ZZ(θ) gates.

| Family | θ (turns) | k = 0 | k = 4 | k = 16 | k = 64 |
|---|---|---|---|---|---|
| ZZ | 0.2 | 1.0000 | 0.9040 | 0.8280 | 0.4480 |
| ZZ | 0.1 | 1.0000 | 0.9120 | 0.8120 | 0.4440 |
| XX | 0.2 | 1.0000 | 0.9080 | 0.7680 | 0.4280 |
| XX | 0.1 | 1.0000 | 0.9360 | 0.8600 | 0.4200 |
| XI | 0.2 | 1.0000 | 0.2120 | 0.2680 | -0.0240 |
| XI | 0.1 | 1.0000 | -0.7600 | -0.5840 | -0.3920 |
| YI | 0.2 | -0.0320 | -0.9520 | 0.7720 | -0.3360 |
| YI | 0.1 | 0.0400 | 0.5760 | -0.4640 | 0.2000 |

## Learned parameters

| θ (turns) | p_d | p_z | p_zz | shift (turns) | readout |
|---|---|---|---|---|---|
| 0.2 | 0.01196 | 0.00047 | 0.00118 | -0.00087 | 0.0000 |
| 0.1 | 0.01239 | -0.00033 | 0.00045 | +0.00037 | 0.0000 |

The dephasing rates and the coherent shift are consistent with zero at this shot count
(compare the precision in `learner_check.txt`), so the learner attributes the simulator's
error to depolarizing noise. The total error per gate changes by a factor of 1.16 between
the two angles, against 1.73 for error divided by angle, so in the simulator the error is
constant per gate. The machine-readable version is `zz_channel_ionq_simulator.json`.

## Job identifiers

| Circuit | Job ID |
|---|---|
| ZZ_t0.1_k0 | 01a1e0fb-8bdc-71a6-93d9-76e64ff42a7d |
| ZZ_t0.1_k4 | 01a1e0fb-8cbf-7641-b31d-8bb2d00470b0 |
| ZZ_t0.1_k16 | 01a1e0fb-8ddc-7201-bdcc-ea3eba8203b7 |
| ZZ_t0.1_k64 | 01a1e0fb-8eb9-755c-bac1-501f56d793ba |
| XX_t0.1_k0 | 01a1e0fb-8fb2-7311-9cb8-afb91528d11a |
| XX_t0.1_k4 | 01a1e0fb-908a-71f1-86ce-3dcb7b4f3829 |
| XX_t0.1_k16 | 01a1e0fb-9182-75a3-ad56-6f47ff8159d5 |
| XX_t0.1_k64 | 01a1e0fb-9298-7786-b85e-aebbab003923 |
| XI_t0.1_k0 | 01a1e0fb-93e7-726f-aa71-c2c851118f58 |
| XI_t0.1_k4 | 01a1e0fb-94e6-73f9-824e-72f4b47feb6c |
| XI_t0.1_k16 | 01a1e0fb-95cb-7119-b110-db932db1d63a |
| XI_t0.1_k64 | 01a1e0fb-96a4-7530-8536-883028cce108 |
| YI_t0.1_k0 | 01a1e0fb-97d3-729d-8cc7-ded808bb8eae |
| YI_t0.1_k4 | 01a1e0fb-989b-778c-a5ca-357e59432dfc |
| YI_t0.1_k16 | 01a1e0fb-9973-75a6-b1d6-66f10ac220fe |
| YI_t0.1_k64 | 01a1e0fb-9a41-70a9-8c44-7816dc7a5689 |
| ZZ_t0.2_k0 | 01a1e0fb-9b06-72fe-ba18-d8a55db4c7e6 |
| ZZ_t0.2_k4 | 01a1e0fb-9be8-7166-806f-1d0a259a9b85 |
| ZZ_t0.2_k16 | 01a1e0fb-9cde-752c-af37-42782c276e3c |
| ZZ_t0.2_k64 | 01a1e0fb-9db7-7543-822a-798cd6e10e6a |
| XX_t0.2_k0 | 01a1e0fb-9eab-7387-83cf-6817d44f92b8 |
| XX_t0.2_k4 | 01a1e0fb-9f93-7721-96c4-3b52dfc5c059 |
| XX_t0.2_k16 | 01a1e0fb-a06c-74d7-ad2d-415dca5d7b33 |
| XX_t0.2_k64 | 01a1e0fb-a13c-7132-b509-c5eb6abbfee3 |
| XI_t0.2_k0 | 01a1e0fb-a224-7131-8333-9ddc979926a5 |
| XI_t0.2_k4 | 01a1e0fb-a2f9-71ca-9f74-7f2afe741057 |
| XI_t0.2_k16 | 01a1e0fb-a3d0-73dd-82bd-5600cbc57133 |
| XI_t0.2_k64 | 01a1e0fb-a4f4-74e2-a1eb-b358a8d54278 |
| YI_t0.2_k0 | 01a1e0fb-a5bf-77ea-baea-ec2ffdbe1047 |
| YI_t0.2_k4 | 01a1e0fb-a714-75dd-9239-736732caf9e5 |
| YI_t0.2_k16 | 01a1e0fb-a87c-765a-8910-dd66b4d96247 |
| YI_t0.2_k64 | 01a1e0fb-a990-7122-8de3-7fa874592dd2 |

## Hardware access test

A single circuit (`ZZ_t0.1_k0`) submitted to `qpu.forte-1` on the same day as job
`01a1e104-4eca-76a7-8423-f826b96a772a` was rejected with `QuotaExhaustedError`, because the
project's spending limit was set to zero. No credits were used.
