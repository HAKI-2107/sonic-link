# sonic-link

A pure-software **Acoustic Air-Gap Modem** built in Python that transmits framed, error-corrected data strictly over speakers and microphones using **4-FSK modulation**, **linear chirp preamble synchronization**, and **Reed-Solomon Forward Error Correction (FEC)**.

## Signal Pipeline

```text
[Payload] ──▶ [Framing + CRC-32] ──▶ [RS(255,239) FEC] ──▶ [4-FSK Modulator + Chirp Preamble] ──▶ [Speaker / Channel]
                                                                                                           │
[Decoded] ◀── [CRC-32 Verification] ◀── [RS Error Repair] ◀── [FFT Energy Demod + Chirp Sync] ◀────────────┘
