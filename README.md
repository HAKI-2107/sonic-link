# sonic-link

[![Live App](https://shields.io?style=for-the-badge&logo=streamlit&logoColor=white)](https://sonic-link.streamlit.app/)

**Live Web Transceiver:** [https://sonic-link.streamlit.app/](https://sonic-link.streamlit.app/)

[![Live App](https://shields.io)](https://streamlit.app)

**Live Web Transceiver:** [https://streamlit.app](https://streamlit.app)

> **Pure-software Long-Range Acoustic Air-Gap Modem & Mobile Web Transceiver.**  
> Transmit framed, error-corrected data strictly across air using ordinary laptop speakers, microphones, and smartphone browsers—zero RF hardware, zero cables, zero Bluetooth/Wi-Fi data link required.

[![Repository](https://img.shields.io/badge/GitHub-HAKI--2107%2Fsonic--link-181717?logo=github)](https://github.com/HAKI-2107/sonic-link)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Modulation](https://img.shields.io/badge/PHY-Wideband%204--FSK-238636)](https://github.com/HAKI-2107/sonic-link/blob/main/src/dsp.py)
[![FEC](https://img.shields.io/badge/FEC-Reed--Solomon%20RS(24)-1f6feb)](https://github.com/HAKI-2107/sonic-link/blob/main/src/protocol.py)

---

## Project Links & Modules

| Component | Source File | Responsibility |
| :--- | :--- | :--- |
| **Repository Home** | [HAKI-2107/sonic-link](https://github.com/HAKI-2107/sonic-link) | Main project repository, issues, and documentation |
| **Data Link Protocol** | [`src/protocol.py`](https://github.com/HAKI-2107/sonic-link/blob/main/src/protocol.py) | Binary framing (`0xAA55`), `CRC-32` integrity checks, and `RS(24)` Forward Error Correction |
| **Acoustic DSP Engine** | [`src/dsp.py`](https://github.com/HAKI-2107/sonic-link/blob/main/src/dsp.py) | 4th-order Butterworth bandpass filter (`750–2500 Hz`), `400 ms` LFM chirp sync, and guard-trimmed 4-FSK mod/demod |
| **CLI Telemetry Interface** | [`src/cli.py`](https://github.com/HAKI-2107/sonic-link/blob/main/src/cli.py) | Rich terminal dashboard for `loopback` AWGN simulation, speaker `tx`, and microphone `rx` |
| **Mobile Web Bridge** | [`src/mobile_bridge.py`](https://github.com/HAKI-2107/sonic-link/blob/main/src/mobile_bridge.py) | Zero-dependency local HTTP + Web Audio API transceiver for smartphone browsers |
| **Build & Dependencies** | [`Makefile`](https://github.com/HAKI-2107/sonic-link/blob/main/Makefile) · [`requirements.txt`](https://github.com/HAKI-2107/sonic-link/blob/main/requirements.txt) | Automated setup, loopback benchmarks, and core libraries (`numpy`, `scipy`, `sounddevice`, `reedsolo`, `rich`) |

---

## Overview

`sonic-link` implements a complete **Physical (PHY)** and **Data Link (DLL)** digital communications stack in Python. Instead of electromagnetic RF waves, it modulates binary frames onto audible acoustic carriers (`900 Hz – 2250 Hz`), locks onto incoming transmissions using a swept **Linear Frequency-Modulated (LFM) chirp**, strips room rumble with a **4th-order Butterworth bandpass filter**, and repairs echo-induced symbol errors using **Reed-Solomon Forward Error Correction (`RS(24)`)**.

Whether benchmarking on a single machine via simulated Additive White Gaussian Noise (`loopback`), beaming messages between two Linux/Windows terminals (`tx` / `rx`), or bridging a laptop to a smartphone over a local browser interface (`mobile_bridge`), `sonic-link` turns any standard speaker-and-microphone pair into a resilient air-gapped data link.

---

## End-to-End Signal Processing Pipeline

```text
TRANSMITTER (TX)
┌──────────────┐    ┌───────────────────────────┐    ┌────────────────────────┐    ┌──────────────────────────┐
│ UTF-8 / Raw  │───▶│ Frame Encapsulation       │───▶│ Reed-Solomon Encoder   │───▶│ 4-FSK Baseband Modulator │
│ Payload      │    │ [0xAA55 | LEN | DATA | CRC]│    │ (+24 Parity Symbols)   │    │ + 400ms LFM Sync Chirp   │
└──────────────┘    └───────────────────────────┘    └────────────────────────┘    └──────────────────────────┘
                                                                                                │
                                                                                   Acoustic Air-Gap Channel
                                                                                   (Multipath Echo + Room Noise)
                                                                                                │
RECEIVER (RX)                                                                                   ▼
┌──────────────┐    ┌───────────────────────────┐    ┌────────────────────────┐    ┌──────────────────────────┐
│ Verified     │◀───│ Reed-Solomon Decoder &    │◀───│ FFT Energy Demodulator │◀───│ 4th-Order Butterworth    │
│ Message      │    │ CRC-32 Integrity Check    │    │ (20% Guard-Trimmed)    │    │ Bandpass (750–2500 Hz)   │
└──────────────┘    └───────────────────────────┘    └────────────────────────┘    └──────────────────────────┘
```

---

## Physical & Link Layer Specifications

| Parameter | Specification | Engineering Rationale |
| :--- | :--- | :--- |
| **Sampling Rate ($F_s$)** | `44,100 Hz` (16-bit PCM / Float32) | Native support across Linux ALSA/PulseAudio, Windows WASAPI, and mobile Web Audio API. |
| **Modulation Scheme** | **Wideband 4-FSK** (2 bits/symbol) | Non-coherent FFT energy detection avoids carrier phase drift caused by oscillator clock skew between devices. |
| **Carrier Tone Bank** | `900`, `1350`, `1800`, `2250 Hz` | `450 Hz` orthogonal spacing centered in the peak frequency response of laptop/phone micro-speakers. |
| **Symbol Integration** | `100 ms` (`10 baud` / `20 bps` raw) | Long symbol duration boosts processing gain (`+3 dB` over 50 ms) and resists indoor acoustic reverberation. |
| **Multipath Guard Trim** | Middle `60%` (`60 ms` active window) | Discards the first `20 ms` and last `20 ms` of every symbol to eliminate inter-symbol interference (ISI) from wall reflections. |
| **Preamble Synchronization** | `400 ms` LFM Chirp (`850 → 2400 Hz`) | Sharp cross-correlation peak enables sub-millisecond frame lock even in noisy rooms. |
| **Pre-Detection Filter** | 4th-Order Butterworth (`750–2500 Hz`) | Rejects low-frequency HVAC/fan rumble (`<600 Hz`) and high-frequency hiss (`>3000 Hz`). |
| **Forward Error Correction** | **Reed-Solomon (`ECC = 24` bytes)** | Corrects up to **12 completely corrupted bytes** (`96 bits`) anywhere inside a packet. |
| **Error Detection** | `CRC-32` (`zlib.crc32`) | Guarantees zero false-positive decodes; corrupted frames are deterministically rejected. |
| **Operating Range** | `0.2 m – 2.5+ m` (Indoor Air-Gap) | Verified across laptop speakers ↔ smartphone microphones in standard room acoustics. |

---

## Link-Layer Packet Anatomy

Every transmission is encapsulated into a self-delimiting binary frame before Reed-Solomon parity encoding:

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|      Sync Magic (0xAA55)      |  Payload Len  |               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+               +
|                                                               |
|                   Variable Payload (1–200 B)                  |
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       CRC-32 Checksum                         |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                                                               |
|             Reed-Solomon Parity Block (24 Bytes)              |
|                                                               |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
```

---

## Installation & Quickstart

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/HAKI-2107/sonic-link.git
cd sonic-link
python -m venv .venv

# Linux / macOS
.venv/bin/python -m pip install -r requirements.txt

# Windows (Git Bash / MSYS2)
.venv/Scripts/python -m pip install -r requirements.txt
```
*(On Debian/Ubuntu Linux, ensure PortAudio is installed: `sudo apt install libportaudio2`.)*

### 2. Simulated Noisy Channel Benchmark (`loopback`)
Test the full DSP + Reed-Solomon pipeline against synthetic Additive White Gaussian Noise (AWGN) with zero audio hardware required:
```bash
.venv/Scripts/python -m src.cli loopback --snr 10 "SONIC-LINK://HELLO_LINUX_CLUB_2026"
```

#### Sample Telemetry Output
```text
              sonic-link Acoustic Telemetry              
┏━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Metric                  ┃ Value                        ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Channel Status          │ PASS (CRC-32 Verified)       │
│ Encoded Frame Size      │ 64 bytes (incl. 24B RS-FEC)  │
│ Mean Tone SNR           │ 14.82 dB                     │
│ RS-FEC Byte Corrections │ 3                            │
│ Decoded Payload         │ SONIC-LINK://HELLO_LINUX...  │
└─────────────────────────┴──────────────────────────────┘
```

### 3. Live Terminal-to-Terminal Acoustic Transfer
Open two terminal windows on the same machine or across two laptops:
```bash
# Terminal 1 — Start microphone receiver
.venv/Scripts/python -m src.cli rx --duration 18

# Terminal 2 — Transmit custom payload over speakers
.venv/Scripts/python -m src.cli tx "Air-gapped transmission successful!"
```

---

## Laptop ↔ Mobile Phone Web Bridge

[`src/mobile_bridge.py`](https://github.com/HAKI-2107/sonic-link/blob/main/src/mobile_bridge.py) runs a zero-dependency local HTTP transceiver that lets any smartphone on the same Wi-Fi network or mobile hotspot exchange acoustic messages with your computer via its browser:

```bash
.venv/Scripts/python -m src.mobile_bridge
# Output: [sonic-link Mobile Bridge] Open on your phone: http://192.168.x.x:8080
```

| Direction | Laptop Action | Smartphone Browser Action |
| :--- | :--- | :--- |
| **Phone → Laptop** | Run `.venv/Scripts/python -m src.cli rx --duration 18` | Type message at `http://<lan-ip>:8080` and tap **Play Acoustic Message from Phone** |
| **Laptop → Phone** | Run `.venv/Scripts/python -m src.cli tx "Your message"` | Tap **Listen for Laptop Audio** *(enable `chrome://flags/#unsafely-treat-insecure-origin-as-secure` for LAN mic access)* |

---

## Repository Structure

```text
sonic-link/
├── Makefile                 # One-command setup, loopback, tx, and rx targets
├── requirements.txt         # numpy, scipy, sounddevice, reedsolo, rich
├── README.md                # Architecture, DSP specs, and usage guide
└── src/
    ├── __init__.py
    ├── protocol.py          # Binary framing, CRC-32 checksum & RS(24) FEC
    ├── dsp.py               # Butterworth bandpass filter, LFM chirp sync & 4-FSK mod/demod
    ├── cli.py               # Rich terminal telemetry UI (loopback / tx / rx)
    └── mobile_bridge.py     # Local HTTP server & Web Audio transceiver for mobile browsers
```

---

## Troubleshooting & Field Notes
* **OS Microphone Noise Suppression:** Disable OS-level "Audio Enhancements" or "Voice Focus" on your microphone input—AI voice filters treat continuous FSK sine waves as background feedback and attenuate them.
* **Optimal Placement:** Set speaker volume to `80–90%` and point the phone's bottom speaker toward the laptop microphone (`0.2m – 2.5m` range).
