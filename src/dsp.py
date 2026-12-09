import numpy as np
from scipy.signal import chirp, correlate

FS = 44100
SYMBOL_DUR = 0.025
SAMPLES_PER_SYM = int(FS * SYMBOL_DUR)
CHIRP_DUR = 0.15
FREQS = [1800.0, 2200.0, 2600.0, 3000.0]


def generate_preamble() -> np.ndarray:
    t = np.linspace(0, CHIRP_DUR, int(FS * CHIRP_DUR), endpoint=False)
    sync = chirp(t, f0=1200.0, f1=3600.0, t1=CHIRP_DUR, method="linear")
    window = np.hanning(len(sync))
    return (sync * window * 0.8).astype(np.float32)


def bytes_to_symbols(data: bytes) -> list[int]:
    symbols = []
    for byte in data:
        symbols.append((byte >> 6) & 0x03)
        symbols.append((byte >> 4) & 0x03)
        symbols.append((byte >> 2) & 0x03)
        symbols.append(byte & 0x03)
    return symbols


def symbols_to_bytes(symbols: list[int]) -> bytes:
    out = bytearray()
    for i in range(0, len(symbols) - 3, 4):
        b = (
            (symbols[i] << 6)
            | (symbols[i + 1] << 4)
            | (symbols[i + 2] << 2)
            | symbols[i + 3]
        )
        out.append(b)
    return bytes(out)


def modulate(frame_bytes: bytes) -> np.ndarray:
    preamble = generate_preamble()
    guard = np.zeros(int(FS * 0.02), dtype=np.float32)
    symbols = bytes_to_symbols(frame_bytes)

    t_sym = np.linspace(0, SYMBOL_DUR, SAMPLES_PER_SYM, endpoint=False)
    envelope = np.sin(np.pi * np.arange(SAMPLES_PER_SYM) / SAMPLES_PER_SYM) ** 0.25

    tones = [
        (0.75 * np.sin(2 * np.pi * FREQS[s] * t_sym) * envelope).astype(np.float32)
        for s in symbols
    ]
    return np.concatenate([preamble, guard, *tones, guard])


def demodulate(rx_audio: np.ndarray, max_bytes: int = 230) -> tuple[bytes, list[float]]:
    preamble = generate_preamble()
    corr = correlate(rx_audio, preamble, mode="valid")
    peak_idx = int(np.argmax(np.abs(corr)))

    guard_samples = int(FS * 0.02)
    data_start = peak_idx + len(preamble) + guard_samples

    max_symbols = max_bytes * 4
    rx_symbols = []
    snr_estimates = []

    for i in range(max_symbols):
        start = data_start + i * SAMPLES_PER_SYM
        end = start + SAMPLES_PER_SYM
        if end > len(rx_audio):
            break

        chunk = rx_audio[start:end] * np.hanning(SAMPLES_PER_SYM)
        spectrum = np.abs(np.fft.rfft(chunk, n=FS))
        energies = [float(spectrum[int(f)]) for f in FREQS]

        best_sym = int(np.argmax(energies))
        rx_symbols.append(best_sym)

        noise_floor = (sum(energies) - energies[best_sym]) / 3.0 + 1e-9
        snr_estimates.append(10 * np.log10(energies[best_sym] / noise_floor))

    return symbols_to_bytes(rx_symbols), snr_estimates
