import numpy as np
from scipy.signal import butter, sosfilt, chirp, correlate

FS = 44100              # Sample rate (Hz)
CHIRP_DUR = 0.40        # 400 ms sync chirp for long-distance lock
SYMBOL_DUR = 0.100      # 100 ms per symbol -> +3 dB SNR & high echo immunity
SAMPLES_PER_SYM = int(FS * SYMBOL_DUR)
FREQS = [900.0, 1350.0, 1800.0, 2250.0]  # Speaker/mic sweet-spot frequencies


def bandpass_filter(audio: np.ndarray, lowcut: float = 750.0, highcut: float = 2500.0) -> np.ndarray:
    """Strips low-frequency AC/fan rumble and high-frequency hiss before demodulation."""
    sos = butter(4, [lowcut, highcut], btype="bandpass", fs=FS, output="sos")
    filtered = sosfilt(sos, audio).astype(np.float32)
    peak = float(np.max(np.abs(filtered))) + 1e-9
    return filtered / peak


def generate_preamble() -> np.ndarray:
    t = np.linspace(0, CHIRP_DUR, int(FS * CHIRP_DUR), endpoint=False)
    sync = chirp(t, f0=850.0, f1=2400.0, t1=CHIRP_DUR, method="linear")
    window = np.hanning(len(sync))
    return (sync * window * 0.95).astype(np.float32)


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


def modulate_fsk(frame_bytes: bytes) -> np.ndarray:
    preamble = generate_preamble()
    guard = np.zeros(int(FS * 0.06), dtype=np.float32)
    symbols = bytes_to_symbols(frame_bytes)

    t_sym = np.linspace(0, SYMBOL_DUR, SAMPLES_PER_SYM, endpoint=False)
    envelope = np.sin(np.pi * np.arange(SAMPLES_PER_SYM) / SAMPLES_PER_SYM) ** 0.2

    tones = [
        (0.95 * np.sin(2 * np.pi * FREQS[s] * t_sym) * envelope).astype(np.float32)
        for s in symbols
    ]
    return np.concatenate([preamble, guard, *tones, guard])


def demodulate_fsk(rx_audio: np.ndarray, max_bytes: int = 230) -> tuple[bytes, list[float]]:
    clean_audio = bandpass_filter(rx_audio)
    preamble = generate_preamble()
    corr = correlate(clean_audio, preamble, mode="valid")
    peak_idx = int(np.argmax(np.abs(corr)))

    guard_samples = int(FS * 0.06)
    data_start = peak_idx + len(preamble) + guard_samples

    max_symbols = max_bytes * 4
    rx_symbols = []
    snr_estimates = []

    for i in range(max_symbols):
        start = data_start + i * SAMPLES_PER_SYM
        end = start + SAMPLES_PER_SYM
        if end > len(clean_audio):
            break

        # Sample middle 60% of symbol to completely reject multipath room echo
        trim = int(SAMPLES_PER_SYM * 0.20)
        chunk = clean_audio[start + trim : end - trim]
        chunk = chunk * np.hanning(len(chunk))
        spectrum = np.abs(np.fft.rfft(chunk, n=FS))
        energies = [float(spectrum[int(f)]) for f in FREQS]

        best_sym = int(np.argmax(energies))
        rx_symbols.append(best_sym)

        noise_floor = (sum(energies) - energies[best_sym]) / 3.0 + 1e-9
        snr_estimates.append(10 * np.log10(energies[best_sym] / noise_floor))

    return symbols_to_bytes(rx_symbols), snr_estimates


def modulate(frame_bytes: bytes, mode: str = "fsk") -> np.ndarray:
    return modulate_fsk(frame_bytes)


def demodulate(rx_audio: np.ndarray, max_bytes: int = 230, mode: str = "fsk") -> tuple[bytes, list[float]]:
    return demodulate_fsk(rx_audio, max_bytes)
