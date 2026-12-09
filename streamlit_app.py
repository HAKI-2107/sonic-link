import io
import math
import zlib
import numpy as np
import streamlit as st
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, resample_poly

try:
    from reedsolo import RSCodec
    _RS = RSCodec(24)
except Exception:
    _RS = None

SAMPLE_RATE = 44100

MODES = {
    "normal": {
        "label": "Normal (Audible • 900 – 2250 Hz)",
        "freqs": [900.0, 1350.0, 1800.0, 2250.0],
        "chirp": (850.0, 2400.0),
        "band": (750.0, 2500.0),
    },
    "ultrasonic": {
        "label": "Ultrasonic (Silent • 18.0 – 19.65 kHz)",
        "freqs": [18000.0, 18550.0, 19100.0, 19650.0],
        "chirp": (17800.0, 19800.0),
        "band": (17600.0, 20000.0),
    },
}

SPEEDS = {
    "balanced": {"label": "Balanced (Recommended)", "sym_sec": 0.040},
    "fast": {"label": "Fast (Close Range < 30 cm)", "sym_sec": 0.024},
    "long_range": {"label": "Long-Range (Noisy Room)", "sym_sec": 0.065},
}

def _lfm_chirp(f0: float, f1: float, duration: float = 0.30) -> np.ndarray:
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    phase = 2 * np.pi * (f0 * t + ((f1 - f0) / (2 * duration)) * t ** 2)
    return 0.85 * np.sin(phase)

def encode_text_file(text: str, filename: str = "message.txt", mode: str = "normal", speed: str = "balanced") -> tuple[bytes, int, float]:
    cfg = MODES[mode]
    sym_sec = SPEEDS[speed]["sym_sec"]

    fname_bytes = filename.encode("utf-8")[:60]
    compressed = zlib.compress(text.encode("utf-8"), level=9)
    crc = zlib.crc32(compressed) & 0xFFFFFFFF

    # Body: [1B fname_len][fname][2B comp_len][compressed][4B crc32]
    body = (
        bytes([len(fname_bytes)])
        + fname_bytes
        + len(compressed).to_bytes(2, "big")
        + compressed
        + crc.to_bytes(4, "big")
    )
    if _RS is not None:
        body = bytes(_RS.encode(body))

    # Header: [0xAA55][1B speed_ms][2B body_len][body]
    sym_ms = int(round(sym_sec * 1000))
    frame = b"\xaa\x55" + bytes([sym_ms]) + len(body).to_bytes(2, "big") + body

    bitstr = "".join(f"{b:08b}" for b in frame)
    symbols = [int(bitstr[i : i + 2], 2) for i in range(0, len(bitstr), 2)]

    sym_len = int(SAMPLE_RATE * sym_sec)
    t = np.linspace(0, sym_sec, sym_len, endpoint=False)
    fade = min(30, sym_len // 5)
    window = np.ones(sym_len)
    window[:fade] = np.linspace(0, 1, fade)
    window[-fade:] = np.linspace(1, 0, fade)

    tones = [
        np.zeros(int(SAMPLE_RATE * 0.15)),
        _lfm_chirp(*cfg["chirp"], 0.30),
        np.zeros(int(SAMPLE_RATE * 0.05)),
    ]
    for s in symbols:
        tones.append(0.85 * np.sin(2 * np.pi * cfg["freqs"][s] * t) * window)
    tones.append(np.zeros(int(SAMPLE_RATE * 0.15)))

    sig = np.concatenate(tones)
    buf = io.BytesIO()
    wavfile.write(buf, SAMPLE_RATE, np.int16(sig * 32767))
    return buf.getvalue(), len(compressed), round(len(sig) / SAMPLE_RATE, 1)

def _resample_to_44100(samples: np.ndarray, fs: int) -> np.ndarray:
    if fs == SAMPLE_RATE:
        return samples
    g = math.gcd(SAMPLE_RATE, fs)
    return resample_poly(samples, SAMPLE_RATE // g, fs // g).astype(np.float32)

def _decode_mode(samples: np.ndarray, orig_fs: int, cfg: dict) -> dict | None:
    if orig_fs < cfg["band"][1] * 2:
        return None  # Microphone sample rate too low for this frequency band

    sig = _resample_to_44100(samples, orig_fs)
    sos = butter(4, [cfg["band"][0], cfg["band"][1]], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    filtered = sosfilt(sos, sig)

    chirp_ref = _lfm_chirp(*cfg["chirp"], 0.30)
    corr = np.abs(np.correlate(filtered, chirp_ref, mode="valid"))
    peak_idx = int(np.argmax(corr))
    if corr[peak_idx] < np.mean(corr) * 5.5:
        return None

    cursor = peak_idx + len(chirp_ref) + int(SAMPLE_RATE * 0.05)

    # First read 5 header bytes (20 symbols) using trial symbol durations to auto-detect speed
    for speed_cfg in SPEEDS.values():
        sym_sec = speed_cfg["sym_sec"]
        sym_len = int(SAMPLE_RATE * sym_sec)
        trim = int(sym_len * 0.20)

        bits = []
        scan = cursor
        while scan + sym_len <= len(filtered):
            seg = filtered[scan + trim : scan + sym_len - trim]
            if np.sqrt(np.mean(seg ** 2)) < 0.006:
                break
            energies = [np.abs(np.sum(seg * np.exp(-2j * np.pi * f * np.arange(len(seg)) / SAMPLE_RATE))) for f in cfg["freqs"]]
            bits.append(f"{int(np.argmax(energies)):02b}")
            scan += sym_len

        bitstr = "".join(bits)
        raw = bytearray(int(bitstr[i : i + 8], 2) for i in range(0, (len(bitstr) // 8) * 8, 8))
        if len(raw) >= 5 and raw[0:2] == b"\xaa\x55" and raw[2] == int(round(sym_sec * 1000)):
            body_len = int.from_bytes(raw[3:5], "big")
            if len(raw) < 5 + body_len:
                return {"status": "error", "error": "Recording ended before the whole file finished playing."}

            body = bytes(raw[5 : 5 + body_len])
            repaired_syms = 0
            if _RS is not None:
                try:
                    decoded_tuple = _RS.decode(body)
                    body = bytes(decoded_tuple[0])
                    repaired_syms = len(decoded_tuple[2])
                except Exception:
                    return {"status": "error", "error": "Too much room noise to repair packet. Try Long-Range mode or move closer."}

            flen = body[0]
            fname = body[1 : 1 + flen].decode("utf-8", errors="replace") or "received.txt"
            idx = 1 + flen
            comp_len = int.from_bytes(body[idx : idx + 2], "big")
            compressed = body[idx + 2 : idx + 2 + comp_len]
            rx_crc = int.from_bytes(body[idx + 2 + comp_len : idx + 2 + comp_len + 4], "big")

            if (zlib.crc32(compressed) & 0xFFFFFFFF) != rx_crc:
                return {"status": "error", "error": "Checksum failed due to noise. Move closer to the speaker and retry."}

            text = zlib.decompress(compressed).decode("utf-8")
            snr_est = round(10 * np.log10(max(corr[peak_idx] / (np.mean(corr) + 1e-6), 1.0)), 1)
            return {
                "status": "success",
                "text": text,
                "filename": fname,
                "mode": cfg["label"],
                "speed": speed_cfg["label"],
                "snr_db": snr_est,
                "repaired": repaired_syms,
            }

    return None

def decode_audio(wav_bytes: bytes) -> dict:
    fs, data = wavfile.read(io.BytesIO(wav_bytes))
    if data.ndim > 1:
        data = data[:, 0]
    samples = data.astype(np.float32) / 32768.0

    for mk in ["normal", "ultrasonic"]:
        res = _decode_mode(samples, fs, MODES[mk])
        if res is not None:
            return res

    if fs < 40000:
        return {"status": "error", "error": f"Your mic recorded at {fs} Hz (too low for Ultrasonic 19 kHz). Use Normal mode on this device."}
    return {"status": "error", "error": "No sonic-link signal found (checked Normal and Ultrasonic)."}

st.set_page_config(page_title="sonic-link", page_icon="🔊", layout="centered")
st.title("🔊 sonic-link")
st.caption("Send whole text files over Normal or Ultrasonic sound.")

tab_send, tab_recv = st.tabs(["📡 Send", "🎙️ Receive"])

with tab_send:
    c1, c2 = st.columns(2)
    with c1:
        mode = st.radio("Sound Mode", ["normal", "ultrasonic"], format_func=lambda k: MODES[k]["label"])
    with c2:
        speed = st.radio("Speed / Range", ["balanced", "fast", "long_range"], format_func=lambda k: SPEEDS[k]["label"])

    txt_file = st.file_uploader("Upload a .txt file", type=["txt"])
    typed = st.text_area("Or type / paste text:", height=130)

    content, fname = "", "message.txt"
    if txt_file is not None:
        content = txt_file.read().decode("utf-8", errors="replace")
        fname = txt_file.name
        st.info(f"Loaded **{fname}** ({len(content):,} characters)")
    elif typed.strip():
        content = typed

    if st.button("Send Over Sound", type="primary"):
        if not content:
            st.warning("Upload a .txt file or type some text first.")
        else:
            wav_bytes, comp_size, secs = encode_text_file(content, filename=fname, mode=mode, speed=speed)
            st.success(f"Ready! Compressed to {comp_size} bytes • Duration: {secs}s")
            st.audio(wav_bytes, format="audio/wav", autoplay=True)
            st.download_button("Download Audio (.wav)", data=wav_bytes, file_name=f"soniclink_{mode}.wav", mime="audio/wav")

with tab_recv:
    mic = st.audio_input("Record incoming sound")
    wav_up = st.file_uploader("Or upload .wav audio", type=["wav"])

    src = mic if mic is not None else wav_up
    if src is not None:
        with st.spinner("Decoding file..."):
            res = decode_audio(src.read())

        if res["status"] == "success":
            st.success(f"Received **{res['filename']}** via {res['mode']} • Sync SNR: {res['snr_db']} dB • ECC Repairs: {res['repaired']}")
            st.text_area("Received Text", value=res["text"], height=200)
            st.download_button(
                label=f"Download {res['filename']}",
                data=res["text"].encode("utf-8"),
                file_name=res["filename"],
                mime="text/plain",
            )
        else:
            st.error(res["error"])
