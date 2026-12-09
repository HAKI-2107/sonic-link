import io
import zlib
import numpy as np
import streamlit as st
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

try:
    from reedsolo import RSCodec
    _RS = RSCodec(16)
except Exception:
    _RS = None

SAMPLE_RATE = 44100

MODES = {
    "normal": {
        "label": "Normal (Audible • 900 – 2250 Hz)",
        "freqs": [900.0, 1350.0, 1800.0, 2250.0],
        "chirp": (850.0, 2400.0),
        "band": (750.0, 2500.0),
        "symbol_sec": 0.040,
    },
    "ultrasonic": {
        "label": "Ultrasonic (Silent • 18.0 – 19.65 kHz)",
        "freqs": [18000.0, 18550.0, 19100.0, 19650.0],
        "chirp": (17800.0, 19800.0),
        "band": (17600.0, 20000.0),
        "symbol_sec": 0.040,
    },
}

def _lfm_chirp(f0: float, f1: float, duration: float = 0.30) -> np.ndarray:
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    phase = 2 * np.pi * (f0 * t + ((f1 - f0) / (2 * duration)) * t ** 2)
    return 0.85 * np.sin(phase)

def encode_text_file(text: str, mode: str = "normal") -> tuple[bytes, int, float]:
    cfg = MODES[mode]
    compressed = zlib.compress(text.encode("utf-8"), level=9)
    crc = zlib.crc32(compressed) & 0xFFFFFFFF
    body = len(compressed).to_bytes(2, "big") + compressed + crc.to_bytes(4, "big")

    if _RS is not None:
        body = bytes(_RS.encode(body))

    frame = b"\xaa\x55" + len(body).to_bytes(2, "big") + body
    bitstr = "".join(f"{b:08b}" for b in frame)
    symbols = [int(bitstr[i : i + 2], 2) for i in range(0, len(bitstr), 2)]

    sym_len = int(SAMPLE_RATE * cfg["symbol_sec"])
    t = np.linspace(0, cfg["symbol_sec"], sym_len, endpoint=False)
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

def _decode_mode(samples: np.ndarray, fs: int, cfg: dict) -> dict | None:
    if fs != SAMPLE_RATE:
        return None
    sos = butter(4, [cfg["band"][0], min(cfg["band"][1], fs * 0.48)], btype="bandpass", fs=fs, output="sos")
    filtered = sosfilt(sos, samples)

    chirp_ref = _lfm_chirp(*cfg["chirp"], 0.30)
    corr = np.abs(np.correlate(filtered, chirp_ref, mode="valid"))
    peak_idx = int(np.argmax(corr))
    if corr[peak_idx] < np.mean(corr) * 6.0:
        return None

    cursor = peak_idx + len(chirp_ref) + int(fs * 0.05)
    sym_len = int(fs * cfg["symbol_sec"])
    trim = int(sym_len * 0.20)

    bits = []
    while cursor + sym_len <= len(filtered):
        seg = filtered[cursor + trim : cursor + sym_len - trim]
        if np.sqrt(np.mean(seg ** 2)) < 0.008:
            break
        energies = [np.abs(np.sum(seg * np.exp(-2j * np.pi * f * np.arange(len(seg)) / fs))) for f in cfg["freqs"]]
        bits.append(f"{int(np.argmax(energies)):02b}")
        cursor += sym_len

    bitstr = "".join(bits)
    raw = bytearray(int(bitstr[i : i + 8], 2) for i in range(0, (len(bitstr) // 8) * 8, 8))
    if len(raw) < 6 or raw[0:2] != b"\xaa\x55":
        return None

    body_len = int.from_bytes(raw[2:4], "big")
    if len(raw) < 4 + body_len:
        return {"status": "error", "error": "Audio cut off early before the full file finished playing."}

    body = bytes(raw[4 : 4 + body_len])
    if _RS is not None:
        try:
            body = bytes(_RS.decode(body)[0])
        except Exception:
            return {"status": "error", "error": "Too much background noise to repair packet. Move devices closer."}

    comp_len = int.from_bytes(body[0:2], "big")
    compressed = body[2 : 2 + comp_len]
    rx_crc = int.from_bytes(body[2 + comp_len : 2 + comp_len + 4], "big")

    if (zlib.crc32(compressed) & 0xFFFFFFFF) != rx_crc:
        return {"status": "error", "error": "File checksum failed due to noise. Try again closer to the speaker."}

    text = zlib.decompress(compressed).decode("utf-8")
    return {"status": "success", "text": text, "mode": cfg["label"]}

def decode_audio(wav_bytes: bytes) -> dict:
    fs, data = wavfile.read(io.BytesIO(wav_bytes))
    if data.ndim > 1:
        data = data[:, 0]
    samples = data.astype(np.float32) / 32768.0

    for mk in ["normal", "ultrasonic"]:
        res = _decode_mode(samples, fs, MODES[mk])
        if res is not None:
            return res
    return {"status": "error", "error": "No sonic-link sound detected (checked Normal and Ultrasonic)."}

st.set_page_config(page_title="sonic-link", page_icon="🔊", layout="centered")
st.title("🔊 sonic-link")
st.caption("Send whole text files over Normal or Ultrasonic sound.")

tab_send, tab_recv = st.tabs(["📡 Send", "🎙️ Receive"])

with tab_send:
    mode = st.radio("Mode", ["normal", "ultrasonic"], format_func=lambda k: MODES[k]["label"], horizontal=True)
    txt_file = st.file_uploader("Upload a .txt file", type=["txt"])
    typed = st.text_area("Or type / paste text:", height=140)

    content = ""
    if txt_file is not None:
        content = txt_file.read().decode("utf-8", errors="replace")
        st.info(f"Loaded **{txt_file.name}** ({len(content):,} characters)")
    elif typed.strip():
        content = typed

    if st.button("Send Over Sound", type="primary"):
        if not content:
            st.warning("Upload a .txt file or type some text first.")
        else:
            wav_bytes, comp_size, secs = encode_text_file(content, mode=mode)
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
            st.success(f"Received via {res['mode']}")
            st.text_area("Received Text", value=res["text"], height=200)
            st.download_button("Download File (.txt)", data=res["text"].encode("utf-8"), file_name="received.txt", mime="text/plain")
        else:
            st.error(res["error"])
