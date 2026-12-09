import io
import math
import zlib
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, resample_poly, spectrogram

try:
    from reedsolo import RSCodec
    _RS = RSCodec(24)
except Exception:
    _RS = None

SAMPLE_RATE = 44100
CHUNK_SIZE = 160  # Compressed bytes per acoustic packet (~6-8s per packet)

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

def build_packets(text: str, filename: str = "message.txt") -> list[bytes]:
    """Compresses the whole file and splits it into numbered multi-packet payloads."""
    fname_bytes = filename.encode("utf-8")[:50]
    compressed = zlib.compress(text.encode("utf-8"), level=9)
    file_id = zlib.crc32(compressed + fname_bytes) & 0xFFFF

    chunks = [compressed[i : i + CHUNK_SIZE] for i in range(0, max(1, len(compressed)), CHUNK_SIZE)]
    total = len(chunks)
    packets = []

    for idx, chunk in enumerate(chunks, start=1):
        crc = zlib.crc32(chunk) & 0xFFFFFFFF
        # Body: [2B file_id][1B chunk_idx][1B total_chunks][1B fname_len][fname][2B chunk_len][chunk][4B crc32]
        body = (
            file_id.to_bytes(2, "big")
            + bytes([idx, total, len(fname_bytes)])
            + fname_bytes
            + len(chunk).to_bytes(2, "big")
            + chunk
            + crc.to_bytes(4, "big")
        )
        if _RS is not None:
            body = bytes(_RS.encode(body))
        packets.append(body)
    return packets

def modulate_packet(body: bytes, mode: str = "normal", speed: str = "balanced") -> tuple[bytes, float]:
    cfg = MODES[mode]
    sym_sec = SPEEDS[speed]["sym_sec"]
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
    return buf.getvalue(), round(len(sig) / SAMPLE_RATE, 1)

def modulate_all_packets(packets: list[bytes], mode: str = "normal", speed: str = "balanced") -> tuple[bytes, float]:
    """Concatenates all numbered packets into one continuous WAV stream with 0.45s inter-packet guard gaps."""
    segments = []
    gap = np.zeros(int(SAMPLE_RATE * 0.45), dtype=np.int16)
    for pkt in packets:
        wav_b, _ = modulate_packet(pkt, mode=mode, speed=speed)
        _, pcm = wavfile.read(io.BytesIO(wav_b))
        segments.append(pcm)
        segments.append(gap)
    full_pcm = np.concatenate(segments)
    buf = io.BytesIO()
    wavfile.write(buf, SAMPLE_RATE, full_pcm)
    return buf.getvalue(), round(len(full_pcm) / SAMPLE_RATE, 1)

def _resample_to_44100(samples: np.ndarray, fs: int) -> np.ndarray:
    if fs == SAMPLE_RATE:
        return samples
    g = math.gcd(SAMPLE_RATE, fs)
    return resample_poly(samples, SAMPLE_RATE // g, fs // g).astype(np.float32)

def render_spectrogram(samples: np.ndarray, fs: int, focus_band: tuple[float, float] | None = None):
    """Generates a clean waterfall spectrogram showing LFM sync chirp and 4-FSK carrier tones."""
    f, t, Sxx = spectrogram(samples, fs=fs, nperseg=1024, noverlap=768)
    Sxx_db = 10 * np.log10(Sxx + 1e-12)

    fig, ax = plt.subplots(figsize=(7.5, 2.6), dpi=130)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")

    im = ax.pcolormesh(t, f / 1000.0, Sxx_db, shading="gouraud", cmap="magma", vmin=np.percentile(Sxx_db, 35), vmax=np.max(Sxx_db))
    if focus_band:
        ax.set_ylim(max(0.0, (focus_band[0] - 400) / 1000.0), min((fs / 2) / 1000.0, (focus_band[1] + 400) / 1000.0))
    else:
        ax.set_ylim(0, min(21.0, (fs / 2) / 1000.0))

    ax.set_ylabel("Freq (kHz)", color="#d0d7de", fontsize=9)
    ax.set_xlabel("Time (seconds)", color="#d0d7de", fontsize=9)
    ax.set_title("Acoustic Waterfall Spectrogram (Sync Chirp + 4-FSK Tones)", color="#58a6ff", fontsize=10, pad=6)
    ax.tick_params(colors="#8b949e", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    plt.tight_layout()
    return fig

def _decode_mode(samples: np.ndarray, orig_fs: int, cfg: dict) -> dict | None:
    if orig_fs < cfg["band"][1] * 2:
        return None

    sig = _resample_to_44100(samples, orig_fs)
    sos = butter(4, [cfg["band"][0], cfg["band"][1]], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    filtered = sosfilt(sos, sig)

    chirp_ref = _lfm_chirp(*cfg["chirp"], 0.30)
    corr = np.abs(np.correlate(filtered, chirp_ref, mode="valid"))
    peak_idx = int(np.argmax(corr))
    if corr[peak_idx] < np.mean(corr) * 5.5:
        return None

    cursor = peak_idx + len(chirp_ref) + int(SAMPLE_RATE * 0.05)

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
                return {"status": "error", "error": "Recording cut off early before packet finished.", "band": cfg["band"]}

            body = bytes(raw[5 : 5 + body_len])
            repaired_syms = 0
            if _RS is not None:
                try:
                    decoded_tuple = _RS.decode(body)
                    body = bytes(decoded_tuple[0])
                    repaired_syms = len(decoded_tuple[2])
                except Exception:
                    return {"status": "error", "error": "Too much noise to repair packet. Re-send this chunk closer to mic.", "band": cfg["band"]}

            file_id = int.from_bytes(body[0:2], "big")
            chunk_idx = body[2]
            total_chunks = body[3]
            flen = body[4]
            fname = body[5 : 5 + flen].decode("utf-8", errors="replace") or "received.txt"
            idx = 5 + flen
            clen = int.from_bytes(body[idx : idx + 2], "big")
            chunk_data = body[idx + 2 : idx + 2 + clen]
            rx_crc = int.from_bytes(body[idx + 2 + clen : idx + 2 + clen + 4], "big")

            if (zlib.crc32(chunk_data) & 0xFFFFFFFF) != rx_crc:
                return {"status": "error", "error": f"Packet #{chunk_idx} failed checksum due to noise. Re-send Packet #{chunk_idx}.", "band": cfg["band"]}

            snr_est = round(10 * np.log10(max(corr[peak_idx] / (np.mean(corr) + 1e-6), 1.0)), 1)
            return {
                "status": "success",
                "file_id": file_id,
                "chunk_idx": chunk_idx,
                "total_chunks": total_chunks,
                "filename": fname,
                "chunk_data": chunk_data,
                "mode": cfg["label"],
                "band": cfg["band"],
                "snr_db": snr_est,
                "repaired": repaired_syms,
            }
    return None

def decode_audio_multi(wav_bytes: bytes) -> tuple[list[dict], np.ndarray, int]:
    """Scans a recording for one or multiple back-to-back sonic-link packets."""
    fs, data = wavfile.read(io.BytesIO(wav_bytes))
    if data.ndim > 1:
        data = data[:, 0]
    samples = data.astype(np.float32) / 32768.0

    results = []
    # Slice window step (~4.5s) to catch multiple packets in a continuous stream
    win_step = int(fs * 4.5)
    seen_chunks = set()
    offsets = list(range(0, max(1, len(samples) - int(fs * 1.5)), win_step)) or [0]

    for off in offsets:
        chunk_slice = samples[off : off + int(fs * 14.0)]
        for mk in ["normal", "ultrasonic"]:
            res = _decode_mode(chunk_slice, fs, MODES[mk])
            if res is not None:
                if res["status"] == "success":
                    key = (res["file_id"], res["chunk_idx"])
                    if key not in seen_chunks:
                        seen_chunks.add(key)
                        results.append(res)
                elif not results:
                    results.append(res)
                break

    if not results:
        if fs < 40000:
            results.append({"status": "error", "error": f"Mic recorded at {fs} Hz (too low for Ultrasonic). Switch to Normal mode.", "band": None})
        else:
            results.append({"status": "error", "error": "No sonic-link packet detected in recording.", "band": None})
    return results, samples, fs

# --- UI SETUP ---
st.set_page_config(page_title="sonic-link", page_icon="🔊", layout="centered")
st.title("🔊 sonic-link")
st.caption("Multi-Packet Acoustic File Transfer • Normal & Ultrasonic • Live Spectrogram")

if "rx_buffers" not in st.session_state:
    st.session_state.rx_buffers = {}  # {file_id: {"total": N, "filename": str, "chunks": {idx: bytes}}}

tab_send, tab_recv = st.tabs(["📡 Send", "🎙️ Receive"])

with tab_send:
    c1, c2 = st.columns(2)
    with c1:
        mode = st.radio("Sound Mode", ["normal", "ultrasonic"], format_func=lambda k: MODES[k]["label"])
    with c2:
        speed = st.radio("Speed / Range", ["balanced", "fast", "long_range"], format_func=lambda k: SPEEDS[k]["label"])

    txt_file = st.file_uploader("Upload a .txt file (supports multi-packet streaming)", type=["txt"])
    typed = st.text_area("Or type / paste text:", height=120)

    content, fname = "", "message.txt"
    if txt_file is not None:
        content = txt_file.read().decode("utf-8", errors="replace")
        fname = txt_file.name
        st.info(f"Loaded **{fname}** ({len(content):,} characters)")
    elif typed.strip():
        content = typed

    if content:
        packets = build_packets(content, filename=fname)
        total_pkts = len(packets)
        st.write(f"**Packet Stream:** Split into **{total_pkts} packet(s)** (~{CHUNK_SIZE} compressed bytes/packet)")

        pkt_num = 1
        if total_pkts > 1:
            pkt_num = st.number_input(
                f"Select Packet to Transmit (1 to {total_pkts}) — or re-send a missed packet:",
                min_value=1,
                max_value=total_pkts,
                value=1,
                step=1,
            )

        b1, b2 = st.columns(2)
        with b1:
            if st.button(f"Broadcast Packet {pkt_num}/{total_pkts}", type="primary"):
                wav_bytes, secs = modulate_packet(packets[pkt_num - 1], mode=mode, speed=speed)
                st.success(f"Playing Packet **{pkt_num} of {total_pkts}** ({secs}s)")
                st.audio(wav_bytes, format="audio/wav", autoplay=True)
                st.download_button(
                    label=f"Download Packet {pkt_num}/{total_pkts} (.wav)",
                    data=wav_bytes,
                    file_name=f"soniclink_pkt{pkt_num}of{total_pkts}_{mode}.wav",
                    mime="audio/wav",
                )
        with b2:
            if total_pkts > 1 and st.button(f"Broadcast All {total_pkts} Packets Continuously"):
                wav_all, total_secs = modulate_all_packets(packets, mode=mode, speed=speed)
                st.success(f"Playing all **{total_pkts} packets** continuously ({total_secs}s)")
                st.audio(wav_all, format="audio/wav", autoplay=True)
                st.download_button(
                    label=f"Download Full Stream ({total_pkts} pkts .wav)",
                    data=wav_all,
                    file_name=f"soniclink_full_{total_pkts}pkts_{mode}.wav",
                    mime="audio/wav",
                )

with tab_recv:
    col_hdr, col_clr = st.columns([3, 1])
    with col_hdr:
        st.write("Record incoming packet or upload a `.wav` file:")
    with col_clr:
        if st.button("Clear Buffer"):
            st.session_state.rx_buffers = {}
            st.rerun()

    mic = st.audio_input("Record Packet via Microphone")
    wav_up = st.file_uploader("Or upload packet .wav audio", type=["wav"])

    src = mic if mic is not None else wav_up
    if src is not None:
        with st.spinner("Demodulating 4-FSK packet(s) & generating waterfall spectrogram..."):
            res_list, samples, fs = decode_audio_multi(src.read())

        first_band = next((r.get("band") for r in res_list if r.get("band")), None)
        fig = render_spectrogram(samples, fs, focus_band=first_band)
        st.pyplot(fig)
        plt.close(fig)

        ok_res = [r for r in res_list if r["status"] == "success"]
        if ok_res:
            for r in ok_res:
                fid = r["file_id"]
                if fid not in st.session_state.rx_buffers:
                    st.session_state.rx_buffers[fid] = {
                        "total": r["total_chunks"],
                        "filename": r["filename"],
                        "chunks": {},
                    }
                st.session_state.rx_buffers[fid]["chunks"][r["chunk_idx"]] = r["chunk_data"]
            res = ok_res[-1]

            got = len(buf["chunks"])
            tot = buf["total"]
            missing = [i for i in range(1, tot + 1) if i not in buf["chunks"]]

            st.success(
                f"Packet **{res['chunk_idx']}/{tot}** verified for **{buf['filename']}** • "
                f"Sync SNR: **{res['snr_db']} dB** • ECC Repairs: **{res['repaired']}**"
            )
            st.progress(got / tot, text=f"Stream Progress: {got} of {tot} packets received")

            if missing:
                st.warning(f"Waiting for missing packet(s): **{missing}**. Select that packet number on the Sender tab and broadcast it.")
            else:
                full_compressed = b"".join(buf["chunks"][i] for i in range(1, tot + 1))
                try:
                    full_text = zlib.decompress(full_compressed).decode("utf-8")
                    st.balloons()
                    st.subheader(f"Complete File Reassembled: {buf['filename']}")
                    st.text_area("File Content", value=full_text, height=220)
                    st.download_button(
                        label=f"Download {buf['filename']}",
                        data=full_text.encode("utf-8"),
                        file_name=buf["filename"],
                        mime="text/plain",
                    )
                except Exception:
                    st.error("Decompression error on reassembled stream. Clear buffer and retry.")
        else:
            st.error(res_list[0]["error"])
