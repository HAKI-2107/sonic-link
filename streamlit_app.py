import zlib
import struct
import streamlit as st
import streamlit.components.v1 as components

try:
    from reedsolo import RSCodec
    HAS_RS = True
except ImportError:
    HAS_RS = False

st.set_page_config(page_title="sonic-link | Acoustic 4-FSK Modem", layout="wide")
st.title("sonic-link — Acoustic 4-FSK / Reed-Solomon Transceiver")
st.caption("Browser Web Audio API Acoustic Modem • 1200–2400 Hz 4-FSK • Framing & FEC Inspector")

def build_frame(payload: bytes, nsym: int = 8) -> dict:
    preamble = b"\xAA\xAA\x55\x2D\xD4"
    length = struct.pack(">H", len(payload))
    crc = struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)
    body = length + payload + crc
    if HAS_RS:
        fec_body = bytes(RSCodec(nsym).encode(body))
    else:
        fec_body = body
    frame = preamble + fec_body
    return {
        "frame_bytes": frame,
        "hex": frame.hex(" ").upper(),
        "total_bytes": len(frame),
        "rs_enabled": HAS_RS,
        "nsym": nsym if HAS_RS else 0
    }

tab_modem, tab_inspect = st.tabs(["Web Audio 4-FSK Transceiver", "Packet Framing & Reed-Solomon FEC Inspector"])

with tab_modem:
    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    baud_rate = col_cfg1.selectbox("Symbol Rate (Baud)", [10, 20, 40, 50], index=1)
    base_freq = col_cfg2.selectbox("Base Carrier Frequency (Hz)", [1200, 1600, 2000], index=0)
    freq_step = col_cfg3.selectbox("4-FSK Tone Spacing (Hz)", [300, 400, 500], index=1)

    f0, f1, f2, f3 = base_freq, base_freq + freq_step, base_freq + 2 * freq_step, base_freq + 3 * freq_step
    st.info(
        f"**Active 4-FSK Constellation:** `00` → **{f0} Hz**  |  `01` → **{f1} Hz**  |  `10` → **{f2} Hz**  |  `11` → **{f3} Hz**  "
        f"({baud_rate} symbols/sec = **{baud_rate * 2} bps** raw acoustic throughput)"
    )

    html_transceiver = f"""
    <div style="font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0e1117; color: #e6edf3; padding: 18px; border-radius: 10px; border: 1px solid #30363d;">
      <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 18px;">
        <div style="background: #161b22; padding: 14px; border-radius: 8px; border: 1px solid #21262d;">
          <h4 style="margin-top: 0; color: #58a6ff;">TX — Acoustic 4-FSK Modulator (Speaker)</h4>
          <textarea id="txInput" rows="3" style="width: 100%; background: #0d1117; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 8px; font-family: inherit;">HELLO FROM SONIC-LINK 4-FSK</textarea>
          <div style="margin-top: 10px; display: flex; gap: 10px; align-items: center;">
            <button onclick="transmitFSK()" style="background: #238636; color: #fff; border: none; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-weight: bold;">Transmit Acoustic Burst</button>
            <span id="txStatus" style="font-size: 12px; color: #8b949e;">Idle</span>
          </div>
        </div>

        <div style="background: #161b22; padding: 14px; border-radius: 8px; border: 1px solid #21262d;">
          <h4 style="margin-top: 0; color: #3fb950;">RX — Live Microphone Goertzel / FFT Demodulator</h4>
          <div style="display: flex; gap: 10px; align-items: center; margin-bottom: 10px;">
            <button onclick="startRx()" style="background: #1f6feb; color: #fff; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: bold;">Listen (Mic)</button>
            <button onclick="stopRx()" style="background: #da3633; color: #fff; border: none; padding: 8px 14px; border-radius: 6px; cursor: pointer;">Stop</button>
            <span id="rxStatus" style="font-size: 12px; color: #8b949e;">Receiver stopped</span>
          </div>
          <div id="rxOutput" style="min-height: 54px; background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 8px; color: #7ee787; word-break: break-all;"></div>
        </div>
      </div>
      <canvas id="specCanvas" width="900" height="110" style="width: 100%; height: 110px; margin-top: 14px; background: #0d1117; border-radius: 6px; border: 1px solid #21262d;"></canvas>
    </div>

    <script>
      const FREQS = [{f0}, {f1}, {f2}, {f3}];
      const BAUD = {baud_rate};
      const SYM_DUR = 1.0 / BAUD;
      let rxStream = null, rxCtx = null, rxTimer = null, animId = null;

      function encodeFrameBytes(str) {{
        const enc = new TextEncoder().encode(str);
        const frame = new Uint8Array(4 + enc.length);
        frame[0] = 0xAA; // Preamble sync
        frame[1] = 0x55; // Start delimiter
        frame[2] = enc.length;
        frame.set(enc, 3);
        let xor = 0;
        for (let b of enc) xor ^= b;
        frame[3 + enc.length] = xor;
        return frame;
      }}

      function bytesToDibits(bytes) {{
        const dibits = [];
        for (let b of bytes) {{
          dibits.push((b >> 6) & 3, (b >> 4) & 3, (b >> 2) & 3, b & 3);
        }}
        return dibits;
      }}

      function transmitFSK() {{
        const msg = document.getElementById("txInput").value || "";
        if (!msg) return;
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const ctx = new AudioCtx();
        const frame = encodeFrameBytes(msg);
        const dibits = bytesToDibits(frame);

        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        gain.gain.setValueAtTime(0.001, ctx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.75, ctx.currentTime + 0.02);

        let t = ctx.currentTime + 0.03;
        for (let d of dibits) {{
          osc.frequency.setValueAtTime(FREQS[d], t);
          t += SYM_DUR;
        }}
        gain.gain.setValueAtTime(0.75, t);
        gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.03);

        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start();
        osc.stop(t + 0.04);

        document.getElementById("txStatus").innerText = `Transmitting ${{frame.length}}B (${{dibits.length}} symbols, ${{(dibits.length * SYM_DUR).toFixed(2)}}s)...`;
        osc.onended = () => {{
          document.getElementById("txStatus").innerText = "Burst complete";
          ctx.close();
        }};
      }}

      async function startRx() {{
        if (rxCtx) return;
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        rxCtx = new AudioCtx();
        rxStream = await navigator.mediaDevices.getUserMedia({{ audio: {{ echoCancellation: false, noiseSuppression: false, autoGainControl: false }} }});
        const src = rxCtx.createMediaStreamSource(rxStream);
        const analyser = rxCtx.createAnalyser();
        analyser.fftSize = 2048;
        src.connect(analyser);

        const bins = new Float32Array(analyser.frequencyBinCount);
        const binHz = rxCtx.sampleRate / analyser.fftSize;
        const canvas = document.getElementById("specCanvas");
        const c2d = canvas.getContext("2d");

        function draw() {{
          analyser.getFloatFrequencyData(bins);
          c2d.fillStyle = "#0d1117";
          c2d.fillRect(0, 0, canvas.width, canvas.height);
          const maxBin = Math.min(bins.length, Math.ceil(3200 / binHz));
          const barW = canvas.width / maxBin;
          for (let i = 0; i < maxBin; i++) {{
            const h = Math.max(2, (bins[i] + 120) * 1.1);
            c2d.fillStyle = "#388bfd";
            c2d.fillRect(i * barW, canvas.height - h, Math.max(1, barW - 1), h);
          }}
          animId = requestAnimationFrame(draw);
        }}
        draw();

        let dibitBuf = [];
        document.getElementById("rxStatus").innerText = "Listening on microphone...";
        rxTimer = setInterval(() => {{
          analyser.getFloatFrequencyData(bins);
          let bestIdx = 0, bestDb = -999;
          for (let i = 0; i < 4; i++) {{
            const b = Math.round(FREQS[i] / binHz);
            const power = Math.max(bins[b - 1] || -999, bins[b] || -999, bins[b + 1] || -999);
            if (power > bestDb) {{ bestDb = power; bestIdx = i; }}
          }}
          if (bestDb > -68) {{
            dibitBuf.push(bestIdx);
            if (dibitBuf.length >= 4) {{
              const byteVal = (dibitBuf[0] << 6) | (dibitBuf[1] << 4) | (dibitBuf[2] << 2) | dibitBuf[3];
              dibitBuf = [];
              if (byteVal >= 32 && byteVal <= 126) {{
                document.getElementById("rxOutput").innerText += String.fromCharCode(byteVal);
              }}
            }}
          }}
        }}, Math.round(SYM_DUR * 1000));
      }}

      function stopRx() {{
        if (rxTimer) clearInterval(rxTimer);
        if (animId) cancelAnimationFrame(animId);
        if (rxStream) rxStream.getTracks().forEach(t => t.stop());
        if (rxCtx) rxCtx.close();
        rxTimer = null; rxStream = null; rxCtx = null;
        document.getElementById("rxStatus").innerText = "Receiver stopped";
      }}
    </script>
    """
    components.html(html_transceiver, height=340)

with tab_inspect:
    st.subheader("Frame Encoder & Reed-Solomon Error Correction Preview")
    msg_in = st.text_input("Payload Text", value="SOS: Node-04 telemetry online")
    nsym_val = st.slider("Reed-Solomon Parity Symbols (ECC Bytes)", min_value=2, max_value=16, value=8, step=2)

    pkt = build_frame(msg_in.encode("utf-8"), nsym=nsym_val)
    m1, m2, m3 = st.columns(3)
    m1.metric("Encoded Frame Size", f"{pkt['total_bytes']} bytes")
    m2.metric("Reed-Solomon FEC", f"RS(n, k) +{pkt['nsym']} parity" if pkt["rs_enabled"] else "CRC-32 Only (install reedsolo)")
    m3.metric("Max Correctable Byte Errors", f"{pkt['nsym'] // 2} bytes")

    st.code(pkt["hex"], language="text")
