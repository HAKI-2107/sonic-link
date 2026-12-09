import io
import json
import socket
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np

from src.protocol import encode_frame, decode_frame
from src.dsp import FS, modulate_fsk, demodulate_fsk

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>sonic-link Mobile Receiver</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; padding: 20px; max-width: 480px; margin: auto; }
  h2 { color: #58a6ff; margin-bottom: 4px; }
  p.sub { color: #8b949e; font-size: 14px; margin-top: 0; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 16px; margin-top: 16px; }
  button { width: 100%; padding: 14px; font-size: 16px; font-weight: 600; border: none; border-radius: 8px; cursor: pointer; background: #238636; color: white; }
  button:disabled { background: #30363d; color: #8b949e; }
  input { width: 100%; box-sizing: border-box; padding: 12px; border-radius: 8px; border: 1px solid #30363d; background: #0d1117; color: #fff; font-size: 15px; margin-bottom: 10px; }
  .btn-tx { background: #1f6feb; }
  #out { margin-top: 12px; font-family: monospace; white-space: pre-wrap; color: #3fb950; font-size: 15px; }
</style>
</head>
<body>
  <h2>sonic-link Mobile</h2>
  <p class="sub">Acoustic Air-Gap Transceiver (4-FSK + RS-FEC)</p>

  <div class="card">
    <button id="rxBtn" onclick="listen()">Listen for Laptop Audio (8s)</button>
    <div id="out">Ready. Tap Listen, then run tx on your laptop.</div>
  </div>

  <div class="card">
    <input id="msgInput" placeholder="Type custom message to play from phone..." />
    <button class="btn-tx" onclick="transmit()">Play Acoustic Message from Phone</button>
  </div>

<script>
async function listen() {
  const btn = document.getElementById('rxBtn');
  const out = document.getElementById('out');
  btn.disabled = true;
  out.style.color = '#d29922';
  out.textContent = 'Requesting microphone...';

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
    });
    const ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 44100 });
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const chunks = [];

    proc.onaudioprocess = e => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    src.connect(proc);
    proc.connect(ctx.destination);

    out.textContent = 'Listening for 8 seconds... Play tx on laptop now!';
    await new Promise(r => setTimeout(r, 8000));

    proc.disconnect();
    src.disconnect();
    stream.getTracks().forEach(t => t.stop());

    const total = chunks.reduce((a, c) => a + c.length, 0);
    const samples = new Float32Array(total);
    let offset = 0;
    for (const c of chunks) { samples.set(c, offset); offset += c.length; }

    out.textContent = 'Demodulating 4-FSK + Reed-Solomon FEC...';
    const res = await fetch('/decode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: samples.buffer
    });
    const data = await res.json();
    if (data.valid) {
      out.style.color = '#3fb950';
      out.textContent = `RECEIVED (CRC-32 OK | RS Fixes: ${data.fixes}):\n${data.message}`;
    } else {
      out.style.color = '#f85149';
      out.textContent = 'No valid frame heard. Turn up laptop volume and retry.';
    }
  } catch (err) {
    out.style.color = '#f85149';
    out.textContent = 'Mic error (Chrome requires HTTPS or chrome://flags insecure origin): ' + err;
  }
  btn.disabled = false;
}

async function transmit() {
  const msg = document.getElementById('msgInput').value || 'Hello from Mobile!';
  const audio = new Audio('/encode?msg=' + encodeURIComponent(msg));
  audio.play();
}
</script>
</body>
</html>
"""


def get_local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


class BridgeHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        elif self.path.startswith("/encode?msg="):
            from urllib.parse import unquote
            msg = unquote(self.path.split("msg=", 1)[1])
            wav_data = modulate_fsk(encode_frame(msg.encode("utf-8")))
            pcm16 = (np.clip(wav_data, -1.0, 1.0) * 32767).astype(np.int16)

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(FS)
                wf.writeframes(pcm16.tobytes())

            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.end_headers()
            self.wfile.write(buf.getvalue())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/decode":
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length)
            samples = np.frombuffer(raw, dtype=np.float32)

            rx_bytes, _ = demodulate_fsk(samples)
            result = {"valid": False, "message": "", "fixes": 0}
            for frame_len in range(31, len(rx_bytes) + 1):
                valid, payload, fixes = decode_frame(rx_bytes[:frame_len])
                if valid:
                    result = {
                        "valid": True,
                        "message": payload.decode("utf-8", errors="replace"),
                        "fixes": fixes,
                    }
                    break

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode("utf-8"))


if __name__ == "__main__":
    ip = get_local_ip()
    port = 8080
    print(f"\n[sonic-link Mobile Bridge] Open on your phone: http://{ip}:{port}\n")
    HTTPServer(("0.0.0.0", port), BridgeHandler).serve_forever()
