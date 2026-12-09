import argparse
import numpy as np
import sounddevice as sd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.protocol import encode_frame, decode_frame
from src.dsp import FS, modulate, demodulate

console = Console()


def add_awgn(signal: np.ndarray, snr_db: float) -> np.ndarray:
    sig_power = np.mean(signal**2)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), size=signal.shape)
    return (signal + noise).astype(np.float32)


def render_telemetry(tx_msg: str, frame: bytes, rx_msg: bytes, valid: bool, fec_fixes: int, snrs: list[float]):
    table = Table(title="sonic-link Acoustic Telemetry", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value")

    avg_snr = float(np.mean(snrs)) if snrs else 0.0
    status = "[bold green]PASS (CRC-32 Verified)[/]" if valid else "[bold red]FAIL (Frame Corrupted)[/]"

    table.add_row("Channel Status", status)
    table.add_row("Encoded Frame Size", f"{len(frame)} bytes (incl. 16B RS-FEC)")
    table.add_row("Mean Tone SNR", f"{avg_snr:.2f} dB")
    table.add_row("RS-FEC Byte Corrections", str(fec_fixes))
    table.add_row("Decoded Payload", rx_msg.decode("utf-8", errors="replace"))

    console.print(table)


def cmd_loopback(args):
    raw_bytes = args.message.encode("utf-8")
    frame = encode_frame(raw_bytes)
    tx_wav = modulate(frame)

    lead_silence = np.zeros(int(FS * 0.25), dtype=np.float32)
    channel_wav = add_awgn(np.concatenate([lead_silence, tx_wav, lead_silence]), args.snr)

    rx_bytes, snrs = demodulate(channel_wav, max_bytes=len(frame))
    valid, payload, fec_fixes = decode_frame(rx_bytes[: len(frame)])
    render_telemetry(args.message, frame, payload, valid, fec_fixes, snrs)


def cmd_tx(args):
    frame = encode_frame(args.message.encode("utf-8"))
    wav = modulate(frame)
    console.print(Panel(f"Transmitting [bold]{len(frame)} bytes[/] ({len(wav)/FS:.2f}s) over audio...", style="cyan"))
    sd.play(wav, samplerate=FS, blocking=True)
    console.print("[green]Transmission complete.[/]")


def cmd_rx(args):
    console.print(Panel(f"Listening on microphone for [bold]{args.duration}s[/]...", style="yellow"))
    recording = sd.rec(int(args.duration * FS), samplerate=FS, channels=1, dtype="float32")
    sd.wait()
    rx_audio = recording.flatten()

    rx_bytes, snrs = demodulate(rx_audio)
    for length in range(23, len(rx_bytes) + 1):
        valid, payload, fec_fixes = decode_frame(rx_bytes[:length])
        if valid:
            render_telemetry("", rx_bytes[:length], payload, True, fec_fixes, snrs[: length * 4])
            return
    console.print("[bold red]No valid acoustic frame detected.[/]")


def main():
    parser = argparse.ArgumentParser(prog="sonic-link", description="Acoustic MFSK Air-Gap Modem")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_loop = sub.add_parser("loopback", help="Test modem over simulated noisy channel")
    p_loop.add_argument("message", help="Text payload to transmit")
    p_loop.add_argument("--snr", type=float, default=12.0, help="Simulated channel SNR in dB")
    p_loop.set_defaults(func=cmd_loopback)

    p_tx = sub.add_parser("tx", help="Transmit message over speakers")
    p_tx.add_argument("message", help="Text payload to transmit")
    p_tx.set_defaults(func=cmd_tx)

    p_rx = sub.add_parser("rx", help="Listen and decode message from microphone")
    p_rx.add_argument("--duration", type=float, default=8.0, help="Recording window in seconds")
    p_rx.set_defaults(func=cmd_rx)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
