import struct
import zlib
from reedsolo import RSCodec, ReedSolomonError

MAGIC = b"\xAA\x55"
ECC_SYMBOLS = 24  # Repairs up to 12 corrupted bytes per frame for long-range links
rs = RSCodec(ECC_SYMBOLS)


def encode_frame(payload: bytes) -> bytes:
    if len(payload) > 200:
        raise ValueError("Payload exceeds 200-byte single-frame limit.")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(">2sB", MAGIC, len(payload))
    raw_frame = header + payload + struct.pack(">I", crc)
    return bytes(rs.encode(raw_frame))


def decode_frame(rx_bytes: bytes) -> tuple[bool, bytes, int]:
    try:
        decoded, _, errata = rs.decode(rx_bytes)
        decoded = bytes(decoded)
    except ReedSolomonError:
        return False, b"", -1

    if len(decoded) < 7:
        return False, b"", -1

    magic, length = struct.unpack(">2sB", decoded[:3])
    if magic != MAGIC or len(decoded) < 3 + length + 4:
        return False, b"", -1

    payload = decoded[3 : 3 + length]
    (rx_crc,) = struct.unpack(">I", decoded[3 + length : 3 + length + 4])
    calc_crc = zlib.crc32(payload) & 0xFFFFFFFF

    return (rx_crc == calc_crc), payload, len(errata)
