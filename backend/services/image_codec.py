"""Codec citra ringan tanpa dependensi wajib eksternal (mendukung PNG murni + PIL opsional)."""

from __future__ import annotations

import io
import struct
import zlib
from typing import Tuple

import numpy as np

try:
    from PIL import Image  # type: ignore
    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore
    HAS_PIL = False


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _decode_png_pure(raw_bytes: bytes) -> np.ndarray:
    """Dekoder PNG 8-bit non-interlaced murni (color types 0, 2, 3, 4, 6) berbasis zlib + NumPy."""
    if not raw_bytes.startswith(PNG_SIGNATURE):
        raise ValueError("Format PNG tidak valid.")

    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_chunks = []
    palette = None

    while pos + 8 <= len(raw_bytes):
        length = struct.unpack(">I", raw_bytes[pos : pos + 4])[0]
        chunk_type = raw_bytes[pos + 4 : pos + 8]
        chunk_data = raw_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length

        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if comp != 0 or filt != 0:
                raise ValueError("Metode kompresi/filter PNG tidak didukung.")
            if bit_depth != 8:
                raise ValueError(f"Bit depth PNG {bit_depth} membutuhkan Pillow; gunakan PNG 8-bit.")
            if interlace != 0:
                raise ValueError("PNG interlaced membutuhkan Pillow; gunakan PNG non-interlaced.")
        elif chunk_type == b"PLTE":
            palette = np.frombuffer(chunk_data, dtype=np.uint8).reshape(-1, 3)
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if width <= 0 or height <= 0 or not idat_chunks:
        raise ValueError("Data gambar PNG kosong atau rusak.")

    channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_map:
        raise ValueError(f"Color type PNG {color_type} tidak didukung.")

    bpp = channels_map[color_type]
    raw_scanlines = zlib.decompress(b"".join(idat_chunks))
    stride = width * bpp
    expected_len = height * (stride + 1)
    if len(raw_scanlines) < expected_len:
        raise ValueError("Ukuran data IDAT PNG tidak sesuai dimensi IHDR.")

    out = np.zeros((height, stride), dtype=np.uint8)
    prev_row = np.zeros(stride, dtype=np.uint8)

    idx = 0
    for y in range(height):
        filter_type = raw_scanlines[idx]
        idx += 1
        scan = np.frombuffer(raw_scanlines, dtype=np.uint8, count=stride, offset=idx)
        idx += stride

        if filter_type == 0:
            recon = scan.copy()
        elif filter_type == 1:
            recon = scan.copy()
            for i in range(bpp, stride):
                recon[i] = (int(recon[i]) + int(recon[i - bpp])) & 0xFF
        elif filter_type == 2:
            recon = ((scan.astype(np.uint16) + prev_row.astype(np.uint16)) & 0xFF).astype(np.uint8)
        elif filter_type == 3:
            recon = scan.copy()
            for i in range(stride):
                left = int(recon[i - bpp]) if i >= bpp else 0
                up = int(prev_row[i])
                recon[i] = (int(scan[i]) + ((left + up) >> 1)) & 0xFF
        elif filter_type == 4:
            recon = scan.copy()
            for i in range(stride):
                a = int(recon[i - bpp]) if i >= bpp else 0
                b = int(prev_row[i])
                c = int(prev_row[i - bpp]) if i >= bpp else 0
                recon[i] = (int(scan[i]) + _paeth_predictor(a, b, c)) & 0xFF
        else:
            raise ValueError(f"Tipe filter PNG tidak dikenal: {filter_type}")

        out[y] = recon
        prev_row = recon

    if color_type == 2:
        return out.reshape(height, width, 3)
    if color_type == 6:
        return out.reshape(height, width, 4)[:, :, :3].copy()
    if color_type == 0:
        gray = out.reshape(height, width, 1)
        return np.repeat(gray, 3, axis=2)
    if color_type == 4:
        gray = out.reshape(height, width, 2)[:, :, :1]
        return np.repeat(gray, 3, axis=2)
    if color_type == 3:
        if palette is None:
            raise ValueError("PNG indexed tidak memiliki tabel warna PLTE.")
        indices = out.reshape(height, width)
        return palette[indices]

    raise ValueError("Format warna PNG tidak didukung.")


def decode_image_rgb(raw_bytes: bytes) -> Tuple[np.ndarray, int, int]:
    """Memuat bytes gambar menjadi array RGB uint8 (H, W, 3) beserta dimensi asal."""
    if raw_bytes.startswith(PNG_SIGNATURE):
        try:
            rgb = _decode_png_pure(raw_bytes)
            h, w, _ = rgb.shape
            return rgb, w, h
        except ValueError:
            if not HAS_PIL:
                raise

    if HAS_PIL and Image is not None:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_img = img.convert("RGB")
            w, h = rgb_img.size
            arr = np.asarray(rgb_img, dtype=np.uint8)
            return arr, w, h

    raise ValueError(
        "Format gambar non-PNG membutuhkan paket opsional Pillow atau pra-optimasi dari browser."
    )


def encode_png_rgb(rgb: np.ndarray) -> bytes:
    """Meng-encode array RGB uint8 (H, W, 3) menjadi bytes PNG terkompresi tanpa Pillow."""
    h, w, c = rgb.shape
    if c != 3:
        raise ValueError("encode_png_rgb membutuhkan array dengan 3 channel RGB.")

    # Gunakan filter Sub (1) atau None (0) untuk ukuran hemat dan kecepatan tinggi
    raw = np.empty((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = rgb.reshape(h, w * 3)
    compressed = zlib.compress(raw.tobytes(), level=6)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return PNG_SIGNATURE + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")


def resize_rgb_bilinear(rgb: np.ndarray, max_dim: int) -> np.ndarray:
    """Mengubah ukuran array RGB agar sisi terpanjang <= max_dim menggunakan interpolasi bilinear NumPy."""
    h, w, _ = rgb.shape
    if max(h, w) <= max_dim:
        return rgb

    scale = max_dim / float(max(h, w))
    new_h = max(16, int(round(h * scale)))
    new_w = max(16, int(round(w * scale)))

    y_coords = np.linspace(0, h - 1, new_h, dtype=np.float32)
    x_coords = np.linspace(0, w - 1, new_w, dtype=np.float32)

    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)

    wy = (y_coords - y0)[:, None, None]
    wx = (x_coords - x0)[None, :, None]

    top = (1.0 - wx) * rgb[y0][:, x0] + wx * rgb[y0][:, x1]
    bottom = (1.0 - wx) * rgb[y1][:, x0] + wx * rgb[y1][:, x1]
    out = (1.0 - wy) * top + wy * bottom
    return np.clip(out, 0, 255).astype(np.uint8)
