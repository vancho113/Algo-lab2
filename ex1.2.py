import os
import sys
import numpy as np
from PIL import Image

_KR = 0.299
_KG = 0.587
_KB = 0.114
_D = 1.772   # для Cb
_E = 1.402   # для Cr
def rgb_to_ycbcr(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float32)
    R = arr[..., 0]
    G = arr[..., 1]
    B = arr[..., 2]
    Y  = _KR * R + _KG * G + _KB * B
    Cb = (B - Y) / _D + 128.0
    Cr = (R - Y) / _E + 128.0
    out = np.stack([Y, Cb, Cr], axis=-1)
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return out
def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    arr = ycbcr.astype(np.float32)
    Y  = arr[..., 0]
    Cb = arr[..., 1] - 128.0
    Cr = arr[..., 2] - 128.0
    R = Y + _E * Cr
    B = Y + _D * Cb
    G = Y - (_KR * _E / _KG) * Cr - (_KB * _D / _KG) * Cb
    out = np.stack([R, G, B], axis=-1)
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return out

def make_raw_header_str(img_type: str, width: int, height: int, color_space: str) -> str:

    return f"type:{img_type};size:{width}x{height};color_space:{color_space};\n"
def write_raw_with_header(path_out: str, header_str: str, pixel_bytes: bytes):
    with open(path_out, 'wb') as f:
        f.write(header_str.encode('utf-8'))
        f.write(pixel_bytes)

def read_png_as_rgb_array(path: str) -> np.ndarray:

    img = Image.open(path).convert('RGB')
    return np.array(img, dtype=np.uint8)
def save_array_as_png_rgb(path: str, arr: np.ndarray):

    Image.fromarray(arr, mode='RGB').save(path, format='PNG')
def save_ycbcr_png(path: str, ycbcr_arr: np.ndarray):
    save_array_as_png_rgb(path, ycbcr_arr)
def ycbcr_array_to_raw_bytes(ycbcr_arr: np.ndarray) -> bytes:
    return ycbcr_arr.tobytes()
def test_roundtrip_and_report(original_rgb: np.ndarray, ycbcr_arr: np.ndarray):
    recon_rgb = ycbcr_to_rgb(ycbcr_arr)
    diff = np.abs(original_rgb.astype(int) - recon_rgb.astype(int))
    max_err = int(diff.max())
    mean_err = float(diff.mean())
    return recon_rgb, max_err, mean_err
if __name__ == "__main__":
    INPUT_PNG = "Lena.png"                # <- входной PNG (любой)
    OUTPUT_YCBCR_PNG = "Lena_ycbcr.png"   # <- PNG с YCbCr-каналами
    OUTPUT_RAW = "Lena_ycbcr.raw"         # <- RAW: метаданные + бинарные YCbCr байты
    OUTPUT_RECON_RGB_PNG = "Lena_recon.png"  # <- для проверки обратного преобразования
    if not os.path.exists(INPUT_PNG):
        print(f"Input PNG not found: {INPUT_PNG}")
        sys.exit(1)
    rgb = read_png_as_rgb_array(INPUT_PNG)
    h, w, _ = rgb.shape
    ycbcr = rgb_to_ycbcr(rgb)
    save_ycbcr_png(OUTPUT_YCBCR_PNG, ycbcr)
    print("Saved YCbCr PNG to", OUTPUT_YCBCR_PNG)
    colorspace_label = "YCbCr_BT.601_full"
    header = make_raw_header_str("YCbCr", w, h, colorspace_label)
    raw_bytes = ycbcr_array_to_raw_bytes(ycbcr)
    write_raw_with_header(OUTPUT_RAW, header, raw_bytes)
    print("Saved RAW with header to", OUTPUT_RAW)
    print("Header:", header)
    recon_rgb, max_err, mean_err = test_roundtrip_and_report(rgb, ycbcr)
    save_array_as_png_rgb(OUTPUT_RECON_RGB_PNG, recon_rgb)
    print(f"Roundtrip errors: max={max_err}, mean={mean_err:.4f}")
    print("Saved reconstructed RGB PNG to", OUTPUT_RECON_RGB_PNG)
