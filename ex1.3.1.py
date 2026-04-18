import numpy as np
from PIL import Image
import os, sys

def decimate_by_2(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError("decimate_by_2 requires even height and width")
    return img[0:h:2, 0:w:2].copy()

def decimate_by_factor(img: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 0 or not isinstance(factor, int):
        raise ValueError("factor must be positive integer")
    h, w = img.shape[:2]
    h2 = h - (h % factor)
    w2 = w - (w % factor)
    return img[:h2:factor, :w2:factor].copy()
def upsample_nearest_2x(img: np.ndarray) -> np.ndarray:
    return img.repeat(2, axis=0).repeat(2, axis=1)

def upsample_nearest_by_factor(img: np.ndarray, factor: int) -> np.ndarray:
    return img.repeat(factor, axis=0).repeat(factor, axis=1)

def upsample_bilinear_2x(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    c = img.shape[2] if img.ndim == 3 else 1
    arr = img.astype(np.float32)
    H2, W2 = h*2, w*2
    out = np.zeros((H2, W2, c), dtype=np.float32)
    for i2 in range(H2):
        y = i2 / 2.0
        y0 = int(np.floor(y))
        y1 = min(y0 + 1, h - 1)
        wy = y - y0
        for j2 in range(W2):
            x = j2 / 2.0
            x0 = int(np.floor(x))
            x1 = min(x0 + 1, w - 1)
            wx = x - x0
            if c == 1:
                z11 = arr[y0, x0]
                z21 = arr[y0, x1]
                z12 = arr[y1, x0]
                z22 = arr[y1, x1]
                top = (1-wx)*z11 + wx*z21
                bottom = (1-wx)*z12 + wx*z22
                out[i2, j2, 0] = (1-wy)*top + wy*bottom
            else:
                z11 = arr[y0, x0, :]
                z21 = arr[y0, x1, :]
                z12 = arr[y1, x0, :]
                z22 = arr[y1, x1, :]
                top = (1-wx)*z11 + wx*z21
                bottom = (1-wx)*z12 + wx*z22
                out[i2, j2, :] = (1-wy)*top + wy*bottom
    return np.clip(np.round(out), 0, 255).astype(np.uint8)

def upsample_bilinear_by_factor(img: np.ndarray, factor: int) -> np.ndarray:
    if factor < 2:
        raise ValueError("factor must be >= 2")
    h, w = img.shape[:2]
    c = img.shape[2] if img.ndim == 3 else 1
    arr = img.astype(np.float32)
    H2 = h * factor
    W2 = w * factor
    out = np.zeros((H2, W2, c), dtype=np.float32)
    for i2 in range(H2):
        y = i2 / factor
        y0 = int(np.floor(y))
        y1 = min(y0 + 1, h - 1)
        wy = y - y0
        for j2 in range(W2):
            x = j2 / factor
            x0 = int(np.floor(x))
            x1 = min(x0 + 1, w - 1)
            wx = x - x0
            if c == 1:
                z11 = arr[y0, x0]
                z21 = arr[y0, x1]
                z12 = arr[y1, x0]
                z22 = arr[y1, x1]
                top = (1 - wx) * z11 + wx * z21
                bottom = (1 - wx) * z12 + wx * z22
                out[i2, j2, 0] = (1 - wy) * top + wy * bottom
            else:
                z11 = arr[y0, x0, :]
                z21 = arr[y0, x1, :]
                z12 = arr[y1, x0, :]
                z22 = arr[y1, x1, :]
                top = (1 - wx) * z11 + wx * z21
                bottom = (1 - wx) * z12 + wx * z22
                out[i2, j2, :] = (1 - wy) * top + wy * bottom
    return np.clip(np.round(out), 0, 255).astype(np.uint8)

def read_png_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert('RGB'), dtype=np.uint8)

def save_png(path: str, arr: np.ndarray):
    Image.fromarray(arr).save(path)

def main():
    print("=== Sampling Part ===")
    input_file = "Lena.png"
    if not os.path.exists(input_file):
        print("Файл не найден:", input_file)
        return
    img = read_png_rgb(input_file)
    # Даунсэмплинг
    dec2 = decimate_by_2(img)
    save_png("decimated_2x.png", dec2)
    print("Сохранено: decimated_2x.png")
    decf = decimate_by_factor(img, 5)
    save_png("decimated_factor.png", decf)
    print("Сохранено: decimated_factor.png")

    # Апсемплинг
    # nearest
    up_nearest = upsample_nearest_2x(dec2)
    save_png("upsampled_nearest.png", up_nearest)
    print("Сохранено: upsampled_nearest.png")
    # factor
    up_factor = upsample_nearest_by_factor(decf, 5)
    save_png("upsampled_nearest_factor.png", up_factor)
    print("Сохранено: upsampled_nearest_factor.png")

    # bilinear
    up_bilinear = upsample_bilinear_2x(dec2)
    save_png("upsampled_bilinear.png", up_bilinear)
    print("Сохранено: upsampled_bilinear.png")
    # factor
    up_factor_bil = upsample_bilinear_by_factor(decf, 5)
    save_png("upsampled_bilinear_factor.png", up_factor)
    print("Сохранено: upsampled_bilinear_factor.png")


if __name__ == "__main__":
    main()
