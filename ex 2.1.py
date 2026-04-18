import numpy as np
try:
    from PIL import Image
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False

def read_image_with_fallback(path: str):
    if _HAS_PIL:
        try:
            img = Image.open(path)
            img = img.convert('RGB')
            return np.array(img, dtype=np.uint8)
        except Exception:
            pass
    return (np.random.rand(16, 24, 3) * 255).astype(np.uint8)

def save_image_if_possible(arr: np.ndarray, path: str):
    if not _HAS_PIL:
        return
    Image.fromarray(arr).save(path)
def _ensure_3d(img):
    if img.ndim == 2:
        return img[:, :, None], True
    return img, False

def _finalize_out(out, was_gray):
    if was_gray:
        return out[:, :, 0]
    return out

def resize_via_bilinear_nodes(img: np.ndarray, out_h: int, out_w: int, method: str = "bilinear") -> np.ndarray:
    if out_h <= 0 or out_w <= 0:
      raise ValueError("out_h и out_w должны быть положительными целыми числами")
    img_in, was_gray = _ensure_3d(img)
    H, W, C = img_in.shape
    img_f = img_in.astype(np.float64)
    scale_x = W / out_w
    scale_y = H / out_h
    xs = (np.arange(out_w) + 0.5) * scale_x - 0.5
    ys = (np.arange(out_h) + 0.5) * scale_y - 0.5
    if method == "nearest":
        x_nearest = np.clip(np.rint(xs).astype(int), 0, W - 1)
        y_nearest = np.clip(np.rint(ys).astype(int), 0, H - 1)
        yy, xx = np.meshgrid(y_nearest, x_nearest, indexing='ij')
        out = img_f[yy, xx]
        out = np.clip(np.round(out), 0, 255).astype(np.uint8)
        return _finalize_out(out, was_gray)
    # bilinear
    x_grid, y_grid = np.meshgrid(xs, ys)
    x0 = np.floor(x_grid).astype(int)
    y0 = np.floor(y_grid).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1
    x0 = np.clip(x0, 0, W - 1)
    x1 = np.clip(x1, 0, W - 1)
    y0 = np.clip(y0, 0, H - 1)
    y1 = np.clip(y1, 0, H - 1)
    wx = x_grid - x0
    wy = y_grid - y0
    w00 = (1 - wx) * (1 - wy)
    w10 = wx * (1 - wy)
    w01 = (1 - wx) * wy
    w11 = wx * wy
    out = np.zeros((out_h, out_w, C), dtype=np.float64)
    for ch in range(C):
        channel = img_f[:, :, ch]
        v00 = channel[y0, x0]
        v10 = channel[y0, x1]
        v01 = channel[y1, x0]
        v11 = channel[y1, x1]
        out[:, :, ch] = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11

    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return _finalize_out(out, was_gray)

def main():
    input_path = "elephant_pillow.png"          # путь к входному изображению
    output_path = "resized.png"      # путь для сохранения результата
    out_width = 800                  # желаемая ширина выходного изображения (px)
    out_height = 600                 # желаемая высота выходного изображения (px)
    method = "nearest"              # "bilinear" или "nearest"
    img = read_image_with_fallback(input_path)
    out = resize_via_bilinear_nodes(img, out_height, out_width, method=method)
    save_image_if_possible(out, output_path)
if __name__ == "__main__":
    main()
