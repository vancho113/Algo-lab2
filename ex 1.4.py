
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

def save_image(arr: np.ndarray, path: str):
    if not _HAS_PIL:
        return
    Image.fromarray(arr).save(path)

def split_into_blocks(img: np.ndarray, block_h: int = 8, block_w: int = 8):
    if img.ndim == 2:
        img = img[:, :, None]
    H, W, C = img.shape
    nb_h = H // block_h
    nb_w = W // block_w
    H2 = nb_h * block_h
    W2 = nb_w * block_w
    img_cropped = img[:H2, :W2, :]
    blocks = img_cropped.reshape(nb_h, block_h, nb_w, block_w, C)
    blocks = blocks.transpose(0, 2, 1, 3, 4).copy()
    return blocks

def merge_blocks(blocks: np.ndarray):
    nb_h, nb_w, block_h, block_w, C = blocks.shape
    arr = blocks.transpose(0, 2, 1, 3, 4).reshape(nb_h*block_h, nb_w*block_w, C)
    if C == 1:
        return arr[:, :, 0]
    return arr
_dct_basis_cache = {}

def dct_basis_matrix(N: int, dtype=np.float64):
    key = (N, np.dtype(dtype).name)
    if key in _dct_basis_cache:
        return _dct_basis_cache[key]
    A = np.zeros((N, N), dtype=dtype)
    factor = np.pi / (2.0 * N)
    x = np.arange(N)
    for k in range(N):
        alpha = np.sqrt(1.0 / N) if k == 0 else np.sqrt(2.0 / N)
        A[k, :] = alpha * np.cos((2*x + 1) * k * factor)
    _dct_basis_cache[key] = A
    return A

def dct2(block: np.ndarray):
    if block.ndim == 3:
        N, M, C = block.shape
    else:
        N, M = block.shape
        C = 1
        block = block[:, :, None]
    A_N = dct_basis_matrix(N)
    A_M = dct_basis_matrix(M)
    coeffs = np.zeros((N, M, C), dtype=np.float64)
    for ch in range(C):
        f = block[:, :, ch].astype(np.float64)
        coeffs[:, :, ch] = A_N @ f @ A_M.T
    if C == 1:
        return coeffs[:, :, 0]
    return coeffs

def idct2(coeffs: np.ndarray):
    if coeffs.ndim == 3:
        N, M, C = coeffs.shape
    else:
        N, M = coeffs.shape
        C = 1
        coeffs = coeffs[:, :, None]
    A_N = dct_basis_matrix(N)
    A_M = dct_basis_matrix(M)
    out = np.zeros((N, M, C), dtype=np.float64)
    for ch in range(C):
        Cmat = coeffs[:, :, ch].astype(np.float64)
        out[:, :, ch] = A_N.T @ Cmat @ A_M
    if C == 1:
        return out[:, :, 0]
    return out

def quantize_dct(coeffs: np.ndarray, q_matrix: np.ndarray):
    coeffs = np.asarray(coeffs)
    q = np.asarray(q_matrix)
    if coeffs.ndim == 2:
        coeffs_exp = coeffs[:, :, None]
    else:
        coeffs_exp = coeffs
    try:
        q_b = np.broadcast_to(q, coeffs_exp.shape)
    except Exception:
        if q.ndim == 2:
            q_b = np.broadcast_to(q[:, :, None], coeffs_exp.shape)
        else:
            raise ValueError("q_matrix shape incompatible with coeffs shape")
    with np.errstate(divide='ignore', invalid='ignore'):
        divided = coeffs_exp / q_b
    q_coeffs = np.rint(divided).astype(np.int32)
    if coeffs.ndim == 2:
        return q_coeffs[:, :, 0]
    return q_coeffs

def dequantize_dct(q_coeffs: np.ndarray, q_matrix: np.ndarray):
    q_coeffs = np.asarray(q_coeffs)
    q = np.asarray(q_matrix)
    if q_coeffs.ndim == 2:
        q_exp = q_coeffs[:, :, None]
    else:
        q_exp = q_coeffs
    try:
        q_b = np.broadcast_to(q, q_exp.shape)
    except Exception:
        if q.ndim == 2:
            q_b = np.broadcast_to(q[:, :, None], q_exp.shape)
        else:
            raise ValueError("q_matrix shape incompatible with q_coeffs shape")
    coeffs = q_exp.astype(np.float64) * q_b.astype(np.float64)
    if q_coeffs.ndim == 2:
        return coeffs[:, :, 0]
    return coeffs
def apply_quantization_to_image_blocks(dct_blocks: np.ndarray, q_matrix: np.ndarray):
    nb_h, nb_w, N, M, C = dct_blocks.shape
    q_blocks = np.zeros((nb_h, nb_w, N, M, C), dtype=np.int32)
    for i in range(nb_h):
        for j in range(nb_w):
            q_blocks[i, j] = quantize_dct(dct_blocks[i, j], q_matrix)
    return q_blocks

def dequantize_image_blocks(q_blocks: np.ndarray, q_matrix: np.ndarray):
    nb_h, nb_w, N, M, C = q_blocks.shape
    blocks = np.zeros((nb_h, nb_w, N, M, C), dtype=np.float64)
    for i in range(nb_h):
        for j in range(nb_w):
            blocks[i, j] = dequantize_dct(q_blocks[i, j], q_matrix)
    return blocks

if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "elephant.png"
    img = read_image_with_fallback(path)
    blocks = split_into_blocks(img, 8, 8)  # shape (nb_h, nb_w, 8, 8, C)
    nb_h, nb_w, N, M, C = blocks.shape
    dct_blocks = np.zeros((nb_h, nb_w, N, M, C), dtype=np.float64)   # Вычисляем DCT для каждого блока
    for i in range(nb_h):
        for j in range(nb_w):
            dct_blocks[i, j] = dct2(blocks[i, j].astype(np.float64))
    # Сохраним восстановление без квантования (прямое->обратное) и запишем файл
    rec_blocks_noq = np.zeros_like(dct_blocks, dtype=np.float64)
    for i in range(nb_h):
        for j in range(nb_w):
            rec_blocks_noq[i, j] = idct2(dct_blocks[i, j])
    rec_img_noq = merge_blocks(rec_blocks_noq)
    rec_img_noq_uint8 = np.clip(np.round(rec_img_noq), 0, 255).astype(np.uint8)
    save_image(rec_img_noq_uint8, "reconstructed.png")

    std_q = np.array([
        [16,11,10,16,24,40,51,61],
        [12,12,14,19,26,58,60,55],
        [14,13,16,24,40,57,69,56],
        [14,17,22,29,51,87,80,62],
        [18,22,37,56,68,109,103,77],
        [24,35,55,64,81,104,113,92],
        [49,64,78,87,103,121,120,101],
        [72,92,95,98,112,100,103,99]
    ], dtype=np.float64)

    q_blocks = apply_quantization_to_image_blocks(dct_blocks, std_q)
    # Нормализация (де-квантование)
    deq_blocks = dequantize_image_blocks(q_blocks, std_q)
    # Обратное ДКП для каждого блока
    rec_blocks = np.zeros_like(deq_blocks, dtype=np.float64)
    for i in range(nb_h):
        for j in range(nb_w):
            rec_blocks[i, j] = idct2(deq_blocks[i, j])
    # Сборка и сохранение результата после квантования/де-квантования
    rec_img = merge_blocks(rec_blocks)
    rec_img_uint8 = np.clip(np.round(rec_img), 0, 255).astype(np.uint8)
    save_image(rec_img_uint8, "reconstructed_quantized.png")
