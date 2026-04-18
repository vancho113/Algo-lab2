import numpy as np
import math
import pickle
from typing import Any, List, Tuple, Sequence, Dict, Optional
try:
    from PIL import Image
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False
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

def zigzag(matrix: Sequence[Sequence[Any]]) -> List[Any]:
    arr = np.asarray(matrix)
    if arr.ndim != 2:
        raise ValueError("Входная матрица должна быть двумерной")
    N, M = arr.shape
    result = []
    for s in range(N + M - 1):
        i_min = max(0, s - (M - 1))
        i_max = min(N - 1, s)
        indices_i = list(range(i_min, i_max + 1))
        if s % 2 == 0:
            indices_i = indices_i[::-1]
        for i in indices_i:
            j = s - i
            result.append(arr[i, j].item() if isinstance(arr[i, j], np.generic) else arr[i, j])
    return result

def inverse_zigzag(arr1d: Sequence, N: int = 8, M: int = 8):
    out = np.zeros((N, M), dtype=np.int32 if isinstance(arr1d[0], (int, np.integer)) else np.float64)
    idx = 0
    for s in range(N + M - 1):
        i_min = max(0, s - (M - 1))
        i_max = min(N - 1, s)
        indices_i = list(range(i_min, i_max + 1))
        if s % 2 == 0:
            indices_i = indices_i[::-1]
        for i in indices_i:
            j = s - i
            out[i, j] = arr1d[idx]
            idx += 1
    return out

def dc_diff_encode(dc_list: Sequence[float]) -> List[float]:
    diffs = []
    prev = 0
    for dc in dc_list:
        diffs.append(int(dc - prev))
        prev = dc
    return diffs

def rle_encode_ac(ac63: Sequence[int]) -> List[Tuple[int, int]]:
    if len(ac63) != 63:
        raise ValueError("Ожидается ровно 63 AC коэффициента")
    out: List[Tuple[int, int]] = []
    run = 0
    n = len(ac63)
    i = 0
    while i < n:
        val = int(ac63[i])
        if val == 0:
            run += 1
            i += 1
            if i == n:
                out.append((0, 0))  # EOB
                break
            continue
        else:
            while run > 15:
                out.append((15, 0))  # ZRL
                run -= 16
            out.append((run, val))
            run = 0
            i += 1
    return out

def category_and_bits(val: int) -> Tuple[int, str]:
    v = int(val)
    if v == 0:
        return 0, ""
    a = abs(v)
    cat = int(math.floor(math.log2(a))) + 1
    if v > 0:
        bits = format(a, 'b').rjust(cat, '0')
    else:
        code = v + (1 << cat) - 1
        bits = format(code & ((1 << cat) - 1), 'b').rjust(cat, '0')
    return cat, bits

BITS_DC_LUMINANCE = [0,1,5,1,1,1,1,1,1,1,1,1]  # sum = 15
HUFFVAL_DC_LUMINANCE = list(range(sum(BITS_DC_LUMINANCE)))  # 0..14

BITS_AC_LUMINANCE = [
    0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,125
]
HUFFVAL_AC_LUMINANCE = [
    1,2,3,0,4,17,5,18,33,49,65,6,19,81,97,7,
    34,113,20,50,129,145,161,8,35,66,177,193,21,82,
    209,240,36,51,98,114,130,9,10,22,23,24,25,26,37,
    38,39,40,41,42,52,53,54,55,56,57,58,67,68,69,70,
    71,72,73,74,83,84,85,86,87,88,89,90,99,100,101,102,
    103,104,105,106,115,116,117,118,119,120,121,122,131,
    132,133,134,135,136,137,138,146,147,148,149,150,151,
    152,153,154,162,163,164,165,166,167,168,169,170,178,
    179,180,181,182,183,184,185,186,194,195,196,197,198,
    199,200,201,202,210,211,212,213,214,215,216,217,218,
    225,226,227,228,229,230,231,232,233,234,241,242,243,
    244,245,246,247,248,249,250
]

def build_huffman_table(bits: Sequence[int], huffval: Sequence[int]) -> Dict[int, str]:
    huffsize = []
    for i, cnt in enumerate(bits):
        length = i + 1
        for _ in range(cnt):
            huffsize.append(length)
    huffcode = []
    code = 0
    si_prev = 0
    for si in huffsize:
        if si != si_prev:
            code <<= (si - si_prev)
            si_prev = si
        huffcode.append(code)
        code += 1
    if len(huffval) != len(huffcode):
        raise ValueError("huffval length does not match generated codes length")
    table: Dict[int, str] = {}
    for sym, c, s in zip(huffval, huffcode, huffsize):
        bitstr = format(c, 'b').rjust(s, '0')
        table[int(sym)] = bitstr
    return table

DC_LUMINANCE_HUFF = build_huffman_table(BITS_DC_LUMINANCE, HUFFVAL_DC_LUMINANCE)
AC_LUMINANCE_HUFF = build_huffman_table(BITS_AC_LUMINANCE, HUFFVAL_AC_LUMINANCE)
def build_reverse_huff_map(huff_table: Dict[int,str]) -> Dict[str,int]:
    return {v: k for k, v in huff_table.items()}

DC_LUMINANCE_HUFF_REV = build_reverse_huff_map(DC_LUMINANCE_HUFF)
AC_LUMINANCE_HUFF_REV = build_reverse_huff_map(AC_LUMINANCE_HUFF)

def adapt_quant_table(q_matrix: np.ndarray, quality: int) -> np.ndarray:
    q = np.asarray(q_matrix, dtype=np.float64)
    Q = int(quality)
    if Q < 1:
        Q = 1
    if Q > 100:
        Q = 100
    if Q < 50:
        S = 5000.0 / Q
    else:
        S = 200.0 - 2.0 * Q
    scaled = np.ceil((q * S) / 100.0).astype(np.int32)
    scaled = np.clip(scaled, 1, 255)
    return scaled
STD_Q_LUMA = np.array([
    [16,11,10,16,24,40,51,61],
    [12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56],
    [14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77],
    [24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101],
    [72,92,95,98,112,100,103,99]
], dtype=np.int32)
STD_Q_CHROMA = STD_Q_LUMA.copy()
def bits_to_bytes(bitstr: str) -> bytes:
    if len(bitstr) == 0:
        return b''
    pad = (8 - (len(bitstr) % 8)) % 8
    bitstr_p = bitstr + ('0' * pad)
    b = bytearray()
    for i in range(0, len(bitstr_p), 8):
        byte = int(bitstr_p[i:i+8], 2)
        b.append(byte)
    return bytes(b)

def bytes_to_bits(b: bytes) -> str:
    return ''.join(format(byte, '08b') for byte in b)
class BitReader:
    def __init__(self, data_bytes: bytes):
        self.bits = bytes_to_bits(data_bytes)
        self.pos = 0
    def read_bits(self, n: int) -> Optional[str]:
        if n == 0:
            return ''
        if self.pos + n > len(self.bits):
            return None
        s = self.bits[self.pos:self.pos+n]
        self.pos += n
        return s
    def read_bit(self) -> Optional[str]:
        return self.read_bits(1)
    def peek_bits(self, n: int) -> Optional[str]:
        if self.pos + n > len(self.bits):
            return None
        return self.bits[self.pos:self.pos+n]
    def eof(self) -> bool:
        return self.pos >= len(self.bits)

def encode_dc_huffman(diff: int, dc_table: Dict[int,str]=DC_LUMINANCE_HUFF) -> str:
    cat, amp_bits = category_and_bits(int(diff))
    huff = dc_table.get(cat)
    if huff is None:
        raise ValueError(f"DC Huffman table missing category {cat}")
    return huff + amp_bits

def encode_ac_rle_vlc(ac63: Sequence[int], ac_table: Dict[int,str]=AC_LUMINANCE_HUFF) -> List[str]:
    rle_pairs = rle_encode_ac(ac63)
    out_bits: List[str] = []
    for run, val in rle_pairs:
        if run == 0 and val == 0:
            h = ac_table.get(0x00)
            if h is None:
                raise ValueError("AC Huffman table missing EOB symbol 0x00")
            out_bits.append(h)
            break
        if run == 15 and val == 0:
            h = ac_table.get(0xF0)
            if h is None:
                raise ValueError("AC Huffman table missing ZRL symbol 0xF0")
            out_bits.append(h)
            continue
        size, amp_bits = category_and_bits(int(val))
        if size > 15:
            raise ValueError("AC amplitude category > 15 not supported")
        symbol = (run << 4) | size
        h = ac_table.get(symbol)
        if h is None:
            raise ValueError(f"AC Huffman table missing symbol 0x{symbol:02X}")
        out_bits.append(h + amp_bits)
    return out_bits

def decode_amplitude(bits_str: str, size: int) -> int:
    if size == 0:
        return 0
    v = int(bits_str, 2)
    if v >= (1 << (size - 1)):
        return v
    else:
        return v - ((1 << size) - 1)

def decode_dc_from_bitreader(br: BitReader, dc_rev: Dict[str,int]) -> Optional[int]:
    cur = ''
    while True:
        b = br.read_bit()
        if b is None:
            return None
        cur += b
        if cur in dc_rev:
            cat = dc_rev[cur]
            if cat == 0:
                return 0
            amp_bits = br.read_bits(cat)
            if amp_bits is None:
                return None
            val = decode_amplitude(amp_bits, cat)
            return val

def decode_ac_from_bitreader(br: BitReader, ac_rev: Dict[str,int]) -> Optional[List[int]]:
    out = []
    while len(out) < 63:
        cur = ''
        matched = False
        while True:
            b = br.read_bit()
            if b is None:
                return None
            cur += b
            if cur in ac_rev:
                sym = ac_rev[cur]
                matched = True
                break
        if not matched:
            return None
        if sym == 0x00:
            remaining = 63 - len(out)
            out.extend([0]*remaining)
            break
        if sym == 0xF0:
            out.extend([0]*16)
            continue
        run = (sym >> 4) & 0xF
        size = sym & 0xF
        if size == 0:
            out.extend([0]*run)
            continue
        amp_bits = br.read_bits(size)
        if amp_bits is None:
            return None
        val = decode_amplitude(amp_bits, size)
        out.extend([0]*run)
        out.append(val)
    if len(out) > 63:
        out = out[:63]
    return out

def rgb_to_ycbcr(img: np.ndarray) -> np.ndarray:

    if not _HAS_PIL:
        arr = img.astype(np.float64)
        R = arr[:,:,0]; G = arr[:,:,1]; B = arr[:,:,2]
        Y  =  0.299*R + 0.587*G + 0.114*B
        Cb = -0.168736*R - 0.331264*G + 0.5*B + 128
        Cr =  0.5*R - 0.418688*G - 0.081312*B + 128
        out = np.stack([Y, Cb, Cr], axis=2)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    else:
        pil = Image.fromarray(img)
        ycb = pil.convert('YCbCr')
        return np.array(ycb, dtype=np.uint8)

def ycbcr_to_rgb(img: np.ndarray) -> np.ndarray:
    if not _HAS_PIL:
        Y = img[:,:,0].astype(np.float64)
        Cb = img[:,:,1].astype(np.float64) - 128
        Cr = img[:,:,2].astype(np.float64) - 128
        R = Y + 1.402 * Cr
        G = Y - 0.344136 * Cb - 0.714136 * Cr
        B = Y + 1.772 * Cb
        out = np.stack([R,G,B], axis=2)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    else:
        pil = Image.fromarray(img, mode='YCbCr')
        return np.array(pil.convert('RGB'), dtype=np.uint8)

def compress_image_to_file(input_path: str, out_file: str, quality: int = 75):
    if _HAS_PIL:
        img = Image.open(input_path).convert('RGB')
        img_arr = np.array(img, dtype=np.uint8)
    else:
        raise RuntimeError("Pillow required to read images for compression")
    H, W, C = img_arr.shape
    ycbcr = rgb_to_ycbcr(img_arr)
    pad_h = (8 - (H % 8)) % 8
    pad_w = (8 - (W % 8)) % 8
    if pad_h != 0 or pad_w != 0:
        ycbcr = np.pad(ycbcr, ((0,pad_h),(0,pad_w),(0,0)), mode='edge')
    H2, W2, _ = ycbcr.shape
    nb_h = H2 // 8
    nb_w = W2 // 8
    q_luma = adapt_quant_table(STD_Q_LUMA, quality)
    q_chroma = adapt_quant_table(STD_Q_CHROMA, quality)

    all_dc = []
    all_ac = []
    channels = []
    for ch in range(3):
        ch_blocks = split_into_blocks(ycbcr[:,:,ch].astype(np.float64) - 128.0, 8, 8)
        nb_h, nb_w, _, _, _ = ch_blocks.shape
        dc_list = []
        ac_list_blocks = []
        for i in range(nb_h):
            for j in range(nb_w):
                block = ch_blocks[i,j,:,:,0] if ch_blocks.ndim == 5 else ch_blocks[i,j]
                coeffs = dct2(block)
                q = q_luma if ch == 0 else q_chroma
                qcoeffs = quantize_dct(coeffs, q)
                zz = zigzag(qcoeffs)
                dc = int(zz[0])
                ac63 = [int(x) for x in zz[1:64]]
                dc_list.append(dc)
                ac_list_blocks.append(ac63)
        all_dc.append(dc_list)
        all_ac.append(ac_list_blocks)
        channels.append((nb_h, nb_w))
    dc_diffs_per_channel = [dc_diff_encode(dc_list) for dc_list in all_dc]
    bitstream_bits = ''
    for ch in range(3):
        for diff in dc_diffs_per_channel[ch]:
            bitstream_bits += encode_dc_huffman(diff, DC_LUMINANCE_HUFF)
        for ac63 in all_ac[ch]:
            ac_bits_list = encode_ac_rle_vlc(ac63, AC_LUMINANCE_HUFF)
            for s in ac_bits_list:
                bitstream_bits += s
    bit_bytes = bits_to_bytes(bitstream_bits)
    metadata = {
        'magic': b'JCH1',
        'width': W,
        'height': H,
        'padded_width': W2,
        'padded_height': H2,
        'channels': 3,
        'color_space': 'YCbCr',
        'quality': int(quality),
        'q_luma': q_luma.tolist(),
        'q_chroma': q_chroma.tolist(),
        'nb_h': nb_h,
        'nb_w': nb_w,
        'dc_huff': DC_LUMINANCE_HUFF,
        'ac_huff': AC_LUMINANCE_HUFF
    }
    with open(out_file, 'wb') as f:
        pickle.dump(metadata, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.write(len(bit_bytes).to_bytes(8, byteorder='big'))
        f.write(bit_bytes)

def decompress_image_from_file(in_file: str, output_path: str):
    with open(in_file, 'rb') as f:
        metadata = pickle.load(f)
        length_bytes = f.read(8)
        if len(length_bytes) != 8:
            raise RuntimeError("Invalid file format (missing length)")
        length = int.from_bytes(length_bytes, byteorder='big')
        bit_bytes = f.read(length)
    dc_huff = metadata['dc_huff']
    ac_huff = metadata['ac_huff']
    dc_rev = {v:k for k,v in dc_huff.items()}
    ac_rev = {v:k for k,v in ac_huff.items()}
    W = metadata['width']
    H = metadata['height']
    W2 = metadata['padded_width']
    H2 = metadata['padded_height']
    nb_h = metadata['nb_h']
    nb_w = metadata['nb_w']
    q_luma = np.array(metadata['q_luma'], dtype=np.int32)
    q_chroma = np.array(metadata['q_chroma'], dtype=np.int32)

    br = BitReader(bit_bytes)
    channels_blocks = []
    for ch in range(3):
        nblocks = nb_h * nb_w
        dc_diffs = []
        for _ in range(nblocks):
            diff = decode_dc_from_bitreader(br, dc_rev)
            if diff is None:
                raise RuntimeError("Unexpected end of stream while decoding DC")
            dc_diffs.append(diff)
        dc_vals = []
        prev = 0
        for d in dc_diffs:
            val = prev + d
            dc_vals.append(val)
            prev = val
        ac_blocks = []
        for _ in range(nblocks):
            ac63 = decode_ac_from_bitreader(br, ac_rev)
            if ac63 is None:
                raise RuntimeError("Unexpected end of stream while decoding AC")
            ac_blocks.append(ac63)
        channels_blocks.append((dc_vals, ac_blocks))
    recon_channels = []
    for ch in range(3):
        dc_vals, ac_blocks = channels_blocks[ch]
        blocks = np.zeros((nb_h, nb_w, 8, 8, 1), dtype=np.float64)
        idx = 0
        for i in range(nb_h):
            for j in range(nb_w):
                zz = [dc_vals[idx]] + ac_blocks[idx]
                idx += 1
                qmat = q_luma if ch == 0 else q_chroma
                qcoeffs = inverse_zigzag(zz, 8, 8).astype(np.int32)
                coeffs = dequantize_dct(qcoeffs, qmat)
                block = idct2(coeffs) + 128.0
                blocks[i, j, :, :, 0] = block
        recon_channels.append(blocks)
    ch_imgs = []
    for ch in range(3):
        blocks = recon_channels[ch]
        img_ch = merge_blocks(blocks)
        ch_imgs.append(img_ch)
    ycbcr_rec = np.stack(ch_imgs, axis=2)
    ycbcr_rec = ycbcr_rec[:H, :W, :]
    ycbcr_rec = np.clip(np.round(ycbcr_rec), 0, 255).astype(np.uint8)
    rgb = ycbcr_to_rgb(ycbcr_rec)
    if _HAS_PIL:
        Image.fromarray(rgb).save(output_path)
    else:
        raise RuntimeError("Pillow required to save decompressed image")
def main():
    input_path = "elephant_gray.png"
    compressed_file = "reconst_elephant_gray.jch" #  хранение сжатых данных
    decompressed_out = "reconst_elephant_gray.png"
    quality = 75
    compress_image_to_file(input_path, compressed_file, quality=quality)
    decompress_image_from_file(compressed_file, decompressed_out)
if __name__ == "__main__":
    main()
