from typing import List, Tuple, Sequence, Dict, Optional
import math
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
                out.append((15, 0))  # ZRL (16 нулей)
                run -= 16
            out.append((run, val))
            run = 0
            i += 1
    return out
def build_huffman_table(bits: Sequence[int], huffval: Sequence[int]) -> Dict[int, str]:
    huffsize = []
    huffcode = []
    for i, cnt in enumerate(bits):
        length = i + 1
        for _ in range(cnt):
            huffsize.append(length)
    si_prev = 0
    code = 0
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

BITS_DC_LUMINANCE = [0,1,5,1,1,1,1,1,1,1,1,1]  # как было
HUFFVAL_DC_LUMINANCE = list(range(sum(BITS_DC_LUMINANCE)))  # 0..14 (15 элементов)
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
DC_LUMINANCE_HUFF: Dict[int, str] = build_huffman_table(BITS_DC_LUMINANCE, HUFFVAL_DC_LUMINANCE)
AC_LUMINANCE_HUFF: Dict[int, str] = build_huffman_table(BITS_AC_LUMINANCE, HUFFVAL_AC_LUMINANCE)

def encode_dc_huffman(diff: int, dc_table: Dict[int,str]=DC_LUMINANCE_HUFF) -> str:
    cat, amp_bits = category_and_bits(int(diff))
    huff = dc_table.get(cat)
    if huff is None:
        raise ValueError(f"DC Huffman table missing category {cat}")
    return huff + amp_bits

def encode_dc_sequence(dc_diffs: Sequence[int], dc_table: Dict[int,str]=DC_LUMINANCE_HUFF) -> List[str]:
    return [encode_dc_huffman(int(d), dc_table) for d in dc_diffs]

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
            # ZRL
            h = ac_table.get(0xF0)
            if h is None:
                raise ValueError("AC Huffman table missing ZRL symbol 0xF0")
            out_bits.append(h)
            continue
        size, amp_bits = category_and_bits(int(val))
        if size > 15:
            raise ValueError("AC amplitude category > 15 not supported by 4-bit size field")
        symbol = (run << 4) | size
        h = ac_table.get(symbol)
        if h is None:
            raise ValueError(f"AC Huffman table missing symbol 0x{symbol:02X}")
        out_bits.append(h + amp_bits)
    return out_bits
if __name__ == "__main__":
    dc_list = [100, 102, 98, 98, 120]
    dc_diffs = [dc_list[0]] + [dc_list[i] - dc_list[i-1] for i in range(1, len(dc_list))]
    dc_bits = encode_dc_sequence(dc_diffs)
    print("DC diffs:", dc_diffs)
    print("DC Huffman+amplitude bits:")
    for b in dc_bits:
        print(b)
    ac = [5, 0, 0, -3] + [0]*50 + [7] + [0]*(63 - 4 - 50 - 1)
    ac = ac[:63]
    rle_pairs = rle_encode_ac(ac)
    ac_bits = encode_ac_rle_vlc(ac)
    print("RLE pairs:", rle_pairs)
    print("AC Huffman+amplitude bits (stream):")
    for s in ac_bits:
        print(s)