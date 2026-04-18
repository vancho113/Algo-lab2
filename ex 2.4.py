from typing import List, Tuple, Sequence, Optional, Any
import math

def _category_and_bits_for_value(val: int) -> Tuple[int, str]:
    if val == 0:
        return 0, ""
    a = abs(int(val))
    category = int(math.floor(math.log2(a))) + 1
    if val > 0:
        bits = format(a, 'b').rjust(category, '0')
    else:
        # для отрицательного значения: код = val + (2^category - 1)
        code = int(val) + (1 << category) - 1
        bits = format(code & ((1 << category) - 1), 'b').rjust(category, '0')
    return category, bits

def vlc_encode_dc(diff: int) -> Tuple[int, str]:
    return _category_and_bits_for_value(int(diff))

def dc_vlc_encode_sequence(dc_diffs: Sequence[int]) -> List[Tuple[int, str]]:
    return [vlc_encode_dc(int(d)) for d in dc_diffs]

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

def vlc_encode_ac_pair(run: int, value: int) -> Tuple[int, Optional[str]]:
    run = int(run)
    value = int(value)
    if run == 0 and value == 0:
        return 0x00, None  # EOB
    if run == 15 and value == 0:
        return 0xF0, None  # ZRL
    size, bits = _category_and_bits_for_value(value)
    if size > 15:
        raise ValueError("category (size) > 15 not supported in JPEG 4-bit size field")
    symbol = (run << 4) | size
    return symbol, bits

def rle_and_vlc_encode_ac(ac63: Sequence[int]) -> List[Tuple[int, Optional[str]]]:
    rle_pairs = rle_encode_ac(ac63)
    out: List[Tuple[int, Optional[str]]] = []
    for run, val in rle_pairs:
        symbol, bits = vlc_encode_ac_pair(run, val)
        out.append((symbol, bits))
    return out
if __name__ == "__main__":
    dc_diffs = [120, 125, 130, 129]
    dc_vlc = dc_vlc_encode_sequence(dc_diffs)
    print("DC diffs:", dc_diffs)
    print("DC VLC (category, bits):", dc_vlc)
    ac = [0,0,0,5,0,0,-3] + [0] * 56
    ac = ac[:63]
    rle_pairs = rle_encode_ac(ac)
    vlc_ac = rle_and_vlc_encode_ac(ac)
    print("RLE pairs:", rle_pairs)
    print("VLC AC stream (symbol_byte, bits):", vlc_ac)
