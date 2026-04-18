from typing import List, Tuple, Sequence, Any

def dc_diff_encode(dc_list: Sequence[float]) -> List[float]:
    diffs = []
    prev = 0
    for dc in dc_list:
        diffs.append(dc - prev)
        prev = dc
    return diffs

def rle_encode_ac(ac63: Sequence[Any]) -> List[Tuple[int, Any]]:
    if len(ac63) != 63:
        raise ValueError("Ожидается ровно 63 AC коэффициента")
    out: List[Tuple[int, Any]] = []
    run = 0
    n = len(ac63)
    i = 0
    while i < n:
        val = ac63[i]
        if val == 0:
            run += 1
            i += 1
            if i == n:
                out.append((0, 0))
                break
            continue
        else:
            while run > 15:
                out.append((15, 0))  # ZRL кодирует 16 нулей
                run -= 16
            out.append((run, val))
            run = 0
            i += 1
    return out
if __name__ == "__main__":
    dc = [100, 102, 98, 98, 120]
    diffs = dc_diff_encode(dc)
    print("DC:", dc)
    print("DC diffs:", diffs)
    ac = [5, 0, 0, -3] + [0]*50 + [7] + [0]*(63 - 4 - 50 - 1)
    ac = ac[:63]
    rle = rle_encode_ac(ac)
    print("AC (sample start):", ac[:10], "...", "len=", len(ac))
    print("RLE:", rle)