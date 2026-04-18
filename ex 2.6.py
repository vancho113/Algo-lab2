import numpy as np
def adapt_quant_table(q_matrix: np.ndarray, quality: int) -> np.ndarray:
    if not isinstance(q_matrix, np.ndarray):
        q = np.asarray(q_matrix, dtype=np.float64)
    else:
        q = q_matrix.astype(np.float64)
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

if __name__ == "__main__":
    std_q = np.array([
        [16,11,10,16,24,40,51,61],
        [12,12,14,19,26,58,60,55],
        [14,13,16,24,40,57,69,56],
        [14,17,22,29,51,87,80,62],
        [18,22,37,56,68,109,103,77],
        [24,35,55,64,81,104,113,92],
        [49,64,78,87,103,121,120,101],
        [72,92,95,98,112,100,103,99]
    ], dtype=np.int32)
    qualities = [10, 50, 90]

    adapted_tables = {}
    for q in qualities:
        adapted = adapt_quant_table(std_q, q)
        adapted_tables[q] = adapted
    for q in qualities:
        print(f"Quality = {q}")
        print(adapted_tables[q])
        print()
