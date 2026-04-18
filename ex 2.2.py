from typing import List, Sequence, Any
import numpy as np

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

if __name__ == "__main__":
    a = [[1,2,3],
         [4,5,6],
         [7,8,9]]
    print(zigzag(a))
    b = [
        [ 1,  2,  7,  4,  5],
        [ 6,  7,  11,  9, 10],
        [11, 12, 14, 14, 15]
    ]
    print(zigzag(b))
