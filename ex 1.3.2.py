import numpy as np

def linear_interp(x1, x2, y1, y2, x):
    if x2 == x1:
        return float(y1)
    t = (x - x1) / (x2 - x1)
    return (1 - t) * y1 + t * y2

def linear_spline(xs, ys, x):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)

    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])

    i = np.searchsorted(xs, x) - 1
    return linear_interp(xs[i], xs[i+1], ys[i], ys[i+1], x)

def bilinear_interp(x1, x2, y1, y2,
                    z11, z12, z21, z22,
                    x, y):

    r1 = linear_interp(x1, x2, z11, z21, x)
    r2 = linear_interp(x1, x2, z12, z22, x)
    return linear_interp(y1, y2, r1, r2, y)

def main():
    print("=== Interpolation Part ===")

    print("\n Линейная интерполяция двух точек ")
    x1 = float(input("x1 = "))
    x2 = float(input("x2 = "))
    y1 = float(input("y1 = "))
    y2 = float(input("y2 = "))
    x  = float(input("x (между x1 и x2) = "))
    print("Результат:", linear_interp(x1, x2, y1, y2, x))

    print("\n Линейный сплайн ")
    xs = list(map(float, input("Введите xs через пробел: ").split()))
    ys = list(map(float, input("Введите ys через пробел: ").split()))
    xq = float(input("Введите x для интерполяции: "))
    print("Результат:", linear_spline(xs, ys, xq))

    print("\n Билинейная интерполяция ")
    x1 = float(input("x1 = "))
    x2 = float(input("x2 = "))
    y1 = float(input("y1 = "))
    y2 = float(input("y2 = "))
    z11 = float(input("z11 = "))
    z12 = float(input("z12 = "))
    z21 = float(input("z21 = "))
    z22 = float(input("z22 = "))
    x  = float(input("x = "))
    y  = float(input("y = "))
    print("Результат:", bilinear_interp(x1, x2, y1, y2, z11, z12, z21, z22, x, y))

if __name__ == "__main__":
    main()
