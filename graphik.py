import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image
import matplotlib.pyplot as plt
import csv

DEFAULT_STEP = 10
QUALITY_MIN = 1
QUALITY_MAX = 100

def has_executable(name):
    return shutil.which(name) is not None

def compress_with_jch(input_path: Path, output_path: Path, quality: int) -> bool:
    exe = shutil.which("jch_compress")
    if not exe:
        return False
    try:
        res = subprocess.run([exe, "-i", str(input_path), "-o", str(output_path), "-q", str(quality)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        return res.returncode == 0 and output_path.exists()
    except Exception:
        return False

def decompress_jch_to_image(jch_path: Path, out_image: Path) -> bool:
    exe = shutil.which("jch_decompress")
    if not exe:
        return False
    try:
        res = subprocess.run([exe, "-i", str(jch_path), "-o", str(out_image)],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        return res.returncode == 0 and out_image.exists()
    except Exception:
        return False

def compress_with_pillow_as_jpeg(input_path: Path, output_path: Path, quality: int) -> bool:
    try:
        img = Image.open(input_path)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.save(output_path, format="JPEG", quality=int(quality), optimize=True)
        return output_path.exists()
    except Exception as e:
        print(f"Ошибка при сохранении JPEG (Pillow): {e}", file=sys.stderr)
        return False

def measure_sizes_for_image(src_path: Path, outdir: Path, step: int):
    step = max(1, min(step, 10))  # гарантируем 1..10
    qualities = list(range(QUALITY_MIN, QUALITY_MAX + 1, step))
    results = []  # список (quality, size_bytes)

    tmpdir = Path(tempfile.mkdtemp(prefix="jch_test_"))
    try:
        if src_path.suffix.lower() == ".jch":
            print(f"Файл {src_path.name} имеет расширение .jch — пытаемся декомпрессировать...")
            decompressed = tmpdir / (src_path.stem + "_dec.png")
            if decompress_jch_to_image(src_path, decompressed):
                print("Декомпрессия .jch успешна, будем перекомпрессировать полученное изображение.")
                base_image = decompressed
            else:
                size = src_path.stat().st_size
                results.append(("existing_jch", size))
                print(f"Не найден декомпрессор .jch — записана единственная точка: {size} байт")
                save_results_and_plot(src_path.name, results, outdir)
                return
        else:
            base_image = src_path

        for q in qualities:
            out_file = tmpdir / f"{src_path.stem}_q{q}.jch"
            success = False
            if has_executable("jch_compress"):
                success = compress_with_jch(base_image, out_file, q)
            if not success:
                out_jpeg = tmpdir / f"{src_path.stem}_q{q}.jpg"
                success = compress_with_pillow_as_jpeg(base_image, out_jpeg, q)
                if success:
                    out_file = tmpdir / f"{src_path.stem}_q{q}.jch"
                    out_jpeg.rename(out_file)
            if not success:
                print(f"Не удалось сжать {src_path} при quality={q}", file=sys.stderr)
                continue
            size = out_file.stat().st_size
            results.append((q, size))
            print(f"quality={q:3d} -> {size} bytes")
    finally:
        pass

    save_results_and_plot(src_path.name, results, outdir)

def save_results_and_plot(name: str, results, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)

    csv_path = outdir / f"{Path(name).stem}_size_vs_quality.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["quality", "size_bytes"])
        for q, s in results:
            writer.writerow([q, s])
    print(f"CSV сохранён: {csv_path}")

    png_path = outdir / f"{Path(name).stem}_size_vs_quality.png"
    if len(results) == 1:
        q_vals = [results[0][0]]
        s_vals = [results[0][1]]
    else:
        q_vals = [r[0] for r in results]
        s_vals = [r[1] for r in results]

    plt.figure(figsize=(8, 5))
    plt.plot(q_vals, s_vals, marker="o", linestyle="-")
    plt.xlabel("Quality")
    plt.ylabel("Size (bytes)")
    plt.title(f"Size vs Quality — {name}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(png_path)
    plt.close()
    print(f"График сохранён: {png_path}")

# ---------- CLI ----------
def parse_args():
    p = argparse.ArgumentParser(description="Построить графики зависимости размера сжатого изображения от качества.")
    p.add_argument("--inputs", "-i", nargs="+", required=True, help="Список входных файлов (изображения и/или .jch).")
    p.add_argument("--outdir", "-o", default="size_vs_quality_results", help="Папка для результатов.")
    p.add_argument("--step", "-s", type=int, default=DEFAULT_STEP, help="Шаг качества (целое, не больше 10).")
    return p.parse_args()

def main():
    from pathlib import Path
    import sys
    inputs = [
        r"elephant.png",
        r"reconst_elephant.jch",
    ]

    # Папка для результатов (CSV и PNG)
    outdir = Path("results")


    step = 5

    if step <= 0:
        print("Шаг должен быть положительным целым. Установлен шаг=1.", file=sys.stderr)
        step = 1
    if step > 10:
        print("Шаг больше 10 — будет ограничен до 10.", file=sys.stderr)
        step = 10

    for inp in inputs:
        src = Path(inp)
        if not src.exists():
            print(f"Входной файл не найден: {src}", file=sys.stderr)
            continue
        print(f"\nОбработка {src} ...")
        # measure_sizes_for_image — функция из основного скрипта
        measure_sizes_for_image(src, outdir, step)


if __name__ == "__main__":
    main()
