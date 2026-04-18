from PIL import Image
import numpy as np
def convert_to_bw_pillow(input_path: str, output_path: str) -> None:
    img = Image.open(input_path)
    bw_img = img.convert("L").convert("1", dither=Image.Dither.NONE)
    bw_img.save(output_path)
    print(f"Сохранено в {output_path} (метод Pillow)")
def convert_to_bw_manual(input_path: str, output_path: str) -> None:
    img = Image.open(input_path).convert("L")
    gray = np.array(img, dtype=np.float32)
    bw_array = (np.round(gray / 255) * 255).astype(np.uint8)
    bw_img = Image.fromarray(bw_array, mode="L")
    bw_img = bw_img.convert("1")
    bw_img.save(output_path)
    print(f"Сохранено в {output_path} (ручной метод)")

if __name__ == "__main__":
    input_file = "C:/Users/HP/Desktop/2 курс/4 сем/АиСД/лаба2/pepe.png"      # путь к исходному изображению
    output_file_pillow = "output_pillow2.png"
    output_file_manual = "output_manual2.png"
    convert_to_bw_pillow(input_file, output_file_pillow)
    convert_to_bw_manual(input_file, output_file_manual)