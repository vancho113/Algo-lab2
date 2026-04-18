from PIL import Image


def convert_to_bw_with_dithering(input_path: str, output_path: str) -> None:
    # Открываем исходное изображение (цветное или полутоновое)
    img = Image.open(input_path)
    # Преобразуем в чёрно-белое с дизерингом
    bw_img = img.convert("1")
    bw_img.save(output_path)
    print(f"Чёрно-белое изображение с дизерингом сохранено как {output_path}")
if __name__ == "__main__":
    input_file = "C:/Users/HP/Desktop/2 курс/4 сем/АиСД/лаба2/pepe.png"
    output_file = "output_dither.png"
    convert_to_bw_with_dithering(input_file, output_file)