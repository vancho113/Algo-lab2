import os
from PIL import Image


def convert_to_raw(input_path, output_path, force_mode=None):
    img = Image.open(input_path)
    if img.mode in ('P', 'PA', 'LA'):
        img = img.convert('RGBA')
    if force_mode:
        pillow_mode = force_mode
    else:
        if img.mode == 'L':
            pillow_mode = 'L'
        elif img.mode == '1':
            pillow_mode = '1'
        else:
            pillow_mode = 'RGB'
    img = img.convert(pillow_mode)
    width, height = img.size
    if pillow_mode == 'RGB':
        type_str = "RGB"
        bytes_per_pixel = 3
    elif pillow_mode == 'L':
        type_str = "grayscale"
        bytes_per_pixel = 1
    elif pillow_mode == '1':
        type_str = "b&w"
        bytes_per_pixel = 1
    else:
        type_str = "unknown"
        bytes_per_pixel = 0
    header = f"type:{type_str};size:{width}x{height};\n"
    pixel_data = img.tobytes()
    with open(output_path, 'wb') as f:
        f.write(header.encode('utf-8'))
        f.write(pixel_data)
    print(f"Определен режим: {type_str} (внутренний: {pillow_mode})")
    print(f"Размер: {width}x{height}, {bytes_per_pixel} байт(а) на пиксель")
    return bytes_per_pixel

def analyze_compression(original_path, raw_path):
    orig_size = os.path.getsize(original_path)
    raw_size = os.path.getsize(raw_path)
    if orig_size == 0: return
    ratio = raw_size / orig_size
    print(f"Размер исходного файла: {orig_size} байт")
    print(f"Размер RAW файла:      {raw_size} байт")
    print(f"Коэффициент сжатия оригинала: {ratio:.2f}x")
file_name = "Lena.png"
if os.path.exists(file_name):
    raw_file = "lenna.raw"
    # force_mode=None означает "автоматически"
    convert_to_raw(file_name, raw_file, force_mode=None)
    analyze_compression(file_name, raw_file)
else:
    print(f"Файл {file_name} не найден.")