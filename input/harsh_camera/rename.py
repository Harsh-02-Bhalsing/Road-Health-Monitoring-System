
import os

folder_path = r"D:\clg\Road Health Monitoring System\input\harsh_camera"

image_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif')

images = sorted([
    file for file in os.listdir(folder_path)
    if file.lower().endswith(image_extensions)
])

for index, filename in enumerate(images, start=1):
    extension = os.path.splitext(filename)[1]

    old_path = os.path.join(folder_path, filename)
    new_path = os.path.join(folder_path, f"img{index}{extension}")

    os.rename(old_path, new_path)

print(f"Successfully renamed {len(images)} images!")
