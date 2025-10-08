import cv2
import numpy as np
import os
import concurrent.futures
import time

def imread_with_non_ascii_path(filepath):
    """
    用于读取包含非ASCII字符（如中文）路径的图片。
    """
    try:
        stream = np.fromfile(filepath, dtype=np.uint8)
        image = cv2.imdecode(stream, cv2.IMREAD_COLOR)
        return image
    except Exception as e:
        print(f"读取文件时出错 {filepath}: {e}")
        return None

def imwrite_with_non_ascii_path(filepath, image, params=None):
    """
    用于写入包含非ASCII字符（如中文）路径的图片。
    """
    try:
        ext = os.path.splitext(filepath)[1]
        result, buf = cv2.imencode(ext, image, params)
        if result:
            with open(filepath, "wb") as f:
                buf.tofile(f)
            return True
        else:
            print(f"编码图片失败: {filepath}")
            return False
    except Exception as e:
        print(f"写入文件时出错 {filepath}: {e}")
        return False

def process_single_image(args):
    """
    处理单张图片，对其进行特征匹配、对齐和保存。
    这个函数将被每个线程调用。
    """
    filename, input_folder, output_folder, keypoints_base, descriptors_base, base_image_shape, orb = args
    
    print(f"正在处理图片: {filename}")
    try:
        image_path = os.path.join(input_folder, filename)
        current_image = imread_with_non_ascii_path(image_path)
        
        if current_image is None:
            print(f"警告：跳过无法读取的图片 {filename}。")
            return f"跳过: {filename}"

        current_gray = cv2.cvtColor(current_image, cv2.COLOR_BGR2GRAY)
        keypoints_current, descriptors_current = orb.detectAndCompute(current_gray, None)

        if descriptors_current is None:
            print(f"警告: 无法为 {filename} 计算特征描述子，跳过此图片。")
            return f"跳过 (无特征点): {filename}"

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(descriptors_base, descriptors_current)
        matches = sorted(matches, key=lambda x: x.distance)
        
        good_matches = matches[:50]
        points_base = np.float32([keypoints_base[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        points_current = np.float32([keypoints_current[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        M, mask = cv2.estimateAffine2D(points_current, points_base, method=cv2.RANSAC)
        
        if M is None:
            print(f"警告: 无法为 {filename} 计算变换矩阵，跳过此图片。")
            return f"跳过 (无法对齐): {filename}"

        h, w = base_image_shape[:2]
        aligned_image = cv2.warpAffine(current_image, M, (w, h))

        output_filename = os.path.splitext(filename)[0] + ".png"
        output_path = os.path.join(output_folder, output_filename)
        
        imwrite_with_non_ascii_path(output_path, aligned_image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
        return f"成功处理: {filename}"

    except Exception as e:
        print(f"处理图片 {filename} 时发生严重错误: {e}")
        return f"处理失败: {filename}"


def align_and_crop_moon_images_multithreaded(input_folder, output_folder_name="aligned_images"):
    """
    使用多线程对文件夹中的月亮照片进行对齐和裁剪处理。
    """
    output_folder = os.path.join(input_folder, output_folder_name)
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"创建输出文件夹: {output_folder}")

    image_files = sorted([f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))])
    if not image_files:
        print("错误：在指定文件夹中未找到图片文件。")
        return

    print(f"找到 {len(image_files)} 张图片。")
    start_time = time.time()

    try:
        print(f"处理基准图片: {image_files[0]}")
        base_image_path = os.path.join(input_folder, image_files[0])
        base_image = imread_with_non_ascii_path(base_image_path)
        
        if base_image is None:
            print(f"错误：无法读取基准图片 {image_files[0]}。请检查文件是否存在且未损坏。")
            return
            
        base_gray = cv2.cvtColor(base_image, cv2.COLOR_BGR2GRAY)
        
        orb = cv2.ORB_create(nfeatures=1500)
        keypoints_base, descriptors_base = orb.detectAndCompute(base_gray, None)

        output_path = os.path.join(output_folder, os.path.splitext(image_files[0])[0] + ".png")
        imwrite_with_non_ascii_path(output_path, base_image, [cv2.IMWRITE_PNG_COMPRESSION, 0])
        print(f"已保存基准图片到: {output_path}")

    except Exception as e:
        print(f"处理基准图片时发生错误: {e}")
        return

    tasks = []
    for filename in image_files[1:]:
        task_args = (filename, input_folder, output_folder, keypoints_base, descriptors_base, base_image.shape, orb)
        tasks.append(task_args)

    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        results = list(executor.map(process_single_image, tasks))

    for result in results:
        print(result)

    end_time = time.time()
    print(f"\n所有图片处理完成！总耗时: {end_time - start_time:.2f} 秒。")


if __name__ == "__main__":
    try:
        script_directory = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        script_directory = os.getcwd()

    # 如果想指定其他文件夹，可以取消下面一行的注释并修改路径
    # script_directory = "D:\\moon" 

    align_and_crop_moon_images_multithreaded(script_directory)