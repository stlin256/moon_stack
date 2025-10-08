import cv2
import numpy as np
import os
import sys
import concurrent.futures
import time

try:
    from tqdm import tqdm
except ImportError:
    print("提示: 'tqdm' 库未找到。为了显示美观的进度条，请运行 'pip install tqdm'。")
    def tqdm(iterable, *args, **kwargs):
        return iterable

def imread_with_non_ascii_path(filepath):
    """替代 cv2.imread()，用于读取包含非ASCII字符（如中文）路径的图片。"""
    try:
        stream = np.fromfile(filepath, dtype=np.uint8)
        image = cv2.imdecode(stream, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("图片数据为空，可能是文件损坏或路径不正确。")
        return image
    except Exception as e:
        print(f"读取文件时出错 {filepath}: {e}")
        return None

def imwrite_with_non_ascii_path(filepath, image, params=None):
    """替代 cv2.imwrite()，用于写入包含非ASCII字符（如中文）路径的图片。"""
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

def calculate_sharpness(image_path):
    """
    计算单张图片的清晰度分数（拉普拉斯方差）。
    这个函数将被多个线程并行调用，也可以用于分析最终的堆栈图。
    """
    image = imread_with_non_ascii_path(image_path)
    if image is None:
        return image_path, 0  # 返回路径和分数
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return image_path, variance

def analyze_and_rank_stacked_results(stacked_image_paths):
    """
    分析一系列堆栈图片的清晰度并打印排名。
    """
    if not stacked_image_paths:
        print("没有找到任何堆栈结果图用于分析。")
        return

    print("\n\n--- 开始分析堆栈结果图的清晰度 ---")
    
    sharpness_scores = []
    for image_path in tqdm(stacked_image_paths, desc="分析堆栈图清晰度"):
        path, score = calculate_sharpness(image_path)
        if score > 0:
            sharpness_scores.append((path, score))

    if not sharpness_scores:
        print("无法分析任何堆栈结果图的清晰度。")
        return

    sharpness_scores.sort(key=lambda x: x[1], reverse=True)

    print("\n--- 堆栈结果图清晰度排名 ---")
    print(f"{'排名':<5}{'文件名':<35}{'清晰度分数 (越高越好)':<20}")
    print("-" * 65)
    for i, (path, score) in enumerate(sharpness_scores):
        filename = os.path.basename(path)
        print(f"{i+1:<5}{filename:<35}{score:<20.2f}")
    print("-" * 65)

def generate_stacked_images_multithreaded(input_folder):
    """
    使用多线程进行质量筛选，并渐进式地堆栈图片，
    在指定的百分比处保存结果，并在最后对所有结果进行清晰度排名。
    """
    start_time = time.time()
    
    print("正在查找对齐后的图片...")
    try:
        image_files = [os.path.join(input_folder, f) for f in os.listdir(input_folder) if f.lower().endswith('.png')]
    except FileNotFoundError:
        print(f"错误：输入文件夹 '{input_folder}' 不存在。请确保 'aligned_images' 文件夹已生成。")
        return
        
    if not image_files:
        print(f"错误：在文件夹 {input_folder} 中未找到对齐后的PNG图片。")
        return
    
    print(f"找到 {len(image_files)} 张图片。")

    print("\n开始并行分析图像质量...")
    sharpness_scores = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        results_iterator = executor.map(calculate_sharpness, image_files)
        for result in tqdm(results_iterator, total=len(image_files), desc="分析清晰度"):
            if result[1] > 0:
                sharpness_scores.append(result)

    print("图像质量分析完成。")

    sharpness_scores.sort(key=lambda x: x[1], reverse=True)
    
    if not sharpness_scores:
        print("错误：没有任何图片被成功分析，无法进行堆栈。")
        return
        
    best_images_paths = [path for path, score in sharpness_scores]
    total_images_to_stack = len(best_images_paths)
    print(f"将根据清晰度对 {total_images_to_stack} 张图片进行堆栈。")

    print("\n开始渐进式堆栈并保存中间结果...")
    
    milestone_percents = {10, 25, 50, 75, 90, 95, 100}
    saved_milestones = set()
    stacked_results_paths = []

    try:
        stacked_image = imread_with_non_ascii_path(best_images_paths[0]).astype(np.float32)
        if stacked_image is None:
            raise ValueError(f"无法读取第一张图片: {best_images_paths[0]}")
    except (ValueError, IndexError) as e:
        print(f"错误: {e}")
        return

    current_percent = (1 / total_images_to_stack) * 100
    for m in sorted(list(milestone_percents)):
        if current_percent >= m and m not in saved_milestones:
            percent_to_save = m
            output_filename = f"moon_stack_top_{percent_to_save}_percent.png"
            output_path = os.path.join(os.path.dirname(input_folder), output_filename)
            print(f"\n达到 {percent_to_save}% 里程碑 (使用 1 张图片), 保存到 {output_filename}")
            imwrite_with_non_ascii_path(output_path, stacked_image.astype(np.uint8))
            saved_milestones.add(percent_to_save)
            stacked_results_paths.append(output_path)

    for i in tqdm(range(1, total_images_to_stack), desc="堆栈合成"):
        current_image = imread_with_non_ascii_path(best_images_paths[i])
        if current_image is not None:
            stacked_image = np.maximum(stacked_image, current_image.astype(np.float32))

        processed_count = i + 1
        current_percent = (processed_count / total_images_to_stack) * 100
        
        for m in sorted(list(milestone_percents)):
            if current_percent >= m and m not in saved_milestones:
                percent_to_save = m
                output_filename = f"moon_stack_top_{percent_to_save}_percent.png"
                output_path = os.path.join(os.path.dirname(input_folder), output_filename)
                
                print(f"\n达到 {percent_to_save}% 里程碑 (使用 {processed_count} 张图片), 保存到 {output_filename}")
                imwrite_with_non_ascii_path(output_path, stacked_image.astype(np.uint8))
                saved_milestones.add(percent_to_save)
                stacked_results_paths.append(output_path)

    if 100 not in saved_milestones:
        output_filename = "moon_stack_top_100_percent.png"
        output_path = os.path.join(os.path.dirname(input_folder), output_filename)
        print(f"\n完成所有 {total_images_to_stack} 张图片的堆栈, 保存最终结果到 {output_filename}")
        imwrite_with_non_ascii_path(output_path, stacked_image.astype(np.uint8))
        if output_path not in stacked_results_paths:
             stacked_results_paths.append(output_path)

    end_time_stacking = time.time()
    print(f"\n堆栈处理完成！耗时: {end_time_stacking - start_time:.2f} 秒。")

    analyze_and_rank_stacked_results(stacked_results_paths)

    end_time_total = time.time()
    print(f"\n\n所有处理完成！总耗时: {end_time_total - start_time:.2f} 秒。")


if __name__ == "__main__":
    try:
        script_directory = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        script_directory = os.getcwd()

    aligned_folder = os.path.join(script_directory, "aligned_images")

    generate_stacked_images_multithreaded(aligned_folder)