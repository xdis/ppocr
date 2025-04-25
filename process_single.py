import os
import sys
import glob
from main import DoorplateRecognizer

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("请指定要处理的图片文件路径")
        print("用法: python process_single.py \"img/2327(1).jpg\"")
        print("注意: 含有特殊字符的文件名需要用引号括起来")
        sys.exit(1)
        
    # 获取文件路径参数
    image_path = sys.argv[1]
    
    # 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"警告: 直接检查路径未找到文件: {image_path}")
        print("尝试使用通配符搜索...")
        
        # 尝试使用模式匹配
        base_dir = os.path.dirname(image_path) or '.'
        filename_part = os.path.basename(image_path).split('(')[0]  # 获取括号前的部分
        
        # 尝试匹配类似的文件
        potential_files = glob.glob(f"{base_dir}/{filename_part}*.*")
        
        if potential_files:
            print("找到可能匹配的文件:")
            for i, file in enumerate(potential_files):
                print(f"{i+1}. {file}")
            
            # 如果只有一个匹配结果，自动选择
            if len(potential_files) == 1:
                image_path = potential_files[0]
                print(f"自动选择唯一匹配的文件: {image_path}")
            else:
                choice = input("请输入要处理的文件编号，或直接回车退出: ")
                if not choice:
                    sys.exit(1)
                    
                try:
                    choice_idx = int(choice) - 1
                    if 0 <= choice_idx < len(potential_files):
                        image_path = potential_files[choice_idx]
                    else:
                        print("无效的选择")
                        sys.exit(1)
                except ValueError:
                    print("无效的输入")
                    sys.exit(1)
        else:
            # 检查工作目录
            print(f"当前工作目录: {os.getcwd()}")
            print(f"目录内容: {os.listdir(base_dir)}")
            print(f"文件不存在: {image_path}")
            sys.exit(1)
        
    print(f"正在处理单个图片: {image_path}")
    
    # 确保results目录存在
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    # 初始化识别器
    recognizer = DoorplateRecognizer(
        use_gpu=False,
        lang="ch",
        max_image_size=4000,
        low_memory_mode=False
    )
    
    # 处理图片
    result = recognizer.recognize(image_path)
    
    # 打印识别结果
    if result['success']:
        print("\n识别结果:")
        for info in result['doorplate_info']:
            print(f"门牌号: {info['door_number']}，置信度: {info['confidence']:.2f}")
    else:
        print(f"\n识别失败: {result.get('error', '未知错误')}")
    
    # 可视化结果
    output_path = os.path.join(results_dir, f"result_{os.path.basename(image_path)}")
    if result['success']:
        visualized = recognizer.visualize_result(image_path, result, output_path)
        if visualized is not None:
            print(f"可视化结果已保存至: {output_path}")