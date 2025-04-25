import os
import cv2
import numpy as np
import re
import logging
import time
import tarfile
import requests
from paddleocr import PaddleOCR
import imutils
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from collections import Counter
import pandas as pd
import seaborn as sns

# 设置脚本目录
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# 确保img和models目录存在
os.makedirs(os.path.join(script_dir, "img"), exist_ok=True)
os.makedirs(os.path.join(script_dir, "models"), exist_ok=True)
os.makedirs(os.path.join(script_dir, "results"), exist_ok=True)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("doorplate_recognition.log", mode="w", encoding="utf-8")
    ]
)
logger = logging.getLogger(__name__)

def download_extract_model(url, model_dir):
    """
    下载并解压模型文件
    
    参数:
        url: 模型下载URL
        model_dir: 模型保存目录
    
    返回:
        是否成功下载并解压模型
    """
    os.makedirs(model_dir, exist_ok=True)
    model_filename = os.path.basename(url)
    tar_path = os.path.join(model_dir, model_filename)
    pdmodel_path = os.path.join(model_dir, "inference.pdmodel")
    
    # 如果已经存在模型文件，则跳过
    if os.path.exists(pdmodel_path):
        logger.info(f"模型文件已存在: {pdmodel_path}")
        return True
    
    # 下载模型文件
    if not os.path.exists(tar_path):
        logger.info(f"下载模型文件: {url}")
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            with open(tar_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            logger.info(f"模型文件下载完成: {tar_path}")
        except Exception as e:
            logger.error(f"下载模型文件失败: {str(e)}")
            return False
    
    # 解压模型文件
    try:
        logger.info(f"解压模型文件: {tar_path}")
        with tarfile.open(tar_path) as tar:
            tar.extractall(path=model_dir)
        logger.info(f"模型文件解压完成: {model_dir}")
        
        # 验证模型文件是否存在
        if os.path.exists(pdmodel_path):
            logger.info(f"成功准备模型: {pdmodel_path}")
            return True
        else:
            # 如果解压后没有找到模型文件，可能是因为解压后的文件在子目录中
            # 查找所有子目录中的模型文件，并移动到目标目录
            found_files = []
            for root, _, files in os.walk(model_dir):
                if "inference.pdmodel" in files and root != model_dir:
                    source_path = os.path.join(root, "inference.pdmodel")
                    os.rename(source_path, pdmodel_path)
                    # 同时移动参数文件
                    params_file = os.path.join(root, "inference.pdiparams")
                    if os.path.exists(params_file):
                        os.rename(params_file, os.path.join(model_dir, "inference.pdiparams"))
                    found_files.append(pdmodel_path)
                    logger.info(f"从子目录移动模型文件到: {pdmodel_path}")
                    break
            
            return len(found_files) > 0
                    
    except Exception as e:
        logger.error(f"解压或处理模型文件失败: {str(e)}")
        return False

def prepare_models():
    """
    准备所有必需的模型文件
    
    返回:
        包含模型路径的字典
    """
    # 模型URL和目录
    models = [
        {
            "name": "检测模型",
            "url": "https://paddleocr.bj.bcebos.com/PP-OCRv3/chinese/ch_PP-OCRv3_det_infer.tar",
            "dir": os.path.join(script_dir, "models", "det", "ch_PP-OCRv3_det_infer")
        },
        {
            "name": "识别模型",
            "url": "https://paddleocr.bj.bcebos.com/PP-OCRv3/chinese/ch_PP-OCRv3_rec_infer.tar",
            "dir": os.path.join(script_dir, "models", "rec", "ch_PP-OCRv3_rec_infer")
        },
        {
            "name": "方向分类模型",
            "url": "https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar",
            "dir": os.path.join(script_dir, "models", "cls", "ch_ppocr_mobile_v2.0_cls_infer")
        }
    ]
    
    # 下载并解压所有模型
    model_dirs = {}
    for model in models:
        logger.info(f"准备{model['name']}...")
        success = download_extract_model(model["url"], model["dir"])
        if success:
            model_dirs[model["name"]] = model["dir"]
        else:
            logger.error(f"{model['name']}准备失败")
    
    return model_dirs

def create_test_image():
    """
    创建测试图片
    
    返回:
        测试图片路径
    """
    test_img_path = os.path.join(script_dir, "img", "testi.png")
    
    if not os.path.exists(test_img_path):
        logger.info("创建测试图片...")
        img = np.ones((200, 400, 3), dtype=np.uint8) * 255
        cv2.rectangle(img, (50, 50), (350, 150), (0, 0, 0), 2)
        cv2.putText(img, "门牌号: 123号", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        cv2.imwrite(test_img_path, img)
        logger.info(f"测试图片已创建: {test_img_path}")
    
    return test_img_path

class DoorplateRecognizer:
    """门牌号识别系统"""
    
    def __init__(self, use_gpu=False, lang="ch", detect_angle=True, max_image_size=4000, low_memory_mode=False):
        """初始化门牌号识别器"""
        logger.info("初始化门牌号识别系统...")
        
        # 保存图像处理相关参数
        self.max_image_size = max_image_size
        self.low_memory_mode = low_memory_mode
        
        # 准备模型
        model_dirs = prepare_models()
        
        # 检查模型是否准备完成
        required_models = ["检测模型", "识别模型", "方向分类模型"]
        missing_models = [model for model in required_models if model not in model_dirs]
        
        if missing_models:
            error_msg = f"以下模型准备失败: {', '.join(missing_models)}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        # 获取模型路径，修正路径分隔符问题
        det_model_dir = os.path.normpath(model_dirs["检测模型"])
        rec_model_dir = os.path.normpath(model_dirs["识别模型"])
        cls_model_dir = os.path.normpath(model_dirs["方向分类模型"])
        
        # 打印路径以便调试
        logger.info(f"检测模型路径: {det_model_dir}")
        logger.info(f"识别模型路径: {rec_model_dir}")
        logger.info(f"方向分类模型路径: {cls_model_dir}")
        
        # 使用本地模型初始化PaddleOCR，确保路径格式统一
        self.ocr = PaddleOCR(
            use_angle_cls=detect_angle,
            use_gpu=use_gpu,
            lang=lang,
            show_log=True,
            det_model_dir=det_model_dir.replace('\\', '/'),  # 转换为正斜杠格式
            rec_model_dir=rec_model_dir.replace('\\', '/'),  # 转换为正斜杠格式
            cls_model_dir=cls_model_dir.replace('\\', '/'),  # 转换为正斜杠格式
        )
        logger.info("门牌号识别系统初始化完成")
        
        # 门牌号正则表达式模式
        self.patterns = {
            'chinese_address': r'.*?(\d+号|\d+室|\d+单元|\d+栋|\d+楼)',  # 中文地址格式
            'number_only': r'\d+',                                  # 纯数字
            'mixed': r'[A-Za-z0-9\-]+',                            # 字母数字混合
        }
        
    def preprocess_image(self, image):
        """
        图像预处理以提高识别精度
        
        参数:
            image: 输入图像
                
        返回:
            预处理后的图像
        """
        # 检查图像是否为空
        if image is None or image.size == 0:
            logger.error("输入图像为空")
            return None
        
        try:
            # 获取图像尺寸
            h, w = image.shape[:2]
            
            # 检查图像是否过大
            if h * w > 20000000 or h > self.max_image_size or w > self.max_image_size:
                logger.warning(f"图像过大 ({w}x{h})，正在调整大小以避免内存错误")
                # 计算缩放比例以将最大尺寸限制在指定大小
                scale = min(self.max_image_size / max(h, w), 1.0)
                # 缩放图像
                if scale < 1.0:
                    new_w = int(w * scale)
                    new_h = int(h * scale)
                    image = cv2.resize(image, (new_w, new_h))
                    logger.info(f"已将图像缩放至 {new_w}x{new_h}")
            
            # 如果启用低内存模式，强制更激进的缩小
            if self.low_memory_mode and h * w > 4000000:  # 超过400万像素时强制缩小
                logger.info("低内存模式：额外缩小图像")
                scale = 0.5
                new_w = int(w * scale)
                new_h = int(h * scale)
                image = cv2.resize(image, (new_w, new_h))    
                
            # 1. 转换为灰度图
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            
            # 2. 自适应直方图均衡化增强对比度
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # 3. 高斯模糊减少噪声
            blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
            
            # 4. 自适应二值化增强文字区域
            thresh = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 11, 2
            )
            
            # 5. 形态学操作闭运算连接文字区域
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
            
            # 6. 保存原始灰度图用于最终OCR
            processed_gray = enhanced.copy()
            
            return {
                'original': image,
                'gray': gray,
                'enhanced': enhanced,
                'binary': thresh,
                'closed': closed,
                'processed_gray': processed_gray
            }
            
        except cv2.error as e:
            logger.error(f"图像处理错误: {str(e)}")
            # 如果出错，尝试更激进的缩放比例处理
            try:
                h, w = image.shape[:2]
                logger.warning(f"尝试更激进的图像缩放 ({w}x{h})")
                # 将图像缩小到原来的25%
                new_w = w // 4
                new_h = h // 4
                small_img = cv2.resize(image, (new_w, new_h))
                logger.info(f"已将图像缩放至 {new_w}x{new_h}")
                
                # 处理缩小后的图像
                gray = cv2.cvtColor(small_img, cv2.COLOR_BGR2GRAY) if len(small_img.shape) == 3 else small_img
                enhanced = clahe.apply(gray)
                blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
                thresh = cv2.adaptiveThreshold(
                    blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY_INV, 11, 2
                )
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
                
                return {
                    'original': small_img,
                    'gray': gray,
                    'enhanced': enhanced,
                    'binary': thresh,
                    'closed': closed,
                    'processed_gray': enhanced.copy()
                }
            except Exception as e2:
                logger.error(f"图像处理再次失败: {str(e2)}")
                return None
        except Exception as e:
            logger.error(f"图像处理过程发生未预期的错误: {str(e)}")
            return None
    
    def detect_doorplate_region(self, processed_images):
        """
        检测门牌号区域
        
        参数:
            processed_images: 预处理后的图像集合
            
        返回:
            门牌区域子图像
        """
        # 使用二值化图像查找轮廓
        binary = processed_images['binary']
        original = processed_images['original']
        
        # 寻找轮廓
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # 根据面积筛选并排序
        valid_contours = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            # 过滤太小的区域，可能是噪点
            if area > 500:  
                aspect_ratio = w / float(h)
                # 门牌通常是矩形，比例在0.5到4之间
                if 0.5 < aspect_ratio < 4:  
                    valid_contours.append((x, y, w, h, area))
        
        # 如果没有找到任何有效区域，返回整张图片
        if not valid_contours:
            logger.info("未检测到明显门牌区域，使用整张图像")
            height, width = original.shape[:2]
            return [{'x': 0, 'y': 0, 'w': width, 'h': height, 'image': original}]
            
        # 根据区域面积排序，取最大的几个区域
        valid_contours.sort(key=lambda x: x[4], reverse=True)
        
        # 保留最大的几个区域
        top_regions = []
        for x, y, w, h, area in valid_contours[:5]:  # 取面积最大的5个区域
            # 稍微扩大区域以确保完整包含门牌
            x_expanded = max(0, x - 10)
            y_expanded = max(0, y - 10)
            w_expanded = min(original.shape[1] - x_expanded, w + 20)
            h_expanded = min(original.shape[0] - y_expanded, h + 20)
            
            roi = original[y_expanded:y_expanded+h_expanded, x_expanded:x_expanded+w_expanded]
            
            if roi.size > 0:
                top_regions.append({
                    'x': x_expanded,
                    'y': y_expanded,
                    'w': w_expanded,
                    'h': h_expanded,
                    'image': roi
                })
        
        # 如果没有有效的子区域，返回整张图片
        if not top_regions:
            logger.info("提取区域失败，使用整张图像")
            height, width = original.shape[:2]
            return [{'x': 0, 'y': 0, 'w': width, 'h': height, 'image': original}]
                
        return top_regions
    
    def recognize_text(self, regions):
        """
        识别图像中的文本
        
        参数:
            regions: 待识别的图像区域列表
            
        返回:
            识别结果列表，每个元素包含识别文本和置信度
        """
        all_results = []
        
        for i, region in enumerate(regions):
            image = region['image']
            
            # 使用PaddleOCR进行识别
            ocr_result = self.ocr.ocr(image, cls=True)
            
            # 提取识别结果
            if ocr_result and len(ocr_result) > 0:
                # 处理新版API返回结构
                if isinstance(ocr_result, list) and isinstance(ocr_result[0], list):
                    texts = []
                    for line in ocr_result[0]:
                        if len(line) >= 2:
                            text, confidence = line[1]
                            texts.append({
                                'text': text,
                                'confidence': confidence,
                                'region_id': i,
                                'x': region['x'],
                                'y': region['y']
                            })
                    all_results.extend(texts)
            
        return all_results
    
    def post_process(self, ocr_results):
        """
        后处理识别结果，提取有效的门牌号
        
        参数:
            ocr_results: OCR识别结果
            
        返回:
            处理后的门牌号信息列表
        """
        if not ocr_results:
            return []
            
        doorplate_info = []
        
        # 按置信度排序
        ocr_results.sort(key=lambda x: x['confidence'], reverse=True)
        
        # 遍历每个识别结果
        for result in ocr_results:
            text = result['text']
            confidence = result['confidence']
            
            # 检查是否匹配门牌号模式
            is_doorplate = False
            extracted_number = None
            pattern_type = None
            
            # 检查中文地址格式
            match = re.search(self.patterns['chinese_address'], text)
            if match:
                extracted_number = match.group(1)
                is_doorplate = True
                pattern_type = "中文地址格式"
                
            # 检查纯数字格式
            elif re.fullmatch(self.patterns['number_only'], text) and len(text) >= 1:
                extracted_number = text
                is_doorplate = True
                pattern_type = "纯数字格式"
                
            # 检查混合格式
            elif re.fullmatch(self.patterns['mixed'], text) and len(text) >= 2:
                extracted_number = text
                is_doorplate = True
                pattern_type = "混合格式"
            
            if is_doorplate and extracted_number:
                doorplate_info.append({
                    'door_number': extracted_number,
                    'full_text': text,
                    'confidence': confidence,
                    'x': result.get('x', 0),
                    'y': result.get('y', 0),
                    'pattern_type': pattern_type
                })
        
        # 按置信度排序并去重
        seen_numbers = set()
        unique_results = []
        
        for info in doorplate_info:
            door_number = info['door_number']
            if door_number not in seen_numbers:
                seen_numbers.add(door_number)
                unique_results.append(info)
        
        return unique_results
    
    def recognize(self, image_path):
        """
        识别图片中的门牌号
        
        参数:
            image_path: 图片路径
            
        返回:
            识别结果字典
        """
        start_time = time.time()
        
        # 检查文件是否存在
        if not os.path.exists(image_path):
            logger.error(f"图片不存在: {image_path}")
            return {'success': False, 'error': 'Image file not found', 'file_path': image_path}
        
        # 读取图片
        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"无法读取图片: {image_path}")
                return {'success': False, 'error': 'Failed to read image', 'file_path': image_path}
        except Exception as e:
            logger.error(f"读取图片出错: {str(e)}")
            return {'success': False, 'error': str(e), 'file_path': image_path}
            
        # 图像预处理
        processed_images = self.preprocess_image(image)
        if processed_images is None:
            return {'success': False, 'error': 'Image preprocessing failed', 'file_path': image_path}
            
        # 检测门牌区域
        regions = self.detect_doorplate_region(processed_images)
        
        # OCR识别
        ocr_results = self.recognize_text(regions)
        
        # 后处理
        doorplate_info = self.post_process(ocr_results)
        
        # 处理结果
        if doorplate_info:
            result = {
                'success': True,
                'doorplate_info': doorplate_info,
                'process_time': time.time() - start_time,
                'file_path': image_path
            }
        else:
            # 如果没有检测到门牌，尝试对整张图片进行OCR
            logger.info("未在检测区域找到门牌号，尝试对整张图片进行OCR")
            full_image_region = [{
                'x': 0,
                'y': 0,
                'w': image.shape[1],
                'h': image.shape[0],
                'image': image
            }]
            ocr_results = self.recognize_text(full_image_region)
            doorplate_info = self.post_process(ocr_results)
            
            if doorplate_info:
                result = {
                    'success': True,
                    'doorplate_info': doorplate_info,
                    'process_time': time.time() - start_time,
                    'file_path': image_path
                }
            else:
                result = {
                    'success': False,
                    'error': 'No doorplate number detected',
                    'process_time': time.time() - start_time,
                    'file_path': image_path
                }
        
        # 记录处理时间
        logger.info(f"处理完成，耗时: {result['process_time']:.2f}秒")
        return result
    
    def visualize_result(self, image_path, result, output_path=None):
        """
        可视化识别结果
        
        参数:
            image_path: 原始图片路径
            result: 识别结果
            output_path: 输出图片路径，默认为None
            
        返回:
            带有标注的图像
        """
        if not result['success']:
            logger.warning("无识别结果可视化")
            return None
            
        # 读取原始图像
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"无法读取图片进行可视化: {image_path}")
            return None
            
        # 在图像上标注识别结果
        for info in result['doorplate_info']:
            text = f"{info['door_number']} ({info['confidence']:.2f})"
            x, y = info.get('x', 10), info.get('y', 30)
            
            # 在图像上绘制文本背景
            (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(
                image,
                (x, y - text_height - 10),
                (x + text_width + 10, y + 10),
                (0, 255, 0),
                -1
            )
            
            # 在图像上绘制文本
            cv2.putText(
                image,
                text,
                (x + 5, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2
            )
        
        # 保存结果
        if output_path:
            # 确保输出目录存在
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            cv2.imwrite(output_path, image)
            logger.info(f"可视化结果已保存至: {output_path}")
            
        return image

def batch_process(recognizer, input_dir, output_dir=None, visualize=True):
    """
    批量处理图片
    
    参数:
        recognizer: 门牌号识别器实例
        input_dir: 输入图片目录
        output_dir: 输出结果目录，默认为None
        visualize: 是否生成可视化结果，默认为True
        
    返回:
        处理结果字典
    """
    # 确保输入目录存在
    if not os.path.exists(input_dir):
        logger.error(f"输入目录不存在: {input_dir}")
        return {'success': False, 'error': 'Input directory not found'}
        
    # 创建输出目录
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # 获取所有图片文件
    image_files = []
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
        image_files.extend(list(Path(input_dir).glob(ext)))
        image_files.extend(list(Path(input_dir).glob(ext.upper())))
        
    if not image_files:
        logger.warning(f"未在 {input_dir} 中找到图片文件")
        return {'success': False, 'error': 'No image files found'}
        
    # 处理每张图片
    all_results = {}
    success_count = 0
    
    for img_path in image_files:
        img_name = img_path.name
        logger.info(f"处理图片: {img_name}")
        
        try:
            # 识别门牌号
            result = recognizer.recognize(str(img_path))
            all_results[img_name] = result
            
            # 统计成功识别数
            if result['success']:
                success_count += 1
                
            # 可视化结果
            if visualize and output_dir and result['success']:
                output_path = os.path.join(output_dir, f"result_{img_name}")
                recognizer.visualize_result(str(img_path), result, output_path)
                
        except Exception as e:
            logger.error(f"处理图片 {img_name} 时出错: {str(e)}")
            all_results[img_name] = {
                'success': False, 
                'error': f'Processing error: {str(e)}',
                'file_path': str(img_path)
            }
            
        # 强制垃圾回收以释放内存
        import gc
        gc.collect()
    
    # 计算成功率
    success_rate = success_count / len(image_files) if image_files else 0
    logger.info(f"批处理完成: 共 {len(image_files)} 张图片，成功识别 {success_count} 张，成功率: {success_rate:.2%}")
    
    # 返回结果
    return {
        'success': True,
        'total': len(image_files),
        'success_count': success_count,
        'success_rate': success_rate,
        'results': all_results
    }

def visualize_statistics(batch_result, output_dir):
    """
    可视化批处理统计结果
    
    参数:
        batch_result: 批处理结果
        output_dir: 输出目录
    """
    if not batch_result['success'] or batch_result['total'] == 0:
        logger.warning("没有可视化的批处理结果")
        return

    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # 收集统计数据
    all_results = batch_result['results']
    pattern_types = []
    confidences = []
    door_numbers = []
    failure_reasons = []
    
    for img_name, result in all_results.items():
        if result['success']:
            for info in result['doorplate_info']:
                pattern_types.append(info.get('pattern_type', '未知类型'))
                confidences.append(info['confidence'])
                door_numbers.append(info['door_number'])
        else:
            failure_reasons.append(result.get('error', '未知错误'))
    
    # 绘制统计图表
    plt.figure(figsize=(15, 10))
    
    # 1. 成功率饼图
    plt.subplot(2, 2, 1)
    labels = ['成功', '失败']
    sizes = [batch_result['success_count'], batch_result['total'] - batch_result['success_count']]
    colors = ['#66b3ff', '#ff9999']
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    plt.axis('equal')
    plt.title('门牌号识别成功率')
    
    # 2. 门牌号类型分布
    if pattern_types:
        plt.subplot(2, 2, 2)
        pattern_counter = Counter(pattern_types)
        patterns = list(pattern_counter.keys())
        counts = list(pattern_counter.values())
        plt.bar(patterns, counts, color='skyblue')
        plt.title('门牌号类型分布')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
    
    # 3. 置信度分布直方图
    if confidences:
        plt.subplot(2, 2, 3)
        plt.hist(confidences, bins=10, color='lightgreen', edgecolor='black')
        plt.title('置信度分布')
        plt.xlabel('置信度')
        plt.ylabel('频率')
        
    # 4. 失败原因分析
    if failure_reasons:
        plt.subplot(2, 2, 4)
        reason_counter = Counter(failure_reasons)
        reasons = list(reason_counter.keys())
        counts = list(reason_counter.values())
        plt.barh(reasons, counts, color='salmon')
        plt.title('识别失败原因分析')
        plt.xlabel('失败次数')
        
    plt.tight_layout()
    stats_chart_path = os.path.join(output_dir, 'recognition_statistics.png')
    plt.savefig(stats_chart_path)
    plt.close()
    
    # 生成详细的门牌号列表
    if door_numbers:
        plt.figure(figsize=(10, 6))
        door_counter = Counter(door_numbers)
        # 取前15个最常见的门牌号
        most_common = door_counter.most_common(15)
        doors = [item[0] for item in most_common]
        counts = [item[1] for item in most_common]
        
        y_pos = np.arange(len(doors))
        plt.barh(y_pos, counts, align='center', color='lightblue')
        plt.yticks(y_pos, doors)
        plt.xlabel('出现次数')
        plt.title('最常见的门牌号')
        
        plt.tight_layout()
        common_doors_path = os.path.join(output_dir, 'common_doorplates.png')
        plt.savefig(common_doors_path)
        plt.close()
    
    # 生成置信度热图
    if confidences and len(door_numbers) == len(confidences):
        # 创建数据框
        data = {'门牌号': door_numbers, '置信度': confidences}
        df = pd.DataFrame(data)
        
        # 按门牌号分组计算平均置信度
        avg_conf = df.groupby('门牌号')['置信度'].mean().reset_index()
        
        # 只取前20个，避免图表过于拥挤
        if len(avg_conf) > 20:
            avg_conf = avg_conf.nlargest(20, '置信度')
        
        plt.figure(figsize=(12, 8))
        sns.barplot(x='门牌号', y='置信度', data=avg_conf, palette='viridis')
        plt.title('各门牌号的平均识别置信度')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        confidence_chart_path = os.path.join(output_dir, 'doorplate_confidence.png')
        plt.savefig(confidence_chart_path)
        plt.close()
        
    return {
        'stats_chart': stats_chart_path if 'stats_chart_path' in locals() else None,
        'common_doors': common_doors_path if 'common_doors_path' in locals() else None,
        'confidence_chart': confidence_chart_path if 'confidence_chart_path' in locals() else None
    }

def generate_summary_report(batch_result, vis_results, output_dir):
    """
    生成摘要报告
    
    参数:
        batch_result: 批处理结果
        vis_results: 可视化结果
        output_dir: 输出目录
    """
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    report_path = os.path.join(output_dir, 'recognition_summary_report.html')
    
    # 提取所有识别成功的门牌号
    door_numbers = []
    pattern_types = []
    
    for img_name, result in batch_result['results'].items():
        if result['success']:
            for info in result['doorplate_info']:
                door_numbers.append(info['door_number'])
                pattern_types.append(info.get('pattern_type', '未知类型'))
    
    # 计算门牌号类型分布
    pattern_distribution = dict(Counter(pattern_types))
    
    # 生成HTML报告
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>门牌号识别系统报告</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            h1, h2 {{ color: #333; }}
            .summary {{ background-color: #f0f0f0; padding: 15px; border-radius: 5px; }}
            .stats {{ margin-top: 20px; }}
            .chart {{ margin-top: 20px; text-align: center; }}
            img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px; padding: 5px; }}
            table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
            th, td {{ padding: 8px; text-align: left; border-bottom: 1px solid #ddd; }}
            th {{ background-color: #f2f2f2; }}
        </style>
    </head>
    <body>
        <h1>门牌号识别系统结果报告</h1>
        
        <div class="summary">
            <h2>识别概要</h2>
            <p><strong>总共处理图片:</strong> {batch_result['total']}张</p>
            <p><strong>成功识别图片:</strong> {batch_result['success_count']}张</p>
            <p><strong>成功率:</strong> {batch_result['success_rate']:.2%}</p>
            <p><strong>识别到的门牌号总数:</strong> {len(door_numbers)}个</p>
        </div>
        
        <div class="stats">
            <h2>门牌号类型分布</h2>
            <table>
                <tr>
                    <th>类型</th>
                    <th>数量</th>
                    <th>占比</th>
                </tr>
    """
    
    # 添加门牌号类型分布表格
    for pattern, count in pattern_distribution.items():
        percentage = count / len(pattern_types) if pattern_types else 0
        html_content += f"""
                <tr>
                    <td>{pattern}</td>
                    <td>{count}</td>
                    <td>{percentage:.2%}</td>
                </tr>
        """
    
    html_content += """
            </table>
        </div>
    """
    
    # 添加图表
    if vis_results:
        html_content += """
        <div class="charts">
            <h2>统计图表</h2>
        """
        
        if vis_results.get('stats_chart'):
            html_content += f"""
            <div class="chart">
                <h3>识别结果统计</h3>
                <img src="../{os.path.relpath(vis_results['stats_chart'], output_dir)}" alt="识别结果统计">
            </div>
            """
            
        if vis_results.get('common_doors'):
            html_content += f"""
            <div class="chart">
                <h3>常见门牌号分布</h3>
                <img src="../{os.path.relpath(vis_results['common_doors'], output_dir)}" alt="常见门牌号分布">
            </div>
            """
            
        if vis_results.get('confidence_chart'):
            html_content += f"""
            <div class="chart">
                <h3>门牌号识别置信度</h3>
                <img src="../{os.path.relpath(vis_results['confidence_chart'], output_dir)}" alt="门牌号识别置信度">
            </div>
            """
            
        html_content += """
        </div>
        """
    
    # 添加结论
    html_content += """
        <div class="conclusion">
            <h2>结论与建议</h2>
    """
    
    # 根据结果生成结论
    if batch_result['success_rate'] > 0.8:
        html_content += """
            <p>门牌号识别系统表现良好，大部分门牌号都被成功识别。</p>
        """
    elif batch_result['success_rate'] > 0.5:
        html_content += """
            <p>门牌号识别系统表现一般，约一半以上的门牌号被成功识别。建议优化图像预处理步骤以提高识别率。</p>
        """
    else:
        html_content += """
            <p>门牌号识别系统表现不佳，识别成功率较低。建议检查以下几点：</p>
            <ul>
                <li>图片质量是否清晰</li>
                <li>门牌号是否在图片中明显可见</li>
                <li>尝试调整图像预处理参数</li>
                <li>考虑使用更适合的OCR模型</li>
            </ul>
        """
    
    # 闭合HTML
    html_content += """
        </div>
    </body>
    </html>
    """
    
    # 写入HTML报告
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return report_path

def process_all_images():
    """处理所有图片并输出到results目录"""
    # 确保results目录存在
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    # 设置输入目录
    input_dir = os.path.join(script_dir, "img")
    
    # 初始化识别器
    recognizer = DoorplateRecognizer(
        use_gpu=False,
        lang="ch",
        max_image_size=4000,
        low_memory_mode=True
    )
    
    # 批量处理所有图片
    batch_result = batch_process(
        recognizer, 
        input_dir, 
        results_dir, 
        visualize=True
    )
    
    # 生成统计图表
    vis_results = visualize_statistics(batch_result, results_dir)
    
    # 生成总结报告
    if batch_result['success'] and batch_result['total'] > 0:
        report_path = generate_summary_report(batch_result, vis_results, results_dir)
        print(f"\n结果报告已生成: {report_path}")
    
    # 打印处理结果
    if batch_result['success']:
        print(f"\n共处理了 {batch_result['total']} 张图片，"
              f"成功识别 {batch_result['success_count']} 张，"
              f"成功率: {batch_result['success_rate']:.2%}")
        
        # 打印每个图片的处理结果
        print("\n各图片识别结果:")
        for img_name, result in batch_result['results'].items():
            if result['success']:
                door_numbers = [info['door_number'] for info in result['doorplate_info']]
                print(f"  {img_name}: 识别到门牌号 {', '.join(door_numbers)}")
            else:
                print(f"  {img_name}: 识别失败 - {result.get('error', '未知错误')}")
    else:
        print(f"\n处理失败: {batch_result.get('error', '未知错误')}")
    
    return batch_result

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='门牌号识别系统')
    parser.add_argument('--input', type=str, default='img', help='输入图片路径或目录')
    parser.add_argument('--output', type=str, default='results', help='输出结果目录')
    parser.add_argument('--gpu', action='store_true', help='是否使用GPU')
    parser.add_argument('--lang', type=str, default='ch', choices=['ch', 'en'], help='识别语言')
    parser.add_argument('--no-visual', action='store_true', help='不生成可视化结果')
    parser.add_argument('--no-report', action='store_true', help='不生成结果报告')
    parser.add_argument('--max-size', type=int, default=4000, help='处理图像的最大尺寸（像素）')
    parser.add_argument('--low-memory', action='store_true', help='启用低内存模式（适用于大图像）')
    parser.add_argument('--process-all', action='store_true', help='处理所有图片')
    
    args = parser.parse_args()
    
    # 如果input是img/testi.png且不存在，则创建测试图片
    if args.input == 'img/testi.png' and not os.path.exists(args.input):
        test_img_path = create_test_image()
        args.input = test_img_path
    elif args.input == 'img' and not os.listdir(args.input):
        # 如果img目录为空，创建测试图片
        test_img_path = create_test_image()
    
    # 如果指定处理所有图片
    if args.process_all:
        process_all_images()
        return
    
    # 初始化识别器
    recognizer = DoorplateRecognizer(
        use_gpu=args.gpu, 
        lang=args.lang,
        max_image_size=args.max_size,
        low_memory_mode=args.low_memory
    )
    
    # 确定是处理单个文件还是目录
    if os.path.isfile(args.input):
        # 处理单个文件
        result = recognizer.recognize(args.input)
        
        # 打印识别结果
        if result['success']:
            print("\n识别结果:")
            for info in result['doorplate_info']:
                print(f"门牌号: {info['door_number']}，置信度: {info['confidence']:.2f}")
        else:
            print(f"\n识别失败: {result.get('error', '未知错误')}")
            
        # 可视化结果
        if not args.no_visual:
            os.makedirs(args.output, exist_ok=True)
            output_path = os.path.join(args.output, f"result_{os.path.basename(args.input)}")
            if result['success']:
                visualized = recognizer.visualize_result(args.input, result, output_path)
                if visualized is not None:
                    print(f"可视化结果已保存至: {output_path}")
    
    else:
        # 处理目录
        batch_result = batch_process(
            recognizer,
            args.input,
            args.output,
            not args.no_visual
        )
        
        # 可视化统计结果
        if not args.no_visual:
            vis_results = visualize_statistics(batch_result, args.output)
        else:
            vis_results = None
            
        # 生成报告
        if not args.no_report and batch_result['success'] and batch_result['total'] > 0:
            report_path = generate_summary_report(batch_result, vis_results, args.output)
            print(f"\n结果报告已生成: {report_path}")
        
        # 打印批处理结果
        if batch_result['success']:
            print(f"\n批处理完成: 共 {batch_result['total']} 张图片，"
                  f"成功识别 {batch_result['success_count']} 张，"
                  f"成功率: {batch_result['success_rate']:.2%}")
            
            # 提供简要结论
            if batch_result['success_rate'] > 0.8:
                print("\n结论: 门牌号识别系统表现良好，识别准确率高。")
            elif batch_result['success_rate'] > 0.5:
                print("\n结论: 门牌号识别系统表现一般，有提升空间。")
            else:
                print("\n结论: 门牌号识别系统表现不佳，建议优化图像质量或识别算法。")
                
        else:
            print(f"\n批处理失败: {batch_result.get('error', '未知错误')}")

if __name__ == "__main__":
    # 直接执行process_all_images函数，处理所有图片
    process_all_images()