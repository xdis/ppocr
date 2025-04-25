from paddleocr import PaddleOCR
import os

def create_paddleocr(use_angle_cls=True, use_gpu=False, lang="ch", show_log=True):
    """创建PaddleOCR实例，自动处理路径问题"""
    # 获取当前脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 构建模型路径
    det_path = os.path.join(script_dir, "models", "det", "ch_PP-OCRv3_det_infer")
    rec_path = os.path.join(script_dir, "models", "rec", "ch_PP-OCRv3_rec_infer")
    cls_path = os.path.join(script_dir, "models", "cls", "ch_ppocr_mobile_v2.0_cls_infer")
    
    # 检查模型文件是否存在
    det_model = os.path.join(det_path, "inference.pdmodel")
    rec_model = os.path.join(rec_path, "inference.pdmodel")
    cls_model = os.path.join(cls_path, "inference.pdmodel")
    
    # 统一使用正斜杠格式
    det_path = det_path.replace("\\", "/")
    rec_path = rec_path.replace("\\", "/")
    cls_path = cls_path.replace("\\", "/")
    
    # 创建OCR实例
    return PaddleOCR(
        use_angle_cls=use_angle_cls,
        use_gpu=use_gpu,
        lang=lang,
        show_log=show_log,
        det_model_dir=det_path,
        rec_model_dir=rec_path,
        cls_model_dir=cls_path
    )