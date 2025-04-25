# 门牌号识别系统 (Doorplate Recognition System)

## 项目背景

门牌号识别系统是一个基于PaddleOCR的计算机视觉应用，能够自动从图像中识别和提取门牌号信息。该系统适用于城市管理、物流配送、自动驾驶等需要精准识别门牌号的场景，通过先进的深度学习技术和图像处理算法，即使在复杂背景和不同光照条件下也能准确识别门牌信息。

## 功能特点

- **多种门牌格式识别**：支持中文地址格式（如"123号"）、纯数字格式、字母数字混合格式
- **自动检测与定位**：智能检测图像中的门牌区域，无需手动裁剪
- **批量处理能力**：支持对目录下的所有图片进行批量识别
- **可视化结果展示**：在原图上标注识别结果，直观展示识别效果
- **统计数据分析**：生成识别成功率、门牌号类型分布等统计图表
- **HTML结果报告**：自动生成详细的识别结果摘要报告
- **低内存模式**：针对大型图像优化，自动缩放以避免内存溢出

## 安装说明

### 系统要求

- Python 3.7+
- CUDA支持（可选，用于GPU加速）
- 2GB以上可用内存

### 安装步骤

1. 克隆或下载本项目到本地

```bash
git clone https://github.com/yourusername/doorplate-recognition.git
cd doorplate-recognition
```

2. 创建并激活虚拟环境（推荐）

```bash
# 使用conda
conda create -n ocr_env python=3.8
conda activate ocr_env

# 或使用venv
python -m venv ocr_env
# Windows
ocr_env\Scripts\activate
# Linux/Mac
source ocr_env/bin/activate
```

3. 安装依赖包

```bash
pip install -r requirements.txt
```

## 使用方法

### 基本用法

1. 将需要识别的门牌图片放入`img`目录
2. 运行主程序

```bash
python main.py
```

3. 检查`results`目录中的识别结果

### 命令行参数

```bash
python main.py --help
```

主要参数说明：

- `--input`: 输入图片路径或目录，默认为"img"
- `--output`: 输出结果目录，默认为"results"
- `--gpu`: 启用GPU加速（需要CUDA支持）
- `--lang`: 识别语言，可选"ch"或"en"，默认为"ch"
- `--no-visual`: 不生成可视化结果
- `--no-report`: 不生成结果报告
- `--max-size`: 处理图像的最大尺寸（像素），默认为4000
- `--low-memory`: 启用低内存模式，适用于大图像
- `--process-all`: 处理所有图片

### 处理单张图片

```bash
python main.py --input path/to/your/image.jpg
```

### 批量处理目录

```bash
python main.py --input path/to/your/images/folder --output path/to/results
```

### 使用GPU加速

```bash
python main.py --gpu
```

### 低内存模式（适用于大型图像）

```bash
python main.py --low-memory --max-size 2000
```

## 目录结构

```
doorplate-recognition/
│
├── main.py            # 主程序
├── requirements.txt   # 依赖包列表
├── README.md          # 项目说明文档
│
├── img/               # 输入图片目录
│   ├── testi.png      # 示例测试图片
│   └── ...            # 其他待识别图片
│
├── models/            # 模型存放目录
│   ├── det/           # 检测模型
│   ├── rec/           # 识别模型
│   └── cls/           # 方向分类模型
│
└── results/           # 识别结果输出目录
    ├── result_*.png   # 标注后的图片
    ├── recognition_statistics.png  # 统计图表
    ├── common_doorplates.png       # 常见门牌号分布
    ├── doorplate_confidence.png    # 置信度分析
    └── recognition_summary_report.html  # 结果报告
```

## 识别结果说明

系统会生成以下几种结果：

1. **标注后的图片**：在原图上标注识别到的门牌号和置信度
2. **统计图表**：包含成功率饼图、门牌号类型分布、置信度分布等
3. **门牌号分布图**：展示最常见的门牌号及其出现频率
4. **置信度分析图**：各门牌号的平均识别置信度
5. **HTML摘要报告**：包含所有统计数据和建议的完整报告

## 常见问题与解决方案

### 内存不足错误

如果遇到内存不足错误，尝试以下解决方案：
```bash
python main.py --low-memory --max-size 2000
```

### 识别率低

1. 确保图片清晰，光线充足
2. 尝试使用不同的预处理参数
3. 检查门牌是否在图像中明显可见

### 模型下载失败

1. 检查网络连接
2. 手动下载模型文件并放入models目录
3. 使用代理或VPN

## 依赖项

详见`requirements.txt`文件。主要依赖包括：
- paddleocr
- opencv-python
- numpy
- matplotlib
- pandas
- seaborn
- imutils

## 许可证

MIT License

## 联系方式

如有问题或建议，请提交Issue或联系开发者邮箱：example@example.com

---

# requirements.txt

```
paddlepaddle>=2.4.0
paddleocr>=2.6.0
opencv-python>=4.5.0
numpy>=1.20.0
matplotlib>=3.4.0
pandas>=1.3.0
seaborn>=0.11.0
imutils>=0.5.4
requests>=2.25.0
Pillow>=8.0.0
scikit-image>=0.18.0
