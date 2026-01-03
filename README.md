如何使用深度学习框架目标检测算法YOLOv8模型训练 昆虫类天牛检测数据集的  农业虫害天牛数据集的训练及应用
@[toc]
以上文字及代码仅供参考学习使用

农业虫害昆虫天牛检测数据集的训练及应用

**数据集描述
天牛检测数据集 1000张VOC/YOLO格式，数据集已划分**

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/45d3976496974911b7d6eeac4db34184.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/73d52f3e7a924c7d894dce0e2fe55368.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d4fba30f05c2485cac4fc4e0b91cd163.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8ab7e2dccf404a97a75429dacce8751c.png)
# 🚀 天牛检测数据集实战：基于 YOLOv8 的全流程指南

---

## 一、环境搭建

### 1. CUDA 驱动安装

首先，确保你的系统已正确安装了 NVIDIA 显卡驱动，并且支持 CUDA。可以通过运行以下命令来检查：

```bash
nvidia-smi
```

如果未安装，请访问 [NVIDIA 官网](https://developer.nvidia.com/cuda-downloads)下载并安装适合你系统的 CUDA Toolkit。

### 2. Anaconda 安装与 Python 虚拟环境创建

如果你尚未安装 Anaconda，可以从 [Anaconda官网](https://www.anaconda.com/products/distribution)下载并安装。

创建一个专门用于天牛检测的虚拟环境：

```bash
conda create -n beetle_detection python=3.9
conda activate beetle_detection
```

### 3. 必要依赖项安装

在激活的虚拟环境中，安装 PyTorch 和其他必要的库：

```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python matplotlib numpy
```

---

## 二、数据准备

假设tx 同学你的数据集已经按照 VOC 或者 YOLO 格式进行了划分，并且包括训练集和验证集。

**推荐的数据集目录结构：**

```
beetle_dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
data.yaml
```

**`data.yaml` 文件示例：**

```yaml
train: ./beetle_dataset/images/train
val: ./beetle_dataset/images/val

nc: 1 # 类别数量
names: ['beetle'] # 类别名称
```

---

## 三、模型训练

### 1. 下载官方预训练模型

YOLOv8 提供了一系列预训练模型，你可以根据需要选择合适的版本（如 `yolov8s.pt`）进行微调。

```bash
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
```

### 2. 开始训练

使用 Python API 训练模型：

```python
from ultralytics import YOLO

model = YOLO('yolov8s.pt')  # 加载预训练模型

results = model.train(
    data='path/to/data.yaml',  # 数据集配置文件路径
    epochs=100,                # 训练周期数
    imgsz=640,                 # 输入图像大小
    batch=16,                  # 每批次样本数量
    device=0,                  # 使用第0号GPU
    project='runs/detect/beetle',  # 结果保存位置
    name='exp',               # 实验名称
    save=True,                # 是否保存最佳模型
)
```

或者，使用命令行方式进行训练：

```bash
yolo task=detect mode=train model=yolov8s.pt data=path/to/data.yaml epochs=100 imgsz=640 batch=16 device=0 project=runs/detect/beetle name=exp
```

---

## 四、推理代码

### 1. 单张图片推理

```python
from ultralytics import YOLO
import cv2

model = YOLO('runs/detect/beetle/exp/weights/best.pt')  # 加载最佳权重

img = 'path/to/test/image.jpg'
results = model(img)

for r in results:
    im_array = r.plot()  # 绘制结果
    im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
    cv2.imshow('Detection Result', im)
    cv2.waitKey(0)
cv2.destroyAllWindows()
```

### 2. 视频流推理

```python
cap = cv2.VideoCapture('path/to/video.mp4')

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    for r in results:
        im_array = r.plot()
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
        cv2.imshow('Video Detection', im)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
```

---

## 五、评估模型性能

使用验证集对模型进行评估：

```python
from ultralytics import YOLO

model = YOLO('runs/detect/beetle/exp/weights/best.pt')

metrics = model.val(data='path/to/data.yaml')

print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.precision)
print("Recall:", metrics.box.recall)
```

---

