# 十类农林害虫目标检测数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3ab56122797142f9bc96ef21d60c300e.png)
## 1. 数据集基础概况
整套素材面向果蔬、大田经济作物虫害智能识别任务，图像总量**2815张**，任务为目标检测，共划分10类常见植食性害虫，实拍于田间叶片、作物茎秆场景，包含叶片遮挡、微小虫体、自然光强弱变化等田间真实工况。
标注兼容YOLO、VOC、COCO通用格式，仅1个数据集版本，无配套预训练模型，过滤模糊、虫体完全遮挡的无效图像，可直接用于多品类农业害虫分类检测模型训练。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b7a13520644d4b6c82e565cfdc17a345.png)

## 2. 数据集信息明细表（类别高亮）
| 数据类别 | 样本数量 | 标注格式 | 识别目标（高亮） | 应用价值 |
| ---- | ---- | ---- | ---- | ---- |
| 农田作物害虫实拍图像 | 2815张 | YOLO / VOC / COCO | 🔴苜蓿象甲、🔴黑色芫菁、🔴茶翅蝽、🔴马铃薯甲虫、🔴葡萄跳甲、🔴绿蝽、🔴条纹芫菁、🔴条纹跳甲、🔴牧草盲蝽、🔴二斑叶螨 | 智慧植保虫害识别训练素材、田间虫情监测视觉底座、适配植保设备轻量化多虫类检测算法 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/100aa0b1e7824e7daf80898e965ba46d.png)
## 3. YOLO 26轮完整训练代码
```python
from ultralytics import YOLO
# 轻量化检测模型，适配叶片上微小害虫识别
model = YOLO("yolov8s.pt")

# 26轮训练参数
train_output = model.train(
    data="farm_insects.yaml",
    epochs=26,
    imgsz=640,
    batch=6,
    device=0,
    patience=4
)

# 田间图像虫害推理
res = model.predict("crop_insect_sample.jpg", conf=0.22)
for img_res in res:
    img_res.save("insect_detect_output.jpg")
```
使用说明：数据集放置项目根目录，yaml文件录入全部10类害虫名称并划分训练/验证集，安装ultralytics库后直接运行。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/889fa74aa18f4906bf57abbd1cb6fba4.png)

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3be4601012c049ef819dac7ffbac2b5a.png)
## 4. 落地适配说明
数据集覆盖叶片堆叠遮蔽、毫米级小型螨类、异色虫体混杂等植保识别难点场景，训练后模型可精准区分10种不同作物害虫，自动统计田间各类虫害分布数量。
适配田间巡检无人机、果园定点监控、手持植保检测仪部署，支撑虫情预警、精准农药喷施、经济作物数字化病虫害管控流程。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/836e39f2483e461c9a2865c453dc7a57.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1c7fcd8ad3554cef948f7058c11ff817.png)

# #多类农业害虫检测数据集 #YOLO智慧植保识别 #农田虫害监测视觉素材 #果蔬大田十种害虫训练集
