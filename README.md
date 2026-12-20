# Multimodal Retrieval Project 4

基于 NumPy 复现 OpenCLIP ViT-B/32 的图像/文本编码器、图文相似度与对称对比损失，并扩展为 FastAPI + Uvicorn 的多模态检索 Web 应用，支持：

- 文字搜图（Text → Image）
- 上传图片搜配文（Image → Caption）
- Matplotlib 匹配分数柱状图，最高分高亮

---

## 1. 环境依赖

Python 3.9 或更新版本。在项目根目录执行：

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` 包含：

```text
numpy>=1.24
Pillow>=10
fastapi>=0.110
uvicorn>=0.29
python-multipart>=0.0.9
matplotlib>=3.7
```

---

## 2. 模型权重说明（重要）

本仓库未上传课程提供的大权重文件 `openclip.npz`。  
复现前请将课程发放的 **`openclip.npz`** 放到本项目根目录，与 `clip.py`、`test.py` 同级：

```text
project4-multimodal-student/
├── openclip.npz        <-- 放在这里
├── clip.py
├── image_encoder.py
├── text_encoder.py
├── test.py
├── build_gallery.py
├── app.py
├── demo_data/
└── gallery/
```

---

## 3. 数值与检索检查（必须通过）

```bash
python -B test.py --check
```

预期输出：

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = ...
...
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

该检查会重新计算 10 条演示数据的图像/文本特征，并与教师 FP32 参考特征比对，同时验证 5 个文搜图案例和 5 个图搜文案例。

---

## 4. 构建图库数据库

仓库中的 `gallery/` 已包含预生成的记录与特征。如需从头重建：

```bash
python build_gallery.py
```

生成文件：

```text
gallery/records.json
gallery/img_features.npy
gallery/text_features.npy
```

每条图库记录保存：

- `img`：图片路径
- `text` / `caption` / `headline`：文本信息
- `img_feature`：512 维归一化图像特征
- `text_feature`：512 维归一化文本特征

---

## 5. 启动 Web 应用

```bash
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```

浏览器打开：

```text
http://127.0.0.1:8000
```

如果 `gallery/` 不存在，首次请求会自动调用 `build_gallery.py` 构建。

---

## 6. Web 功能测试

### 文字搜图

输入：

```text
a panda
```

点击 **Search Photos**。

预期：

- Top-1 返回 Row 08 的熊猫图片；
- 匹配分数约 `0.713`；
- 下方分数柱状图第 8 根柱子高亮。

### 图片搜配文

在 **Image → Caption Search** 上传：

```text
demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg
```

预期：

- Top-1 返回 Row 08 的 caption / headline；
- 匹配分数约 `0.812`；
- 分数柱状图第 8 根柱子高亮。

---

## 7. 命令行与交互模式

```bash
python -B test.py --text "a panda"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python -B test.py --interactive
```

交互模式下输入文字或图片路径查询，输入 `q` 退出。

---

## 8. 核心实现说明

- `image_encoder.py`：TODO-01 至 TODO-06，Patch 分块、多头注意力、Transformer Block、CLS 池化与单位化；
- `text_encoder.py`：TODO-07，因果文本 Transformer、EOT 池化、投影与单位化；
- `clip.py`：TODO-08、TODO-09，图文相似度与对称 CLIP 对比损失；
- `build_gallery.py`：构建本地图库 JSON + NumPy 特征；
- `app.py`：FastAPI 检索页面、文字搜图、图片搜文和 Matplotlib 分数图。

主要维度变化：

- 图像：`[B,3,224,224] → [B,49,3072] → [B,50,768] → [B,512]`
- 文本：`[B,77] → [B,77,512] → EOT 池化 → [B,512]`
- 相似度：`query_feature @ img_feature` 或 `query_feature @ text_feature`

---

## 9. 目录结构

```text
.
├── app.py
├── build_gallery.py
├── clip.py
├── helpers.py
├── image_encoder.py
├── preprocess_image.py
├── preprocess_text.py
├── test.py
├── requirements.txt
├── demo_data/
│   ├── cases.json
│   ├── reference.npz
│   ├── data.csv
│   └── images/
├── gallery/
│   ├── records.json
│   ├── img_features.npy
│   └── text_features.npy
└── README.md
```

---

## 10. 复现命令汇总

```bash
python -m pip install -r requirements.txt
# 将课程提供的 openclip.npz 放到项目根目录
python -B test.py --check
python build_gallery.py
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```
