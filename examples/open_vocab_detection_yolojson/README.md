# Open-vocabulary detection → YOLOv8-like JSON (示例)

这个示例演示如何用“**文本抽标签的大模型** + **文本条件目标检测模型（开集检测）**”来实现一种“简单替代 YOLO”的流程：

1. 用户输入一句话（例如“我想识别图中的水面垃圾”）
2.（可选）用 LLM 从句子里抽取要识别的目标标签 `cls_name`（例如“水面垃圾”）
3. 用开集目标检测模型根据 `cls_name` 在图片中找目标并输出 bbox
4. 输出一个 **YOLOv8 风格** 的 JSON：`cls_id / cls_name / conf / x / y / w / h`（像素坐标，`x,y` 为中心点）

## 依赖安装（建议用 uv）

在仓库根目录执行：

```bash
uv pip install --upgrade "torch>=2.2" "transformers>=4.44" "pillow>=10.0"
```

如果你还想用 LangChain + vLLM/OpenAI 之类的模型做“中文句子 → 标签”的抽取（否则脚本会走简单的规则兜底）：

```bash
uv pip install --upgrade "langchain-openai>=0.2"
```

## 运行

```bash
python examples/open_vocab_detection_yolojson/run.py ^
  --text "我想识别图中的水面垃圾" ^
  --image "D:\path\to\image.jpg" ^
  --out-json "D:\path\to\result.json" ^
  --out-image "D:\path\to\boxed.jpg"
```

## 输出格式说明

- `x,y,w,h`：**像素坐标**，其中 `x,y` 是 bbox 中心点，`w,h` 为宽高（对齐 Ultralytics 常用的 `xywh`）
- `cls_id`：在本示例里等于文本查询列表里的索引（只有一个标签时就是 `0`）
- `conf`：模型置信度（0~1）

你可以根据业务需要再补充：

- 归一化坐标 `x_n,y_n,w_n,h_n`（除以图像宽高）
- `xyxy`（左上/右下）坐标
- 分割 mask（如果换成支持分割的模型）


