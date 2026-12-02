# 车牌批量处理

打开 `run.py`，把 `IMAGE_FOLDER` 改成存放整车照片的目录。保留路径两侧的引号和前面的 `r`。保存后双击 `run.cmd`。会扫描子目录，支持 JPG、JPEG、PNG 和 BMP。

## 全流程效果

![车牌批处理全流程效果图](docs/full_pipeline_preview.jpg)

每次运行在 `results` 下生成一个带时间的结果目录。

| 路径 | 内容 |
| --- | --- |
| `blue/images/字符/`、`green/images/字符/` | 居中留边的单字符 PNG。同一车牌内的尺寸一致 |
| `blue/json/字符/`、`green/json/字符/` | 同名字符标注，标签来自整牌 OCR |
| `blue/`、`green/` | 蓝牌、绿牌分别归档，各自包含原始裁剪和透视校正图 |
| `detection/` | 整车角点图、检测坐标及待复核候选裁剪 |
| `blue/previews/`、`green/previews/` | 二值化图、字符框图和 OCR 标签对照图 |
| `batch_report.json` | 每张照片的检测结果，以及候选车牌的识别、分割或拒绝原因 |

绿牌分割会在实际字间空隙找切线。反光或边框干扰时，算法会在不同高度的文字区域提取笔画，根据第二个字符的位置限制首字范围，并合并首字的断笔。双层黄牌按上排到下排的顺序导出。黄、黑、白牌按种类分别存入 `yellow/`、`black/`、`white/`。识别分数偏低但已经完成分割的结果存入 `review/`，其中同样有单字图、掩膜和标注。

在当前工作区内，启动器可以使用已配置的 Python 环境。移到另一台 Windows 电脑时，可在项目目录用 Python 3.9 创建环境并安装依赖。

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

模型和部分代码来自 we0091234 的 [Chinese_license_plate_detection_recognition](https://github.com/we0091234/Chinese_license_plate_detection_recognition)。许可见 `LICENSE`。

透视校正按单层车牌类型选用实际宽高比。普通小型汽车蓝牌为 440 × 140 mm，新能源绿牌为 480 × 140 mm。类型由初次校正后的颜色与字符数联合判断。其他类型沿用四角点估算的尺寸。
