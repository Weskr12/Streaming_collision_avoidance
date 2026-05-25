# Undergraduate_Project — 360° 雙鏡頭防撞辨識

YOLO 物件偵測 + Depth Pro 單眼深度 + ByteTrack 多物件追蹤的整合 pipeline，
可離線跑單一影片，也可走 360° 雙鏡頭即時模式（USB / RTSP / 兩支預錄影片）。
主程式：[`collision_avoidance/monitorVehicle.py`](collision_avoidance/monitorVehicle.py)。

## 目錄

- [快速開始](#快速開始)
- [專案結構](#專案結構)
- [安裝環境](#安裝環境)
- [需要先下載的檔案](#需要先下載的檔案)
- [執行方式](#執行方式)
- [輸出檔案](#輸出檔案)
- [Depth backend 切換 + engine 重建](#depth-backend-切換--engine-重建)
- [常見問題](#常見問題)
- [相關文件](#相關文件)

---

## 快速開始

組員拿到 repo 後最少要做的事：

```powershell
# 1. 環境
conda create -n Project python=3.11 -y
conda activate Project
# 從 pytorch.org 選對 CUDA 版本裝 torch (例如 CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install ultralytics opencv-python numpy pillow lap
# 即時模式 + TRT backend 額外需要
pip install tensorrt onnxruntime-gpu

# 2. 把權重檔放到指定位置 (見下方「需要先下載的檔案」)
#    - model/weights/best.pt
#    - checkpoints/depth_pro.engine

# 3. 開 collision_avoidance/monitor_vehicle/config.py，挑模式 (見下方「執行方式」)

# 4. 從 repo 根目錄執行
python collision_avoidance/monitorVehicle.py
```

按 `q` 或 `Esc`、或關掉任一 OpenCV 視窗就會結束。

---

## 專案結構

```text
Undergraduate_Project/
├── README.md                                  ← 本檔
├── collision_avoidance/
│   ├── monitorVehicle.py                      ← 主入口 (shim + mode dispatch)
│   ├── REALTIME_README.md                     ← 即時 / 360° 模式說明
│   ├── REALTIME_PORT_NOTES.md                 ← 即時模式 port 歷程
│   ├── preview_camera.py                      ← 360° 相機 standalone 預覽
│   └── monitor_vehicle/                       ← 主程式 sub-package
│       ├── config.py                          ← 所有可調參數 (改這個!)
│       ├── pipeline.py                        ← 5 個 entrypoint 跟 per-frame 流程
│       ├── camera_input.py                    ← 360° stream + playlist
│       ├── paths.py                           ← 路徑自動發現 + 輸出檔名
│       ├── runtime.py                         ← device / dtype 選擇
│       ├── risk.py                            ← TTC + risk 等級
│       ├── utils.py
│       ├── bytetrack_realtime.yaml            ← 寬鬆 tracker 設定
│       ├── depth/
│       │   ├── backends.py                    ← depth_pro / _onnx / _trt loaders
│       │   ├── calibration.py
│       │   └── roi.py
│       ├── detection/
│       │   ├── yolo_tracker.py
│       │   └── bbox.py
│       ├── tracking/
│       │   ├── state.py
│       │   └── smoothing.py
│       └── output/
│           ├── payload.py                     ← JSON / JSONL 寫入
│           ├── annotations.py                 ← 影格標註
│           ├── radar_panel.py                 ← per-view + 360° radar 繪製
│           └── control_panel.py               ← CONTROLS 視窗
│
├── tools/                                     ← Engine 構建工具
│   ├── export_depth_pro_onnx.py               ← .pt  -> .onnx
│   ├── build_depth_pro_engine.py              ← .onnx -> .engine (FP16)
│   ├── build_depth_pro_engine_int8.py         ← .onnx -> .engine (INT8)
│   ├── ablate_depth_percentiles.py
│   ├── analyze_depth_stability.py
│   └── dev/                                   ← 環境檢查 / smoke test
│       ├── README.md
│       ├── env_check.py
│       ├── trt_check.py
│       ├── test_onnx.py / test_trt.py / smoke_trt.py
│       ├── compare_int8_fp16.py
│       ├── test_playlist.py
│       └── video_info.py
│
├── model/weights/                             ← YOLO 權重 (放在這)
│   └── best.pt                                ← 自己放
├── checkpoints/                               ← Depth Pro 權重 (放在這)
│   └── depth_pro.engine                       ← 自己產生
├── dataset/                                   ← 測試影片 (放在這)
├── output/                                    ← 自動生成,不會 push
├── third_party/
│   └── ml_depth_pro/src/depth_pro/            ← 已 vendor,免 clone
├── .claude/                                   ← Claude Code 設定
└── .claude_archive/                           ← 過時但保留的快照 (參考用)
```

> **不在這個 repo 裡的東西**：`tests/`、`.vscode/`、`yolov8n.pt`、`bus.jpg` 都被 `.gitignore`
> 排除或不會 push；`traffic_sign/` 是另一個獨立 repo（在 `C:\Users\User\Desktop\CW\Project\traffic_sign`），不屬於這裡。

---

## 安裝環境

### 系統需求

| 項目 | 建議 | 備註 |
|---|---|---|
| Python | 3.10 或 3.11 | 走 3.12 ultralytics 還沒完全支援 |
| OS | Windows 11 | Linux 可行但路徑要自己調 |
| GPU | NVIDIA + CUDA 12.x | TRT backend 必需；CPU 也能跑但很慢 |
| VRAM | ≥ 8 GB | 雙鏡頭模式會載兩份 YOLO，多吃 100–300 MB |

### 套件安裝順序

**1. PyTorch**（先裝，因為它決定 CUDA 版本）

到 [pytorch.org](https://pytorch.org/get-started/locally/) 選對 CUDA 版本，例如：

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**2. 核心 pipeline 套件**

```powershell
pip install ultralytics opencv-python numpy pillow
```

**3. ByteTrack 追蹤 (即時模式必需)**

```powershell
pip install lap
```

沒裝 `lap` 的後果：YOLO 內部 fallback 到純 detect，沒有 track ID → 雷達一片空白。
詳見 [REALTIME_PORT_NOTES.md §4](collision_avoidance/REALTIME_PORT_NOTES.md)。

**4. Depth backend 套件（看你要走哪個 backend）**

| Backend (`config.py` 設定) | 需要的套件 |
|---|---|
| `"depth_pro"` (PyTorch) | (上面那些就夠) |
| `"depth_pro_onnx"` | `pip install onnxruntime-gpu` |
| `"depth_pro_trt"` (**預設**) | `pip install tensorrt polygraphy` |
| `"depth_anything"` (不推薦) | `pip install transformers accelerate` |

**5. （Engine 重建才需要）**

```powershell
pip install onnx onnxruntime  # 給 export_depth_pro_onnx.py 用
```

### 驗證安裝

```powershell
python tools/dev/env_check.py    # 各模組 import + 版本
python tools/dev/trt_check.py    # TensorRT + fp16/int8 支援
```

---

## 需要先下載的檔案

repo 不會 push 大檔（見 [.gitignore](.gitignore)），組員自己準備：

### 1. YOLO 權重 → `model/weights/best.pt`

`monitor_vehicle/config.py` 的 `YOLO_MODEL_NAME` 預設指向 `best0418.pt`。
換成自己的 weights 改這個常數，或是把檔案命名為 `best0418.pt`。

### 2. Depth Pro 權重 → `checkpoints/depth_pro.engine`

預設 `DEPTH_BACKEND = "depth_pro_trt"` 只需要 `.engine`。
TensorRT engine **不能跨機共用**（綁 GPU 型號 + driver + TRT 版本），所以每台機器自己產生。

**從零產生 engine 的完整流程**：

```powershell
# (a) 下載官方 depth_pro.pt 放到 checkpoints/depth_pro.pt
#     來源: https://github.com/apple/ml-depth-pro

# (b) .pt -> .onnx + .onnx.data  (~30 秒)
python tools/export_depth_pro_onnx.py

# (c) .onnx -> .engine  (FP16, 10-30 分鐘)
python tools/build_depth_pro_engine.py
```

不想搞 engine？把 `DEPTH_BACKEND` 改成 `"depth_pro"`，只放 `depth_pro.pt`（會慢 5–8 倍）。

### 3. 測試影片 → `dataset/`

例如 `dataset/close0.MP4`、`dataset/real_front_short.mp4`、`dataset/real_back_short.mp4`。

### 4. Depth Pro source（已內建免下載）

`third_party/ml_depth_pro/src/depth_pro/` 已經 vendor 進 repo，不用再 clone 官方 `ml-depth-pro`。

---

## 執行方式

所有跑法都用同一個入口：

```powershell
python collision_avoidance/monitorVehicle.py
```

差別只在 [`monitor_vehicle/config.py`](collision_avoidance/monitor_vehicle/config.py) 的旗標。

### 5 種 mode 選擇表

| 想跑什麼 | `config.py` 旗標 |
|---|---|
| 單一影片離線（寫 MP4 + JSONL） | `INPUT_VIDEO_NAME = "<檔名>"` + 所有 `*_MODE` 都是 False |
| 單一影片即時預覽 | `ONE_VIDEO_PLAYBACK_MODE = True` + `ONE_VIDEO_PATH = r"..."` |
| 兩支預錄影片即時預覽 | `TWO_VIDEO_PLAYBACK_MODE = True` + `TWO_VIDEO_FRONT_PATH` / `TWO_VIDEO_REAR_PATH` |
| 360° 相機即時預覽 | `STREAM_ENABLED = True` + `LIVE_DISPLAY_MODE = True` |
| 360° 相機寫 MP4 + JSONL | `STREAM_ENABLED = True` + `LIVE_DISPLAY_MODE = False` |

派發優先序：**ONE_VIDEO > TWO_VIDEO > STREAM+LIVE > STREAM(disk) > 單檔**。
所有即時 / 360° 模式的詳細說明（視窗、CONTROLS、雷達、限制）請看
[**collision_avoidance/REALTIME_README.md**](collision_avoidance/REALTIME_README.md)。

### Smoke test / 全量執行

`config.py` 還有兩個旗標：

```python
RUN_SMOKE_TEST       = False    # True -> 跑 SMOKE_TEST_MAX_FRAMES 幀後驗證 schema
RUN_FULL_PIPELINE    = True     # True -> 全片執行
SMOKE_TEST_MAX_FRAMES = 100
```

通常 smoke test 給 CI / 第一次驗證用，正式跑就只開 `RUN_FULL_PIPELINE`。

---

## 輸出檔案

`monitor_vehicle/paths.py` 自動產生路徑。實際結構：

```text
output/
├── calibration/
│   └── depth_calibration.json                 ← 只有非 depth_pro backend 才需要
├── <video_basename>/                          ← 單檔模式 (例: close0/)
│   ├── <name>_mvp_annotated.mp4
│   ├── <name>_radar_timeline.jsonl            ← 每幀一行
│   └── <name>_radar_timeline.pretty.json      ← 整檔 pretty-print
└── <stream_basename>/                         ← 360° 模式 (例: stream_usb0/)
    ├── front/
    │   ├── <name>_front_mvp_annotated.mp4
    │   ├── <name>_front_radar_timeline.jsonl
    │   └── <name>_front_radar_timeline.pretty.json
    └── rear/
        └── (同上)
```

即時預覽模式（`*_PLAYBACK_MODE = True` / `LIVE_DISPLAY_MODE = True`）**不寫**任何檔案，
只開 OpenCV 視窗。

---

## Depth backend 切換 + engine 重建

`config.py` 的 `DEPTH_BACKEND` 可選：

| 值 | 需要的檔 | 速度（RTX 4060 大概值） |
|---|---|---|
| `"depth_pro"` | `checkpoints/depth_pro.pt` | ~250–400 ms / frame |
| `"depth_pro_onnx"` | `checkpoints/depth_pro.onnx` + `.onnx.data` | ~120–200 ms / frame |
| `"depth_pro_trt"` (**預設**) | `checkpoints/depth_pro.engine` | ~40–80 ms / frame |

INT8 engine 由 `tools/build_depth_pro_engine_int8.py` 產生（需要校準資料）。
INT8 vs FP16 的速度 / 精度比對：`python tools/dev/compare_int8_fp16.py`。

### Engine 何時要 rebuild

下列任何一件事都可能讓現有的 `.engine` 失效，需要 rebuild：

- 換 GPU（即使同代不同型號）
- 升級 NVIDIA driver
- 升級 TensorRT 版本
- 重灌系統

Rebuild 需要 `.onnx` + `.onnx.data`（沒有的話從 `.pt` 重 export，多花 30 秒）。
這個 repo 預設不附 `.pt` / `.onnx`，請參照上面「需要先下載的檔案」第 2 點。

---

## 常見問題

**Q: 雷達視窗一片空白**
A: 99% 是沒裝 `lap`。`pip install lap` 後再跑。詳見
[REALTIME_PORT_NOTES.md §4](collision_avoidance/REALTIME_PORT_NOTES.md)。

**Q: REAR 視角拿不到 track ID（front 正常）**
A: 已經修了，dual 模式會載兩份 YOLO model。如果你改過 pipeline.py 拿掉這個分離，
   就會復發。詳見 [REALTIME_PORT_NOTES.md §5](collision_avoidance/REALTIME_PORT_NOTES.md)。

**Q: TRT engine 載入失敗 / `IRuntime::deserializeCudaEngine` 報錯**
A: GPU / driver / TRT 版本變過了。Rebuild engine（見上面）。

**Q: CUDA out of memory**
A: 雙鏡頭模式吃比較兇。降低 `VIEW_OUTPUT_WIDTH/HEIGHT`、把 `DEPTH_INFER_INTERVAL_S` 拉大，
   或把 `DEPTH_PRO_ENABLED` 關掉只看 YOLO。

**Q: 影片播放速度跟期望不一樣**
A: `TWO_VIDEO_PLAYBACK_FPS` / `ONE_VIDEO_PLAYBACK_FPS` 控制播放速率。
   `None` = 跟原始 FPS、`0` = 全速、`N` = 限制 N fps。

**Q: 想看影片資訊**
A: `python tools/dev/video_info.py`（自己改檔案頂部的 video 清單）。

---

## 相關文件

| 文件 | 內容 |
|---|---|
| [collision_avoidance/REALTIME_README.md](collision_avoidance/REALTIME_README.md) | 即時 / 360° 模式完整使用說明 |
| [collision_avoidance/REALTIME_PORT_NOTES.md](collision_avoidance/REALTIME_PORT_NOTES.md) | 即時模式從舊版 port 到新版的完整改動紀錄（包含 3 個 bug fix 的根因分析） |
| [tools/dev/README.md](tools/dev/README.md) | 環境檢查 / backend smoke test / 量化比較腳本 |
| [.claude_archive/README.md](.claude_archive/README.md) | 過時但保留的快照（merge 前的 pipeline / pt-only backup 等） |
| `collision_avoidance/monitor_vehicle/config.py` | 所有可調參數，每個常數都有註解 |

---

## 注意事項

1. **主程式不是正式 CLI 工具** — 所有設定都改 `config.py`，沒有 argparse。
2. **大檔不會 push** — `.pt` / `.engine` / `dataset/` / `output/` / `third_party/`
   都被 `.gitignore` 排除，組員自己準備。
3. **GPU 強烈建議** — CPU 也能跑但 Depth Pro 慢到接近不可用。
4. **Windows 路徑** — `config.py` 的影片路徑都是絕對路徑，跨機器要自己改。
#   S t r e a m i n g _ c o l l i s i o n _ a v o i d a n c e  
 