<div align="center">

# SVG Vectorizer Ultra

**雙領域全自動純向量 SVG 轉換引擎 — 支援賽璐璐插畫與寫實連續色調圖像**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Pure SVG](https://img.shields.io/badge/Output-100%25%20Pure%20SVG-orange.svg)](#核心特色)

**繁體中文** | [English](./README.en.md)

</div>

---

`vectorize_ultra.py` 是一支單檔、無硬編碼的點陣轉純向量 SVG 引擎。程式會自動分析輸入圖片的線條銳利度與色彩分佈，在 **賽璐璐線稿引擎（`cel`）** 與 **寫實連續色調引擎（`photo`）** 之間自動切換，輸出 **100% 原生標準 SVG 幾何**（零 `<image>` 點陣嵌入、零 `data:` URI、零 `<filter>` 高斯模糊濾鏡）。

## 視覺效果對比（原圖 PNG vs. Ultra 純向量 SVG）

### 1. 賽璐璐插畫（自動判定 `cel` 模式）

<table>
  <thead>
    <tr>
      <th align="center">原圖 PNG（2.75 MB 點陣）</th>
      <th align="center">Ultra 純向量 SVG（124.7 KB，396 路徑）</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" width="50%">
        <img src="./examples/dragon_girl_orig.png" alt="龍娘原圖 PNG" width="380"/>
      </td>
      <td align="center" width="50%">
        <img src="./examples/dragon_girl_ultra.svg" alt="龍娘 Ultra 純向量 SVG" width="380"/>
      </td>
    </tr>
  </tbody>
</table>

> 可直接點開 [examples/dragon_girl_ultra.svg](./examples/dragon_girl_ultra.svg) 放大至 800% 檢視：無黑線抗鋸齒碎屑、無髮絲鋸齒斷層，完整保留柔霧腮紅、`///` `//` 腮紅斜線、雙中國結鏤空、龍尾鱗片與 0 px 溢漏色輪廓。

### 2. 寫實／連續色調藝術（自動判定 `photo` 模式）

<table>
  <thead>
    <tr>
      <th align="center">原圖 PNG（2.22 MB 點陣）</th>
      <th align="center">Ultra 純向量 SVG（947.9 KB，PSNR 32.73 dB）</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" width="50%">
        <img src="./examples/starlight_portrait_orig.png" alt="寫實貓耳女神原圖 PNG" width="380"/>
      </td>
      <td align="center" width="50%">
        <img src="./examples/starlight_portrait_ultra.svg" alt="寫實貓耳女神 Ultra 純向量 SVG" width="380"/>
      </td>
    </tr>
  </tbody>
</table>

> 點開 [examples/starlight_portrait_ultra.svg](./examples/starlight_portrait_ultra.svg) 檢視五官光影、眼睫毛、星飾金屬反光與柔霧肌膚漸層，全部皆由原生貝茲路徑與漸層構成。

---

## 核心特色

- **100% 純標準向量 SVG**：僅輸出原生 `<path>`、`<ellipse>`、`<circle>`、`<linearGradient>`、`<radialGradient>` 與 `<clipPath>`，完全不含點陣圖嵌入或濾鏡。
- **全自動雙領域分流**：依據 Lab 亮度梯度、暗線比例與色階分佈自動切換 `cel`（插畫／Logo／線稿）或 `photo`（人像／厚塗／照片），亦支援 `--mode` 手動指定。
- **4/3/2 自由度 G1 平滑貝茲曲線＋零漂移區段整併**：尖角維持自由切線以拉長單段弧線、平滑分段點強制 G1 切線連續，並直接對原始子像素折線驗證誤差，有效壓低錨點數且不內縮輪廓。
- **賽璐璐抗鋸齒去屑＋底層壓入防裂縫（Tuck-Under Planar Overlap）**：自動消除黑線旁 1–2 px 共線抗鋸齒碎屑；相鄰非暗色塊改由下層色塊沿法線向內壓入 0.55 px，**0 條額外隱藏補縫路徑**，於白底／黑底／透明底均無裂縫，匯入 Illustrator／Figma／Inkscape 圖層乾淨可編輯。
- **寫實多尺度光影引擎**：採用 O(1) 16 階動差仿射平面 RAG、雙尺度放射柔光疊加、跨接縫柔化過渡，以及 Playwright Chromium 閉迴路殘差細節合成（無 Chromium 環境時自動降級輸出結構＋柔光純向量版）。

---

## 實測基準數據（Chromium 1× 原生渲染評測）

| 測試圖片 / 方案 | 檔案大小 | 路徑數（補縫） | 總錨點數（`L` 折線） | PSNR / 前景 | SSIM | ΔE 均值 | 溢色 / 漏色 | Chamfer 距離 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 龍娘（第三方商業向量化基準） | 131.0 KB | 473（0） | 3,886（742） | 28.55 / 25.09 dB | 0.97380 | 3.93 | 119 / 164 px | 0.266 / 0.233 |
| **龍娘（SVG Vectorizer Ultra）** | **124.7 KB** | **396（0）** | **4,220（663）** | **30.42 / 26.60 dB** | **0.97980** | **3.17** | **0 / 0 px** | **0.204 / 0.209** |
| **紫藍星光貓耳女神（Ultra `photo`）** | **947.9 KB** | **6,150（0）** | **55,593（18,760）** | **32.73 dB**（臉部 **32.49 dB**） | **0.90019** | **2.28** | — | — |

---

## 快速開始

### 1. 安裝相依套件

請使用 Python 3.10 以上版本。執行 `python -m pip install -r requirements.txt` 安裝核心相依套件，或用 `python -m pip install .` 依照 `pyproject.toml` 安裝模組。若要啟用照片精修，請執行以下兩行。

```bash
python -m pip install ".[photo]"
python -m playwright install chromium
```

> **備註**：`playwright` 僅用於 `photo` 模式的閉迴路微細節精修階段。若環境未安裝 Chromium 或僅使用 `cel` 模式，程式仍可正常運作並自動降級保留結構漸層與雙尺度柔光成果。

### 2. 執行轉換

```bash
# 自動偵測圖片類型（cel / photo）並轉換
python vectorize_ultra.py input.png output.svg

# 省略輸出檔名時，預設輸出為 input_ultra.svg
python vectorize_ultra.py input.png

# 手動指定模式
python vectorize_ultra.py illustration.png out.svg --mode cel
python vectorize_ultra.py portrait.png out.svg --mode photo
```

### 桌面批次轉換、測試與 Windows 打包

使用含 Tkinter 的 Python 執行 `python ultra_gui.py`。多選圖片或在 Windows 拖入檔案，選擇模式及輸出資料夾後開始批次轉換。同名輸出會自動加上流水號。取消會略過排隊中的圖片。只有照片精修時才會啟動 Chromium。命令列可用 `--max-pixels 16000000` 設定輸入像素上限。

在專案根目錄執行 `python -m unittest discover -s tests -v` 跑完整測試。

在 Windows x64 的 PowerShell 依序執行 `python -m pip install ".[photo,build]"`、`python -m playwright install chromium`、`.\build_ultra.ps1` 即可打包。腳本會從 Playwright 預設快取納入 Chromium headless shell，並覆寫根目錄的 `Ultra.exe`。

---

## 引擎管線概覽

```mermaid
flowchart LR
    A["輸入點陣圖 (PNG / JPG / RGBA)"] --> B{"自動領域判別"}
    B -->|"賽璐璐 / 線稿 / Logo"| C["2x 超採樣 + 共線去鋸齒<br/>Lab K-Means++ & RAG"]
    C --> D["平滑區合併 + 暗線 AA 碎屑消除<br/>零內縮保尖角 Taubin 平滑"]
    D --> E["G1 貝茲擬合 + 底層壓入防裂縫<br/>線性漸層 + 柔霧腮紅放射漸層"]
    B -->|"寫實 / 厚塗 / 連續色調"| F["顯著度加權 SLIC + 子分割<br/>O(1) 16動差仿射平面 RAG"]
    F --> G["共享 G1 貝茲網格 + 2D 漸層<br/>雙尺度 3D 柔光疊加"]
    G --> H["Chromium 閉迴路反饋<br/>跨縫柔化 + 平滑貝茲殘差細節"]
    E --> I["100% 純標準向量 SVG"]
    H --> I
```

---

## 授權條款（License）

- **程式碼授權**：整個專案（含命令列、桌面工具、測試、打包腳本與文件）採用 [MIT License](./LICENSE) 開源授權。
- **示範圖檔說明**：`examples/` 目錄內附帶之測試原圖皆為 AI 生成圖像，連同示範 SVG 成果僅供向量化效果展示與技術基準比對使用，不包含於程式碼 MIT 授權範圍內。
