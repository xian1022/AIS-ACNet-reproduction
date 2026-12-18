# AIS-ACNet 小規模復現實驗

- 姓名：何品賢
- 學號：C112181113

這是在 Google Colab 免費 T4 GPU 上，用 10 天的 AIS（船舶自動識別系統）資料，小規模復現 AIS-ACNet 船舶軌跡預測模型的課堂實驗。

- 論文：*Deep Learning Framework for Vessel Trajectory Prediction Using Auxiliary Tasks and Convolutional Networks*（Engineering Applications of Artificial Intelligence, 2024）
- 原始程式：<https://github.com/yuyolshin/AIS-ACNet>（本 repo **不包含**原始程式碼，執行時由筆記本自動 `git clone`）

## 實驗設計

| 項目 | 設定 |
|---|---|
| 資料 | MarineCadastre 2017 年 1 月 UTM Zone 15，取 1/1–1/10，休士頓港周邊（北緯 28.8–29.8、西經 94.25–95.25） |
| 任務 | 用過去 15 分鐘的軌跡，預測未來 15 分鐘 |
| 切分 | 依時間順序：訓練 70%、驗證 10%、測試 20%（同原始程式） |
| 樣本數 | 14,353 個時間窗（訓練 10,048／驗證 1,435／測試 2,870），每個樣本平均 125 艘船 |
| 訓練 | 50 個 epoch（論文 200），batch size 32，學習率 1e-3 |
| 指標 | ADE（平均位移誤差，整段預測的平均距離誤差）、FDE（最終位移誤差，第 15 分鐘的距離誤差） |

比較三組：

| 組別 | 說明 |
|---|---|
| A. 等速推算 | 不訓練，用最後兩點的位移直線外推 |
| B. AIS-ACNet 完整版 | 航速、航向輔助任務損失權重 0.2（同原始程式） |
| C. 拿掉輔助任務 | 輔助任務損失權重 0（航速、航向仍作為輸入），用來驗證論文「輔助任務有幫助」的主張 |

## 結果（測試集）

| 組別 | ADE (m) | FDE (m) | 最佳 epoch |
|---|---:|---:|---:|
| A. 等速推算 | **410** | 910 | – |
| B. AIS-ACNet | 493 | 764 | 46 |
| C. 無輔助任務 | 523 | **762** | 49 |

- **輔助任務有幫助（ADE）**：B 比 C 的 ADE 低 5.7%，方向與論文主張一致；FDE 兩者幾乎相同。
- **深度模型的長期預測較好**：B、C 的 FDE 都比等速推算低約 16%，但 ADE 反而比等速推算高約 20%，代表模型在預測前段（短時間）不如直線外推。
- **訓練可能還不夠**：最佳 epoch 落在 46、49，接近 50 的上限，驗證曲線也還在波動，延長訓練可能還會進步。
- 論文報告的數字是用整個月資料、200 個 epoch，與本實驗設定不同，**不適合直接比較數值**。

![訓練曲線](results/curves_10d.png)

![預測軌跡示意](results/examples_10d.png)

黑：歷史 15 分鐘｜綠：真實未來 15 分鐘｜虛線：各方法的預測。

## 與原論文／原始程式的差異

| 項目 | 原論文／原始程式 | 本實驗 |
|---|---|---|
| 資料期間 | 2017 年 1 月整個月 | 前 10 天 |
| 時間解析度 | 程式沒有重新取樣（原作者的 `15.csv` 前處理未公開） | 原始資料每船約 60–90 秒回報一次；線性內插到每分鐘格點，只補 5 分鐘以內的缺口，航向取前一筆 |
| 訓練 epoch | 200 | 50 |
| 輔助損失 | 程式呼叫未定義的 `loss2`，無法執行 | 推斷為遮罩平均絕對誤差（`utils.masked_mae`） |
| 最佳模型挑選 | 驗證集總損失 | 驗證集 ADE（讓 B、C 兩組公平比較） |
| 航速異常值 | 未處理 | 去掉 > 51.1 節（AIS 的 102.3 代表無資料） |
| COG 負值處理 | 鏈式賦值，在新版 pandas 不會生效 | 改用 `.loc`，照原意加上 409.6 |
| CSV 欄位順序 | 假設時間在前、船號在後（原始資料相反） | 依原始程式的假設重新排序 |
| 執行錯誤 | `train.py` 有未定義的參數、`get_sequence` 回傳值數量不符 | 改寫訓練迴圈與前處理，數學與原始 `engine.py`、`data.py` 相同 |

前處理的時間窗切法已與原始 `data.py` 做過逐樣本比對：樣本數與遮罩完全相同，經緯度、航速數值差異為 0（航向差異全部來自上表的 COG 問題）。

## 檔案

```
AIS_ACNet_復現.ipynb              Colab 筆記本（乾淨版，從頭執行用）
notebooks/AIS_ACNet_復現_執行紀錄.ipynb   正式實驗的執行紀錄（含所有輸出）
src/ais_prep.py                   資料裁切、內插、正規化、切時間窗
src/acnet_run.py                  訓練、評估、等速推算基準、畫圖
build_notebook.py                 修改 src/ 後重新產生筆記本
results/                          結果表、訓練紀錄、最佳模型權重、圖
```

## 如何重現

1. 在 Colab 開啟 `AIS_ACNet_復現.ipynb`，執行階段選 T4 GPU。
2. 依序執行每一格：會自動下載原始資料（約 2.6 GB）、裁切、切時間窗、訓練 B、C 兩組。
3. 全部約 3 小時（裁切約 15 分鐘，每組訓練 50 個 epoch 約 1.5 小時）。結果存在 Google Drive 的 `AIS-ACNet` 資料夾，斷線後重新執行會自動接續。

載入訓練好的模型：

```python
import torch, sys
sys.path[:0] = ['src', 'AIS-ACNet/AIS-ACNet']   # 先 git clone 原始 repo
import acnet_run as R
t = R.Trainer(torch.device('cpu'))
t.model.load_state_dict(torch.load('results/run_B_10d/best.pt', map_location='cpu')['model'])
```

## 資料

原始資料來自 [MarineCadastre.gov](https://marinecadastre.gov/ais/)（美國海洋大氣總署 NOAA 與海洋能源管理局 BOEM），檔案：
<https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2017/AIS_2017_01_Zone15.zip>

**本實驗裁切後的資料**放在 [Release v1.0-data](https://github.com/xian1022/AIS-ACNet-reproduction/releases/tag/v1.0-data)：

| 檔案 | 說明 |
|---|---|
| [`houston_2017-01-01_10d.csv.gz`](https://github.com/xian1022/AIS-ACNet-reproduction/releases/download/v1.0-data/houston_2017-01-01_10d.csv.gz) | 86 MB（解壓後 348 MB），5,896,489 筆、1,395 艘船；欄位 `BaseDateTime, MMSI, LAT, LON, SOG, COG` |

解壓後放到 Google Drive 的 `AIS-ACNet/` 資料夾，筆記本會跳過約 2.6 GB 的下載與裁切步驟。時間窗 `.pt` 檔（約 900 MB）沒有上傳，用這份 CSV 跑筆記本第 5 節約 35 秒即可重建。
