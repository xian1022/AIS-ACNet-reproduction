"""把 src/ 的模組嵌進 Colab 筆記本。修改 src/ 之後重跑：python build_notebook.py"""
import pathlib

import nbformat as nbf

HERE = pathlib.Path(__file__).parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
src = lambda name: (HERE / 'src' / name).read_text(encoding='utf-8')

cells = [
md("""# AIS-ACNet 小規模復現實驗（Colab）

論文：*Deep Learning Framework for Vessel Trajectory Prediction Using Auxiliary Tasks and Convolutional Networks*（EAAI 2024）
原始程式：https://github.com/yuyolshin/AIS-ACNet

**實驗目的**
1. 在有限資源下跑通 AIS-ACNet，得到合理的軌跡預測誤差
2. 驗證論文的核心主張：加入輔助任務（同時預測航速 SOG、航向 COG）能提升預測準確度

**比較組**

| 組別 | 說明 |
|---|---|
| A. 等速推算 | 不訓練，用最後兩點的位移直線外推 |
| B. AIS-ACNet 完整版 | 輔助任務損失權重 0.2（同論文程式） |
| C. 拿掉輔助任務 | 輔助任務損失權重 0（航速、航向仍作為輸入） |

**資料**：MarineCadastre 2017 年 1 月 UTM Zone 15 的 AIS 資料，取前 10 天、休士頓港周邊（北緯 28.8–29.8、西經 94.25–95.25），重新取樣成每分鐘一筆；用過去 15 分鐘預測未來 15 分鐘。

**執行前**：選單「執行階段 → 變更執行階段類型 → T4 GPU」。
所有結果都存在 Google Drive，斷線後重新執行每一格即可，已完成的步驟會自動跳過、訓練會接續。"""),

md("## 0. 參數設定"),
code("""DRIVE_DIR  = '/content/drive/MyDrive/AIS-ACNet'   # 結果存放位置
START_DATE = '2017-01-01'
CROP_DAYS  = 10       # 從原始資料裁出幾天（只需要做一次）
USE_DAYS   = 10       # 實際拿來實驗的天數；第一次建議先設 1 來計時、確認流程
EPOCHS     = 50       # 論文是 200；時間不夠可以先用 50
BATCH_SIZE = 32

ZIP_URL  = 'https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2017/AIS_2017_01_Zone15.zip'
ZIP_PATH = '/content/AIS_2017_01_Zone15.zip'   # 2.6 GB，放在 Colab 本機（不佔 Drive）"""),

md("## 1. 環境：掛載 Drive、檢查 GPU、安裝套件、下載原始程式"),
code("""from google.colab import drive
drive.mount('/content/drive')

import os, sys, time
os.makedirs(DRIVE_DIR, exist_ok=True)
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install utm termcolor
if not os.path.exists('/content/AIS-ACNet'):
    !git clone -q https://github.com/yuyolshin/AIS-ACNet.git /content/AIS-ACNet
os.makedirs('/content/src', exist_ok=True)"""),

md("""## 2. 寫入輔助模組

- `ais_prep.py`：資料裁切、重新取樣、正規化、切時間窗（與原始 `data.py` 規則相同，但改成向量化，快非常多）
- `acnet_run.py`：訓練、評估、等速推算基準、畫圖；修正原始程式無法執行的地方

每個與原始程式不同的地方，都在程式註解中以「[差異]」標出。"""),
code('%%writefile /content/src/ais_prep.py\n' + src('ais_prep.py')),
code('%%writefile /content/src/acnet_run.py\n' + src('acnet_run.py')),
code("""sys.path[:0] = ['/content/src', '/content/AIS-ACNet/AIS-ACNet']
import importlib
import ais_prep as P, acnet_run as R
importlib.reload(P); importlib.reload(R)
%matplotlib inline
import pandas as pd, json
print('模組載入完成')"""),

md("## 3. 下載原始資料（約 2.6 GB，數分鐘）"),
code("""CROP_CSV = f'{DRIVE_DIR}/houston_{START_DATE}_{CROP_DAYS}d.csv'
if os.path.exists(CROP_CSV):
    print('已有裁切後的資料，跳過下載：', CROP_CSV)
elif os.path.exists(ZIP_PATH) and os.path.getsize(ZIP_PATH) > 2.5e9:
    print('已下載')
else:
    !wget -q --show-progress -O {ZIP_PATH} {ZIP_URL}
    !ls -lh {ZIP_PATH}"""),

md("""## 4. 裁切：只留指定日期與範圍（約 10–20 分鐘）

原始 CSV 沒有依時間排序，必須把整個月掃過一遍；直接從 zip 串流讀取，不必解壓縮。"""),
code("""if os.path.exists(CROP_CSV):
    raw = pd.read_csv(CROP_CSV)
    print(f'讀取既有檔案：{len(raw):,} 筆')
else:
    raw = P.crop_from_zip(ZIP_PATH, CROP_CSV, start=START_DATE, days=CROP_DAYS)
print('船數：', raw['MMSI'].nunique())
print(raw['BaseDateTime'].str[:10].value_counts().sort_index())"""),

md("## 5. 重新取樣、正規化、切時間窗（約數分鐘）"),
code("""DATA_PREFIX = f'{DRIVE_DIR}/windows_{USE_DAYS}d'
if os.path.exists(f'{DATA_PREFIX}_test.pt'):
    print('已有時間窗資料，跳過：', DATA_PREFIX)
else:
    end = (pd.Timestamp(START_DATE) + pd.Timedelta(days=USE_DAYS)).strftime('%Y-%m-%dT%H:%M:%S')
    sub = raw[raw['BaseDateTime'] < end]
    t0 = time.time()
    df_min = P.resample_minute(sub)
    print(f'重新取樣：{len(sub):,} → {len(df_min):,} 筆')
    df_norm = P.normalize(df_min)
    seqs, masks, starts = P.build_windows(df_norm)
    P.split_and_save(seqs, masks, starts, DATA_PREFIX)
    print(f'總耗時 {time.time()-t0:.0f} 秒')
    del seqs, masks, df_min, df_norm"""),

md("## 6. A 組：等速推算基準"),
code("""res_A = R.eval_constant_velocity(DATA_PREFIX, 'test')
json.dump(res_A, open(f'{DRIVE_DIR}/result_A_{USE_DAYS}d.json', 'w'), indent=2)"""),

md("## 7. 煙霧測試：訓練 2 個 epoch，確認流程與每個 epoch 的時間"),
code("""import shutil
smoke_dir = '/content/smoke'
shutil.rmtree(smoke_dir, ignore_errors=True)
_ = R.run_training(DATA_PREFIX, smoke_dir, aux_weight=0.2, epochs=2, batch_size=BATCH_SIZE)
# 用上面的「秒/epoch」× EPOCHS × 2 組，估算正式實驗的總時間"""),

md("""## 8. B 組：AIS-ACNet 完整版

中途斷線的話，重新執行第 1、2 節和這一格，會自動從最後一個 epoch 接續。"""),
code("""DIR_B = f'{DRIVE_DIR}/run_B_{USE_DAYS}d'
trainer_B, res_B, _ = R.run_training(DATA_PREFIX, DIR_B, aux_weight=0.2, epochs=EPOCHS,
                                     batch_size=BATCH_SIZE)"""),

md("## 9. C 組：拿掉輔助任務（消融實驗）"),
code("""DIR_C = f'{DRIVE_DIR}/run_C_{USE_DAYS}d'
trainer_C, res_C, _ = R.run_training(DATA_PREFIX, DIR_C, aux_weight=0.0, epochs=EPOCHS,
                                     batch_size=BATCH_SIZE)"""),

md("""## 10. 結果整理

距離單位：原始程式的地球半徑是 3440.1，算出來是海里（nm）；表格同時換算成公尺。
論文數值請自行從論文的結果表填入，作為參考（設定不同，不要求數字一致）。"""),
code("""rows = {'A. 等速推算': res_A, 'B. AIS-ACNet': res_B, 'C. 無輔助任務': res_C}
table = pd.DataFrame({k: {'ADE (m)': v['test_ade_m'], 'FDE (m)': v['test_fde_m'],
                          'ADE (nm)': v['test_ade_nm'], 'FDE (nm)': v['test_fde_nm'],
                          '最佳 epoch': v.get('best_epoch', '-')} for k, v in rows.items()}).T
table['相對 A 的 ADE 改善'] = (1 - table['ADE (m)'] / res_A['test_ade_m']).map('{:.1%}'.format)
table.to_csv(f'{DRIVE_DIR}/results_{USE_DAYS}d.csv', encoding='utf-8-sig')
table.round(3)"""),

md("## 11. 訓練曲線"),
code("""R.plot_history({'B': DIR_B, 'C': DIR_C}, f'{DRIVE_DIR}/curves_{USE_DAYS}d.png')"""),

md("""## 12. 預測軌跡示意圖

黑：歷史 15 分鐘｜綠：真實未來 15 分鐘｜虛線：各方法的預測。
換 `SAMPLE_IDS` 挑不同的測試樣本，建議找直線航行與轉彎各一個。"""),
code("""n_test = len(R.AISWindowDataset(f'{DATA_PREFIX}_test.pt'))
SAMPLE_IDS = [n_test // 4, n_test // 2, 3 * n_test // 4]
R.plot_examples({'AIS-ACNet': trainer_B, 'No auxiliary': trainer_C}, DATA_PREFIX, SAMPLE_IDS,
                f'{DRIVE_DIR}/examples_{USE_DAYS}d.png')"""),

md("""## 13. 與原論文設定的差異（寫報告時要交代）

| 項目 | 原論文 / 原始程式 | 本實驗 |
|---|---|---|
| 資料期間 | 2017 年 1 月整個月 | 前 10 天 |
| 時間解析度 | 程式沒有重新取樣 | 每艘船每分鐘一筆 |
| 訓練 epoch | 200 | `EPOCHS`（預設 50） |
| 航速、航向的輔助損失 | 程式呼叫未定義的 `loss2`，無法執行 | 推斷為遮罩平均絕對誤差（`utils.masked_mae`） |
| 最佳模型挑選 | 驗證集總損失 | 驗證集 ADE（讓 B、C 兩組公平比較） |
| 航速異常值 | 未處理 | 去掉 > 51.1 節（AIS 的 102.3 代表無資料） |
| COG 負值處理 | 鏈式賦值，在新版 pandas 不會生效 | 改用 `.loc`，照原意加上 409.6 |
| CSV 欄位順序 | 假設時間在前、船號在後 | 依原始程式的假設重新排序 |
| 執行上的修正 | `train.py` 有未定義的參數、`get_sequence` 回傳值數量不符 | 改寫訓練迴圈，數學與原始 `engine.py` 相同 |"""),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata = {'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': 'T4'},
               'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
               'language_info': {'name': 'python'}}
out = HERE / 'AIS_ACNet_復現.ipynb'
nbf.write(nb, out)
print('已產生', out)
