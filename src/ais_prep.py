"""AIS 資料前處理（AIS-ACNet 小規模復現用）

流程：
1. crop_from_zip   ：從 MarineCadastre 的月份壓縮檔「串流」讀 CSV，只留指定日期與範圍，不必整包解壓
2. resample_minute ：每艘船每分鐘只留一筆（原始資料是秒級）
3. normalize       ：照原始 data.py 的正規化方式
4. build_windows   ：照原始 data.py 的取樣規則切時間窗，但改成向量化，速度快很多
5. split_and_save  ：依時間順序切 70/10/20，存成 .pt

與原始 data.py 的差異都標在註解「[差異]」。
"""
import math
import time
import zipfile

import numpy as np
import pandas as pd
import torch

# 論文使用的範圍（geographic_utils.py）
BBOX = dict(min_lat=28.8, max_lat=29.8, min_lon=-95.25, max_lon=-94.25)
COLS = ['BaseDateTime', 'MMSI', 'LAT', 'LON', 'SOG', 'COG']  # 原始程式假設的欄位順序


# ---------------------------------------------------------------- 1. 裁切
def crop_from_zip(zip_path, out_csv, start='2017-01-01', days=10, bbox=BBOX,
                  chunksize=2_000_000, verbose=True):
    """串流讀取 zip 內的 CSV，留下 [start, start+days) 與範圍內的資料。"""
    t0 = time.time()
    start_s = pd.Timestamp(start).strftime('%Y-%m-%dT%H:%M:%S')
    end_s = (pd.Timestamp(start) + pd.Timedelta(days=days)).strftime('%Y-%m-%dT%H:%M:%S')
    parts, n_read = [], 0
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist() if n.lower().endswith('.csv')][0]
        with z.open(name) as f:
            reader = pd.read_csv(f, usecols=COLS, chunksize=chunksize,
                                 dtype={'MMSI': 'int64', 'BaseDateTime': 'string',
                                        'LAT': 'float64', 'LON': 'float64',
                                        'SOG': 'float64', 'COG': 'float64'})
            for chunk in reader:
                n_read += len(chunk)
                m = ((chunk['LAT'] >= bbox['min_lat']) & (chunk['LAT'] <= bbox['max_lat']) &
                     (chunk['LON'] >= bbox['min_lon']) & (chunk['LON'] <= bbox['max_lon']) &
                     (chunk['BaseDateTime'] >= start_s) & (chunk['BaseDateTime'] < end_s))
                parts.append(chunk.loc[m, COLS])
                if verbose:
                    kept = sum(len(p) for p in parts)
                    print(f'\r讀取 {n_read/1e6:6.1f} M 筆，保留 {kept/1e6:6.2f} M 筆，'
                          f'{time.time()-t0:5.0f} 秒', end='')
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out_csv, index=False)
    if verbose:
        print(f'\n完成：{len(df):,} 筆 → {out_csv}（{time.time()-t0:.0f} 秒）')
    return df


# ---------------------------------------------------------------- 2. 重新取樣
def resample_minute(df, max_sog=51.1, max_gap_min=5):
    """[差異] 原始程式沒有這步。2017 年資料每艘船約 60–90 秒回報一次，直接取到分鐘會有大量缺格，
    幾乎切不出「連續 15 分鐘都有資料」的樣本；所以把每艘船的軌跡內插到每分鐘的格點上：
    - LAT、LON、SOG 線性內插；COG 取前一筆（角度不適合直接線性內插）
    - 相鄰兩筆原始紀錄間隔超過 max_gap_min 分鐘，中間不補（視為中斷）
    [差異] 去掉 SOG > 51.1（AIS 的 102.3 代表「無資料」；engine.py 也假設最大航速 51.1）。"""
    df = df[(df['SOG'] >= 0) & (df['SOG'] <= max_sog)].copy()
    df['BaseDateTime'] = pd.to_datetime(df['BaseDateTime'])
    df = df.sort_values(['MMSI', 'BaseDateTime']).drop_duplicates(['MMSI', 'BaseDateTime'])
    out = []
    for mmsi, g in df.groupby('MMSI', sort=False):
        t = g['BaseDateTime'].values.astype('datetime64[s]').astype(np.int64)
        if len(t) < 2:
            continue
        grid = np.arange(-(-t[0] // 60) * 60, t[-1] + 1, 60)       # 涵蓋範圍內的整分鐘
        if len(grid) == 0:
            continue
        i = np.searchsorted(t, grid, side='right') - 1               # 格點前（含）最後一筆
        j = np.minimum(i + 1, len(t) - 1)                             # 格點後第一筆
        ok = (t[i] == grid) | (t[j] - t[i] <= max_gap_min * 60)
        grid, cog_idx = grid[ok], i[ok]
        if len(grid) == 0:
            continue
        out.append(pd.DataFrame({
            'BaseDateTime': grid.astype('datetime64[s]'),
            'MMSI': mmsi,
            'LAT': np.interp(grid, t, g['LAT'].values),
            'LON': np.interp(grid, t, g['LON'].values),
            'SOG': np.interp(grid, t, g['SOG'].values),
            'COG': g['COG'].values[cog_idx],
        }))
    res = pd.concat(out, ignore_index=True)
    res['BaseDateTime'] = res['BaseDateTime'].astype('datetime64[ns]')
    return res.sort_values(['BaseDateTime', 'MMSI']).reset_index(drop=True)[COLS]


# ---------------------------------------------------------------- 3. 正規化
def normalize(df, bbox=BBOX):
    """與原始 data.py 的 normalize() 相同（修正 pandas 鏈式賦值，避免新版 pandas 不生效）。"""
    df = df.copy()
    r = math.pi / 180
    min_lat, max_lat = r * bbox['min_lat'], r * bbox['max_lat']
    min_lon, max_lon = r * bbox['min_lon'], r * bbox['max_lon']
    df['LAT'] = r * df['LAT']
    df['LON'] = r * df['LON']
    df = df[(df['LAT'] <= max_lat) & (df['LAT'] >= min_lat) &
            (df['LON'] <= max_lon) & (df['LON'] >= min_lon)].copy()
    df['LAT'] = (df['LAT'] - min_lat) / (max_lat - min_lat)
    df['LON'] = (df['LON'] - min_lon) / (max_lon - min_lon)
    df['SOG'] = (df['SOG'] - df['SOG'].min()) / (df['SOG'].max() - df['SOG'].min())
    # 原始寫法：df['COG'][df.COG < 0] = df['COG'].loc[df.COG < 0] + 360 + 49.6
    df.loc[df['COG'] < 0, 'COG'] = df.loc[df['COG'] < 0, 'COG'] + 360 + 49.6
    df['COG'] = df['COG'] / 360
    return df


# ---------------------------------------------------------------- 4. 切時間窗
def fillarr(arr):
    """照抄原始 data.py：把 0 值往前（再往後）補。"""
    for i in range(arr.shape[1]):
        idx = np.arange(arr.shape[0])
        idx[arr[:, i] == 0] = 0
        np.maximum.accumulate(idx, axis=0, out=idx)
        if not np.sum(idx) == 0:
            arr[:, i] = arr[idx, i]
            if (arr[:, i] == 0).any():
                idx[arr[:, i] == 0] = 1e6
                idx = np.minimum.accumulate(idx[::-1], axis=0)[::-1]
                arr[:, i] = arr[idx, i]
    return arr


def build_windows(df, seq_len=15, pred_len=15, min_vessels=4, verbose=True):
    """與原始 trajectory_dataset.get_file_samples() 相同的規則：
    - 時間軸 = 資料中出現過的時間點，視窗每次滑 1 格，長度 seq_len + pred_len
    - 視窗內相鄰時間點差距 > 1 分鐘就丟掉
    - 有效船：輸入段每個時間點都有資料，且經度、緯度都有移動（最大變化 >= 1e-4）
    - 有效船數 <= 3 的視窗丟掉
    [差異] 改成密集陣列 + 向量化，結果相同但快非常多。"""
    t0 = time.time()
    L = seq_len + pred_len
    ts, t_idx = np.unique(df['BaseDateTime'].values, return_inverse=True)
    vs, v_idx = np.unique(df['MMSI'].values, return_inverse=True)
    T, V = len(ts), len(vs)
    feat = np.zeros((T, V, 4), dtype=np.float32)
    present = np.zeros((T, V), dtype=bool)
    feat[t_idx, v_idx] = df[['LAT', 'LON', 'SOG', 'COG']].values.astype(np.float32)
    present[t_idx, v_idx] = True
    if verbose:
        print(f'時間點 {T:,} 個、船 {V:,} 艘、密集陣列 {feat.nbytes/1e6:.0f} MB')

    tsec = ts.astype('datetime64[s]').astype(np.int64)
    bad_gap = np.diff(tsec) > 60                         # 第 i 與 i+1 個時間點間距過大
    bad_cum = np.concatenate([[0], np.cumsum(bad_gap)])

    seqs, masks, starts = [], [], []
    for j in range(T - L + 1):
        if bad_cum[j + L - 1] - bad_cum[j] > 0:
            continue
        p_in = present[j:j + seq_len]
        cand = np.where(p_in.all(axis=0))[0]
        if len(cand) < min_vessels:
            continue
        f_in = feat[j:j + seq_len, cand]
        dlat = np.abs(np.diff(f_in[..., 0], axis=0)).max(axis=0)
        dlon = np.abs(np.diff(f_in[..., 1], axis=0)).max(axis=0)
        valid = cand[(dlat >= 1e-4) & (dlon >= 1e-4)]
        if len(valid) < min_vessels:
            continue

        win = feat[j:j + L, valid].transpose(1, 0, 2).copy()      # [N, L, 4]
        pres = present[j:j + L, valid].T.copy()                    # [N, L]
        mask = pres.copy()
        for n in np.where(~pres.all(axis=1))[0]:                   # 輸出段有缺資料的船
            traj = win[n]
            if ((traj[1:, 0] - traj[:-1, 0]).max() < 1e-4 and
                    (traj[1:, 1] - traj[:-1, 1]).max() < 1e-4):
                mask[n, :seq_len] = True
                mask[n, seq_len:] = False
            win[n] = fillarr(traj)
        seqs.append(torch.from_numpy(win))
        masks.append(torch.from_numpy(mask))
        starts.append(str(ts[j])[:16])
        if verbose and len(seqs) % 500 == 0:
            print(f'\r視窗 {j:,}/{T-L+1:,}，樣本 {len(seqs):,}', end='')
    if verbose:
        n_v = [s.shape[0] for s in seqs]
        print(f'\n樣本 {len(seqs):,} 個；每個樣本船數 平均 {np.mean(n_v):.1f}、'
              f'最多 {max(n_v)}；耗時 {time.time()-t0:.0f} 秒')
    return seqs, masks, starts


# ---------------------------------------------------------------- 5. 切分與儲存
def split_and_save(seqs, masks, starts, out_prefix, seq_len=15, pred_len=15):
    """依時間順序：前 70% 訓練、接著 10% 驗證、最後 20% 測試（同原始 load_data）。"""
    n = len(seqs)
    n_val, n_test = int(np.floor(0.1 * n)), int(np.floor(0.2 * n))
    n_train = n - n_val - n_test
    ranges = {'train': (0, n_train), 'val': (n_train, n_train + n_val),
              'test': (n_train + n_val, n_train + n_val + n_test)}
    paths = {}
    for k, (a, b) in ranges.items():
        paths[k] = f'{out_prefix}_{k}.pt'
        torch.save({'seq': seqs[a:b], 'mask': masks[a:b], 'start': starts[a:b],
                    'seq_len': seq_len, 'pred_len': pred_len}, paths[k])
        print(f'{k:5s}: {b-a:6,} 個樣本（{starts[a] if b > a else "-"} 起）→ {paths[k]}')
    return paths
