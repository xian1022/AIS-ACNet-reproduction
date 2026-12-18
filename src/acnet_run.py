"""AIS-ACNet 訓練、評估、基準模型（小規模復現用）

需要先把原始 repo 的 AIS-ACNet/ 資料夾加進 sys.path（筆記本會處理）。
沿用原始的 model.gwnet、utils.haversine_loss、data.collate_function。

與原始 engine.py / train.py 的差異都標在註解「[差異]」。
距離單位：原始程式地球半徑 R = 3440.1，所以 ADE / FDE 的單位是「海里」；這裡另外換算成公尺。
"""
import json
import os
import time

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from model import gwnet                      # 原始 repo
import utils                                  # 原始 repo（haversine_loss、masked_mae）
from data import collate_function            # 原始 repo
from geographic_utils import min_lat, max_lat, min_lon, max_lon

NM_TO_M = 1852.0
PRED_COLORS = ['tab:blue', 'tab:orange', 'tab:purple', 'tab:red', 'tab:brown']  # 避開真實軌跡的綠色


# ---------------------------------------------------------------- 資料集
class AISWindowDataset(Dataset):
    """讀 ais_prep.split_and_save 存的 .pt；輸出格式與原始 trajectory_dataset 相同。"""

    def __init__(self, path):
        d = torch.load(path)
        self.seq, self.mask, self.start = d['seq'], d['mask'], d['start']
        self.seq_len = d['seq_len']

    def __len__(self):
        return len(self.seq)

    def __getitem__(self, i):
        s, m, L = self.seq[i], self.mask[i], self.seq_len
        return {'input': s[:, :L], 'output': s[:, L:],
                'input_mask': m[:, :L], 'output_mask': m[:, L:],
                'vessels': torch.tensor(s.shape[0])}


def make_loader(ds, batch_size, shuffle, drop_last=False):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                      collate_fn=collate_function())


def unpack(batch, device, in_dim=4):
    """同原始 train.py：x, y → [B, 特徵, 船, 時間]；mask → [B, 船, 時間]。"""
    x = batch[0].to(device).permute(0, 3, 1, 2)[:, :in_dim, ...]
    y = batch[1].to(device).permute(0, 3, 1, 2).clone()
    ip_mask = batch[-3].to(device)
    op_mask = batch[-2].to(device)
    return x, y, ip_mask, op_mask


def denorm_latlon(t):
    """正規化的 [B, 2+, N, T] → 弧度。"""
    t = t.clone()
    t[:, 0] = t[:, 0] * (max_lat - min_lat) + min_lat
    t[:, 1] = t[:, 1] * (max_lon - min_lon) + min_lon
    return t


def ade_fde(pred_ll, real_ll, op_mask):
    """與原始 engine 相同的計算方式（遮罩平均的 haversine 距離，單位海里）。"""
    ade = utils.haversine_loss(real_ll[:, :2], pred_ll, mask=op_mask)
    fde = utils.haversine_loss(pred_ll[..., -1:], real_ll[:, :2, :, -1:], mask=op_mask[..., -1:])
    return ade, fde


# ---------------------------------------------------------------- 訓練器
class Trainer:
    """照原始 engine.trainer 的數學重寫，修正：
    [差異] 原始程式呼叫未定義的 self.loss2 → 這裡用 utils.masked_mae（我的推斷，原作沒有公開）
    [差異] .squeeze() 改成 .squeeze(1)，避免批次大小為 1 時維度被吃掉
    [差異] aux_weight 可調；設 0 就是「拿掉輔助任務」的消融組（原始固定 alpha = beta = 0.2）"""

    def __init__(self, device, in_dim=4, seq_length=15, nhid=32, dropout=0.3,
                 lr=1e-3, wdecay=1e-4, aux_weight=0.2, clip=5):
        self.model = gwnet(device, dropout, in_dim=in_dim, out_dim=seq_length,
                           residual_channels=nhid, dilation_channels=nhid,
                           skip_channels=nhid * 8, end_channels=nhid * 16).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=wdecay)
        self.alpha = self.beta = aux_weight
        self.clip = clip
        self.loss2 = utils.masked_mae

    def _forward(self, x, y, ip_mask, op_mask):
        output, s_pred, h_pred = self.model(x, ip_mask)
        output = output.transpose(1, 3).contiguous()          # [B, 2, N, T]
        s_pred = s_pred.transpose(1, 3).contiguous().squeeze(1) * 51.1
        h_pred = h_pred.transpose(1, 3).contiguous().squeeze(1) * torch.pi
        s_pred = torch.where(op_mask, s_pred, torch.full_like(s_pred, float('nan')))
        h_pred = torch.where(op_mask, h_pred, torch.full_like(h_pred, float('nan')))
        real_s = y[:, 2] * 51.1
        real_h = y[:, 3] * torch.pi
        out_ll, real_ll = denorm_latlon(output), denorm_latlon(y)
        ade, fde = ade_fde(out_ll, real_ll, op_mask)
        sloss = self.alpha * self.loss2(real_s, s_pred, null_val=np.nan)
        hloss = self.beta * self.loss2(real_h, h_pred, null_val=np.nan)
        return ade + sloss + hloss, ade, fde, out_ll

    def train_step(self, x, y, ip_mask, op_mask):
        self.model.train()
        self.optimizer.zero_grad()
        loss, ade, fde, _ = self._forward(x, y, ip_mask, op_mask)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        return loss.item(), ade.item(), fde.item()

    @torch.no_grad()
    def eval_step(self, x, y, ip_mask, op_mask):
        self.model.eval()
        loss, ade, fde, out_ll = self._forward(x, y, ip_mask, op_mask)
        return loss.item(), ade.item(), fde.item(), out_ll


def evaluate(trainer, loader, device):
    """回傳各批次平均（同原始 train.py 的彙整方式），單位海里。"""
    L, A, F = [], [], []
    for batch in loader:
        l, a, f, _ = trainer.eval_step(*unpack(batch, device))
        L.append(l); A.append(a); F.append(f)
    return float(np.mean(L)), float(np.mean(A)), float(np.mean(F))


def run_training(data_prefix, save_dir, aux_weight=0.2, epochs=50, batch_size=32,
                 lr=1e-3, wdecay=1e-4, nhid=32, dropout=0.3, print_every=100, seed=100):
    """訓練一組實驗；每個 epoch 存檔，Colab 斷線後重跑同一行就會接續。
    [差異] 以驗證集 ADE 挑最佳模型（原始用含輔助損失的總損失），讓有、無輔助任務的兩組公平比較。"""
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    utils.seed_everything(seed)
    tr = AISWindowDataset(f'{data_prefix}_train.pt')
    va = AISWindowDataset(f'{data_prefix}_val.pt')
    te = AISWindowDataset(f'{data_prefix}_test.pt')
    tr_loader = make_loader(tr, batch_size, shuffle=True, drop_last=True)
    va_loader = make_loader(va, batch_size, shuffle=False)
    te_loader = make_loader(te, batch_size, shuffle=False)

    trainer = Trainer(device, nhid=nhid, dropout=dropout, lr=lr, wdecay=wdecay, aux_weight=aux_weight)
    n_param = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f'裝置 {device}｜參數量 {n_param:,}｜訓練 {len(tr):,}、驗證 {len(va):,}、測試 {len(te):,} 個樣本'
          f'｜輔助任務權重 {aux_weight}')

    last_ck, best_ck = os.path.join(save_dir, 'last.pt'), os.path.join(save_dir, 'best.pt')
    hist, start_ep, best = [], 1, float('inf')
    if os.path.exists(last_ck):
        ck = torch.load(last_ck, map_location=device)
        trainer.model.load_state_dict(ck['model']); trainer.optimizer.load_state_dict(ck['opt'])
        hist, start_ep, best = ck['hist'], ck['epoch'] + 1, ck['best']
        print(f'從第 {start_ep} 個 epoch 接續')

    for ep in range(start_ep, epochs + 1):
        t0 = time.time()
        L, A, F = [], [], []
        for it, batch in enumerate(tr_loader):
            l, a, f = trainer.train_step(*unpack(batch, device))
            L.append(l); A.append(a); F.append(f)
            if print_every and it % print_every == 0:
                print(f'  iter {it:4d}  loss {l:.4f}  ADE {a:.4f} nm  FDE {f:.4f} nm')
        vl, va_ade, va_fde = evaluate(trainer, va_loader, device)
        row = dict(epoch=ep, train_loss=float(np.mean(L)), train_ade=float(np.mean(A)),
                   train_fde=float(np.mean(F)), val_loss=vl, val_ade=va_ade, val_fde=va_fde,
                   sec=time.time() - t0)
        hist.append(row)
        if va_ade < best:
            best = va_ade
            torch.save({'model': trainer.model.state_dict(), 'epoch': ep}, best_ck)
        torch.save({'model': trainer.model.state_dict(), 'opt': trainer.optimizer.state_dict(),
                    'hist': hist, 'epoch': ep, 'best': best}, last_ck)
        print(f'Epoch {ep:3d}｜訓練 loss {row["train_loss"]:.4f}、ADE {row["train_ade"]:.4f}｜'
              f'驗證 ADE {va_ade:.4f}、FDE {va_fde:.4f} nm｜{row["sec"]:.0f} 秒'
              + ('  ★最佳' if va_ade == best else ''))

    ck = torch.load(best_ck, map_location=device)
    trainer.model.load_state_dict(ck['model'])
    _, te_ade, te_fde = evaluate(trainer, te_loader, device)
    res = dict(best_epoch=ck['epoch'], test_ade_nm=te_ade, test_fde_nm=te_fde,
               test_ade_m=te_ade * NM_TO_M, test_fde_m=te_fde * NM_TO_M, aux_weight=aux_weight,
               epochs_trained=len(hist))
    json.dump({'result': res, 'history': hist}, open(os.path.join(save_dir, 'result.json'), 'w'),
              indent=2, ensure_ascii=False)
    print(f'測試集：ADE {te_ade:.4f} nm（{te_ade*NM_TO_M:.0f} m）、FDE {te_fde:.4f} nm'
          f'（{te_fde*NM_TO_M:.0f} m），最佳 epoch {ck["epoch"]}')
    return trainer, res, hist


# ---------------------------------------------------------------- 等速推算基準
def constant_velocity(x, pred_len=15):
    """用輸入最後兩個位置的位移，直線往前推 pred_len 步。x: [B, F, N, T]（正規化）。"""
    last, prev = x[:, :2, :, -1:], x[:, :2, :, -2:-1]
    k = torch.arange(1, pred_len + 1, device=x.device, dtype=x.dtype).view(1, 1, 1, -1)
    return last + k * (last - prev)


def eval_constant_velocity(data_prefix, split='test', batch_size=32):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = AISWindowDataset(f'{data_prefix}_{split}.pt')
    A, F = [], []
    with torch.no_grad():
        for batch in make_loader(ds, batch_size, shuffle=False):
            x, y, ip_mask, op_mask = unpack(batch, device)
            a, f = ade_fde(denorm_latlon(constant_velocity(x, y.shape[-1])), denorm_latlon(y), op_mask)
            A.append(a.item()); F.append(f.item())
    a, f = float(np.mean(A)), float(np.mean(F))
    print(f'等速推算（{split}）：ADE {a:.4f} nm（{a*NM_TO_M:.0f} m）、FDE {f:.4f} nm（{f*NM_TO_M:.0f} m）')
    return dict(test_ade_nm=a, test_fde_nm=f, test_ade_m=a * NM_TO_M, test_fde_m=f * NM_TO_M)


# ---------------------------------------------------------------- 視覺化
def plot_history(result_dirs, out_png=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, d in result_dirs.items():
        h = json.load(open(os.path.join(d, 'result.json'), encoding='utf-8'))['history']
        ep = [r['epoch'] for r in h]
        ax[0].plot(ep, [r['train_ade'] * NM_TO_M for r in h], label=f'{name} train')
        ax[0].plot(ep, [r['val_ade'] * NM_TO_M for r in h], '--', label=f'{name} val')
        ax[1].plot(ep, [r['val_fde'] * NM_TO_M for r in h], label=name)
    ax[0].set(title='ADE (m)', xlabel='epoch'); ax[1].set(title='Validation FDE (m)', xlabel='epoch')
    for a in ax:
        a.legend(); a.grid(alpha=.3)
    plt.tight_layout()
    if out_png:
        plt.savefig(out_png, dpi=150)
    plt.show()


def plot_examples(trainers, data_prefix, sample_ids, out_png=None, max_vessels=6):
    """畫測試樣本：歷史軌跡、真實未來、各模型預測（經緯度，單位度）。
    trainers: {'名稱': Trainer}；等速推算會自動加入。"""
    import matplotlib.pyplot as plt
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = AISWindowDataset(f'{data_prefix}_test.pt')
    deg = 180 / np.pi
    fig, axes = plt.subplots(1, len(sample_ids), figsize=(6 * len(sample_ids), 5.5), squeeze=False)
    for ax, sid in zip(axes[0], sample_ids):
        batch = collate_function()([ds[sid]])
        x, y, ip_mask, op_mask = unpack(batch, device)
        preds = {'Constant velocity': denorm_latlon(constant_velocity(x, y.shape[-1]))}
        for name, t in trainers.items():
            preds[name] = t.eval_step(x, y, ip_mask, op_mask)[3]
        xl, yl = denorm_latlon(x).cpu() * deg, denorm_latlon(y).cpu() * deg
        om = op_mask.cpu()
        for n in range(min(x.shape[2], max_vessels)):
            ax.plot(xl[0, 1, n], xl[0, 0, n], 'k.-', lw=1, ms=3, label='history' if n == 0 else None)
            m = om[0, n]
            ax.plot(yl[0, 1, n][m], yl[0, 0, n][m], 'g.-', lw=1.5, ms=3, label='ground truth' if n == 0 else None)
            for k, (name, p) in enumerate(preds.items()):
                p = p.cpu() * deg
                ax.plot(p[0, 1, n][m], p[0, 0, n][m], '--', color=PRED_COLORS[k % len(PRED_COLORS)], lw=1.2,
                        label=name if n == 0 else None)
        ax.set(title=f'test sample {sid} ({ds.start[sid]})', xlabel='lon', ylabel='lat')
        ax.legend(fontsize=8); ax.grid(alpha=.3)
    plt.tight_layout()
    if out_png:
        plt.savefig(out_png, dpi=150)
    plt.show()
