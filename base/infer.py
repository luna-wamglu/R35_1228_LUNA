"""R15-S64r 的局部推理及单胞步长的整片拼接。只依赖本包、NumPy 和 PyTorch。"""
from pathlib import Path
import argparse
import sys
import numpy as np
import torch
import torch.nn.functional as F
D = Path(__file__).resolve().parent
R = D/'model/r15_ey_20261224'
sys.path.insert(0, str(R))
from model15 import load_model

def load(device='cpu'):
    if torch.device(device).type == 'cpu':
        torch.set_num_threads(min(6, torch.get_num_threads()))
    else:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    return load_model(R/'runs/S64r/model.pt', device)

@torch.inference_mode()
def local(net, widths):
    """[B,41,41] nm -> [B,2,3,50,50] complex64，未乘入射场。"""
    if widths.ndim != 3 or widths.shape[1:] != (41,41):
        raise ValueError('应输入 B×41×41 柱宽')
    device = next(net.parameters()).device
    return net(torch.as_tensor(widths, dtype=torch.float32, device=device)).cpu().numpy()

@torch.inference_mode()
def layout(net, widths, batch=48, center_only=False):
    """复现原项目步长 1 的三角权重拼接。返回含高斯包络和已知源相位的双面复电场。
    center_only 模式仅计算中心一个单胞，用于快速验证重叠权重。
    """
    n = 239
    if widths.shape != (n,n) or batch < 1:
        raise ValueError('需要 239×239 的柱宽矩阵与正的批量大小')
    device = next(net.parameters()).device
    a = torch.as_tensor(widths, dtype=torch.float32, device=device)
    patches = F.pad(a,(22,)*4).unfold(0,41,1).unfold(1,41,1)
    # 每个目标单胞使用相邻 25 个窗口。窗中心允许落在器件外侧。
    mask = (widths>0).copy()
    if center_only:
        mask[:] = False
        mask[119,119] = True
    cover = np.lib.stride_tricks.sliding_window_view(np.pad(mask,4),(5,5)).any((-2,-1))
    cy,cx = np.where(cover)
    dy,dx = np.mgrid[-2:3,-2:3]
    y = cy[:,None]-2+dy.ravel()
    x = cx[:,None]-2+dx.ravel()
    valid = (x>=0)&(y>=0)&(x<n)&(y<n)
    ids = np.clip(y*n+x,0,n*n-1)
    valid &= mask.ravel()[ids]
    weight = ((3-abs(dy))*(3-abs(dx))).ravel()
    check = np.bincount(ids.ravel(), weights=(weight*valid).ravel(),minlength=n*n)
    if not (check[mask.ravel()]==81).all():
        raise ValueError('拼接覆盖检查失败')
    cells = 1 if center_only else n*n
    acc = torch.zeros((cells+1,600), dtype=torch.complex64, device=device)
    indices = torch.as_tensor(np.where(valid,0 if center_only else ids,cells),device=device)
    scale = torch.as_tensor(weight*valid/81, dtype=torch.float32, device=device)
    ys,xs = [torch.as_tensor(v,device=device) for v in (cy,cx)]
    for start in range(0,len(cy),batch):
        sl = slice(start,start+batch)
        z = net(patches[ys[sl],xs[sl]].contiguous())
        z = z.reshape(-1,6,5,10,5,10).permute(0,2,4,1,3,5).reshape(-1,25,600)
        acc.index_add_(0,indices[sl].flatten(),(z*scale[sl,:,None]).reshape(-1,600))
    m = 1 if center_only else n
    v = acc[:-1].view(m,m,2,3,10,10).permute(2,3,0,4,1,5).reshape(2,3,m*10,m*10).cpu().numpy()
    coord = (np.arange(10*m)-(10*m-1)/2)*.0418
    gain = np.exp(-(coord[:,None]**2+coord[None,:]**2)/86**2).astype('f4')
    v *= gain*np.complex64(np.exp(-2.8252379368543514j))
    return v

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=['TC275','K3G142'], default='TC275')
    p.add_argument('--device', default='cpu',help='cpu 或 cuda')
    p.add_argument('--batch',type=int,default=48)
    p.add_argument('--full',action='store_true',help='计算整片，默认仅验证中心单胞')
    p.add_argument('--out',type=Path,help='可选的 .npy 输出文件，不覆盖已有文件')
    a = p.parse_args()
    if a.out and a.out.exists():
        p.error('输出文件已存在')
    w = np.load(D/'data'/a.case/'final_nm.npy')
    field = layout(load(a.device),w,a.batch,not a.full)
    print(a.case,field.dtype,field.shape)
    mid = field.shape[-1]//2
    center = field[1,0,mid-5:mid+5,mid-5:mid+5]
    print('+532 nm 中心单胞 Ex 振幅均方根',float(np.sqrt(np.mean(abs(center)**2))))
    if a.out:
        with a.out.open('xb') as f:np.save(f,field,allow_pickle=False)
if __name__=='__main__':
    main()
