"""去伴奏模型轉檔：MelBand 原版權重（models/exp/melband）→ ONNX → int8（只縮 MatMul），存成 models/separate/mel-roformer.int8.onnx。

  .venv/Scripts/python.exe -X utf8 tuning/sep_export.py
輸入輸出是頻譜（1, 4, 1025, 801），STFT 由 src/live_translator/separate.py 做。需要 models/exp/pylib、pylib2、pylib_onnx（只在開發時用）。"""
import sys,time
from pathlib import Path
R=Path.cwd(); E=R/"models/exp"
sys.path[:0]=[str(E/"pylib_onnx"),str(E/"pylib"),str(E/"pylib2"),str(E/"melband/zft")]
import numpy as np, torch, yaml
torch.set_num_threads(4)
class L(yaml.SafeLoader): pass
L.add_constructor("tag:yaml.org,2002:python/tuple",lambda l,n:tuple(l.construct_sequence(n)))
from zft_roformer.mel_band_roformer import MelBandRoformer
cfg=yaml.load((E/"melband/config_kj.yaml").read_text(encoding="utf-8"),L); cfg["model"]["flash_attn"]=False
m=MelBandRoformer(**cfg["model"]); sd=torch.load(E/"melband/MelBandRoformer.ckpt",map_location="cpu",weights_only=True)
m.load_state_dict(sd.get("state_dict",sd),strict=True); m.eval()
class Core(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,z):
        m=s.m; T=801
        x=z.reshape(1,2,2,1025,T).permute(0,3,1,4,2).reshape(1,2050,T,2)   # b (f s) t c
        y=x[:,m.freq_indices].permute(0,2,1,3).reshape(1,T,-1)
        y=m.band_split(y); B,D=y.shape[2],y.shape[3]
        for tt,ff in m.layers:
            y=tt(y.permute(0,2,1,3).reshape(B,T,D)).reshape(1,B,T,D).permute(0,2,1,3)
            y=ff(y.reshape(T,B,D)).reshape(1,T,B,D)
        k=m.mask_estimators[0](y).reshape(1,T,-1,2).permute(0,2,1,3)
        idx=m.freq_indices.reshape(1,-1,1,1).expand(1,k.shape[1],T,2)
        a=torch.zeros(1,2050,T,2).scatter_add(1,idx,k)/m.num_bands_per_freq.repeat_interleave(2).clamp(min=1e-8).reshape(1,-1,1,1)
        re=x[...,0]*a[...,0]-x[...,1]*a[...,1]; im=x[...,0]*a[...,1]+x[...,1]*a[...,0]
        return torch.stack([re,im],-1).reshape(1,1025,2,T,2).permute(0,2,4,1,3).reshape(1,4,1025,T)
c=Core(m)
def spec(w):
    s=torch.stft(w,2048,441,2048,torch.hann_window(2048),return_complex=True); s=torch.view_as_real(s)
    return s.permute(0,3,1,2).reshape(1,4,1025,-1)
w=torch.randn(2,352800)*0.05
with torch.inference_mode():
    z=spec(w); t=time.time(); o=c(z); print("主體一段 %.1f 秒"%(time.time()-t),flush=True)
    s=torch.view_as_complex(o.reshape(2,2,1025,801).permute(0,2,3,1).contiguous())
    a=torch.istft(s,2048,441,2048,torch.hann_window(2048),length=352800); b=m(w[None])[0]
    print("和原版差最多",float((a-b).abs().max()),"原版最大",float(b.abs().max()),flush=True)
f=E/"melband/mel.onnx"; f8=R/"models/separate/mel-roformer.int8.onnx"
torch.onnx.export(c,(z,),str(f),input_names=["mix_spec"],output_names=["stems_spec"],opset_version=18,dynamo=False)
print("ONNX",f.stat().st_size/1e6,"MB",flush=True)
from onnxruntime.quantization import quantize_dynamic,QuantType
quantize_dynamic(str(f),str(f8),op_types_to_quantize=["MatMul"],weight_type=QuantType.QInt8,per_channel=True)
print("int8",f8.stat().st_size/1e6,"MB",flush=True)
f.unlink()   # 930MB 的中間檔不留
