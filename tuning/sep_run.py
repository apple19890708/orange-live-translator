"""人聲分離試驗（終極目標 1）：把 benchmark/song 的片段去掉伴奏，存成 cache/exp/sep/<名稱>_<id>.npy（16 kHz 單聲道 float32）。

  .venv/Scripts/python.exe tuning/sep_run.py uvr happysynth takane --threads 4        # 處理器
  .venv/Scripts/python.exe tuning/sep_run.py mel happysynth --device cuda             # 顯示卡
片段名稱：exam.json 的歌、「檔名:起:迄」，或「idol:tune」「idol:test」「idol:<歌 id>」（IdolSongsJp 的完整混音，已經做過的跳過）。輸出只是暫存，用完可刪。
"""
import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT / "models" / "exp"
sys.path[:0] = [str(EXP / "pylib"), str(EXP / "pylib2")]
import numpy as np  # noqa: E402

OUT = ROOT / "cache" / "exp" / "sep"
SR = 16000


def clips(names):
    exam = {s["id"]: s for s in json.loads((HERE / "benchmark/song/exam.json").read_text(encoding="utf-8"))}
    for n in names:
        if n.startswith("idol:"):
            from idol_exam import DIR, TEST
            for s in json.loads((DIR / "idol.json").read_text(encoding="utf-8")):
                i = s["id"]
                if n[5:] in (i, "test" if i[:3] in TEST else "tune"):
                    yield i, f"idol/{i}.mix.pcm", 0.0, (DIR / f"{i}.mix.pcm").stat().st_size / 2 / SR
        elif n in exam:
            yield n, exam[n]["pcm"], exam[n]["start"], exam[n]["end"]
        else:
            f, a, b = n.split(":")
            yield f"{Path(f).stem}-{a}-{b}", f, float(a), float(b)


def load(pcm, a, b):
    with open(HERE / "benchmark" / "song" / pcm, "rb") as f:
        f.seek(int(a * SR) * 2)
        return np.frombuffer(f.read(int((b - a) * SR) * 2), "<i2").astype(np.float32) / 32768


def resample(x, a, b):
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(a, b)
    return resample_poly(x, b // g, a // g, axis=-1).astype(np.float32)


def uvr(threads):
    import sherpa_onnx as s
    c = s.OfflineSourceSeparationConfig(model=s.OfflineSourceSeparationModelConfig(
        uvr=s.OfflineSourceSeparationUvrModelConfig(model=str(EXP / "uvr/UVR-MDX-NET-Voc_FT.onnx")), num_threads=threads))
    sep = s.OfflineSourceSeparation(c)

    def run(st):
        o = sep.process(sample_rate=44100, samples=np.ascontiguousarray(st))
        return np.asarray(o.stems[0].data)
    return run


def mel(device):
    import torch
    import yaml

    class L(yaml.SafeLoader):
        pass
    L.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: tuple(l.construct_sequence(n)))
    sys.path.insert(0, str(EXP / "melband" / "zft"))
    from zft_roformer.mel_band_roformer import MelBandRoformer   # ZFTurbo 的版本（MIT）；新版 bs_roformer 套件和這個模型檔對不上
    cfg = yaml.load((EXP / "melband/config_kj.yaml").read_text(encoding="utf-8"), L)
    m = MelBandRoformer(**cfg["model"])
    sd = torch.load(EXP / "melband/MelBandRoformer.ckpt", map_location="cpu", weights_only=True)
    print(m.load_state_dict(sd.get("state_dict", sd), strict=True))
    m.eval().to(device)

    def run(st):
        n, hop = 352800, 176400
        x = np.pad(st, ((0, 0), (hop, n)))
        out, w = np.zeros_like(x), np.zeros(x.shape[-1], np.float32)
        win = np.hanning(n).astype(np.float32) + 1e-4
        with torch.inference_mode(), torch.autocast(device, enabled=device == "cuda"):
            for i in range(0, x.shape[-1] - n + 1, hop):
                y = m(torch.from_numpy(x[None, :, i:i + n]).to(device)).float().cpu().numpy()[0]
                out[:, i:i + n] += y.reshape(2, -1)[:, :n] * win
                w[i:i + n] += win
        return (out / np.maximum(w, 1e-4))[:, hop:hop + st.shape[-1]]
    return run


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tool", choices=["uvr", "mel"])
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.device == "cpu":   # 使用者可能在玩遊戲：最低優先權
        import psutil
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
        import torch
        torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    run = uvr(a.threads) if a.tool == "uvr" else mel(a.device)
    for name, pcm, s, e in clips(a.clips):
        if name[3:4] == "-" and (OUT / f"{a.tool}_{name}.npy").exists():
            continue
        x = resample(load(pcm, s, e), SR, 44100)
        t = time.time()
        y = run(np.stack([x, x])).mean(0)
        dt = time.time() - t
        y = resample(y, 44100, SR)
        np.save(OUT / f"{a.tool}_{name}.npy", y)
        print(f"{a.tool} {name} {e - s:.0f} 秒 花 {dt:.1f} 秒（{dt / (e - s):.2f} 倍）音量 原 {np.sqrt((x**2).mean()):.3f} 人聲 {np.sqrt((y**2).mean()):.3f}", flush=True)
