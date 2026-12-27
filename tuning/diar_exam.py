"""分辨說話者試驗（終極目標 2）。

考題（都用手上已有的錄音）：
  mix3／mix4  把 3、4 位主播各自單人影片的句子交錯接成一段對話（約 5 分鐘，部分重疊），答案完全確定。
              限制：每人的背景聲音不同，比真的聯動簡單，分數偏樂觀。
  solo        單人影片：應該只有一個人。
  collab      真的多人影片：沒有答案，只看分出幾個人。
算分以「一句字幕」為單位：這句時間裡講最久的人＝這句的人，再和答案做最佳對應。

  .venv/Scripts/python.exe tuning/diar_exam.py 9,4,264,222 340,40,40,300 --set mix3 mix4 solo collab --finals <凍結的聽寫.pkl>
"""
import argparse, glob, os, pickle, random, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT / "models" / "exp"
sys.path[:0] = [str(HERE.parent / "src"), str(EXP / "pylib")]
import numpy as np  # noqa: E402

SR = 16000
MIX = {"mix3": ["Hbi4avt9bH4", "q1rMeIHisV4", "TKSfzRnnUto"],                 # 獅白、百灯、熱千
       "mix4": ["XGVP-gRyMMg", "JFVqAnxfRNo", "fcbtuK3c-vk", "OFl-6uUPnbA"],  # 獅白、戌神、宙科、一条
       "mix4b": ["U5mW08Yq3wA", "QHgP0HhbxCs", "MGSoRNeydsM", "9SbKGy803eI"]}  # 鈴鳴、猫又、百灯、兎田
SOLO = ["Hbi4avt9bH4", "q1rMeIHisV4", "TKSfzRnnUto", "Ux8VXZrxptw", "OFl-6uUPnbA", "z9gUKVsKUTI"]
COLLAB = {"ssApU4N_CK0": 2, "_iZzcGFtgaI": 2, "J_Jk-V5XMK4": 3, "gsz4pu-I78s": 3, "kpESf0u_ZyU": 4, "PLNXQK9_Cco": 5}


def pcm(vid, sec=None):
    f = [x for x in glob.glob(str(HERE / "**" / f"{vid}*.pcm"), recursive=True)][0]
    x = np.fromfile(f, "<i2").astype(np.float32) / 32768
    return x[: int(sec * SR)] if sec else x


def build(vids, sents, sec=300, seed=7):
    """回傳 (聲音, [(start, end, 誰)])。每輪 1～3 句，間隔 -0.5～0.5 秒，負的就是重疊。"""
    r = random.Random(seed)
    src = {}
    for v in vids:
        a = pcm(v)
        s = [(b, e) for b, e, _ in sents[v] if 0.8 <= e - b <= 8 and e * SR < len(a)]
        rms = np.sqrt(np.mean(np.concatenate([a[int(b * SR):int(e * SR)] for b, e in s]) ** 2))
        src[v] = (a * (0.08 / rms), iter(s[5:]))
    out, turns, t, last = np.zeros(int((sec + 30) * SR), np.float32), [], 0.5, None
    while t < sec:
        who = r.choice([v for v in vids if v != last]); last = who
        a, it = src[who]
        for _ in range(r.randint(1, 3)):
            try:
                b, e = next(it)
            except StopIteration:
                break
            i = int(t * SR); seg = a[int(b * SR):int(e * SR)]
            out[i:i + len(seg)] += seg
            turns.append((t, t + (e - b), vids.index(who)))
            t += e - b + 0.05
        t = max(turns[-1][0] + 0.3, t + r.uniform(-0.5, 0.5)) if turns else t
    return np.clip(out[: int(t * SR)], -1, 1), turns


_nemo = {}


def nemo(x, live, threads, device):
    import torch
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    if not _nemo:
        d = str(EXP / "diar" / "nemotron-hf")
        _nemo["p"] = AutoProcessor.from_pretrained(d)
        _nemo["m"] = AutoModelForAudioFrameClassification.from_pretrained(d).eval().to(device)
    p, m = _nemo["p"], _nemo["m"]
    with torch.inference_mode():
        if not live:
            i = p(x, sampling_rate=SR, return_tensors="pt").to(device)
            lg = m(**i).logits
        else:
            p.set_streaming_mode("low_latency")
            cache, parts, frame = None, [], 0
            while True:
                first = frame == 0
                a = 0 if first else p.audio_chunk_start(frame)
                n = p.num_samples_first_audio_chunk if first else p.num_samples_per_audio_chunk
                c = x[a:a + n]; end = len(c) < n
                if len(c) < 400:
                    break
                i = p(c, sampling_rate=SR, is_streaming=True, is_first_audio_chunk=first, is_last_audio_chunk=end, return_tensors="pt").to(device)
                o = m(**i, speaker_cache=cache); cache = o.speaker_cache; parts.append(o.logits)
                if end:
                    break
                frame += p.num_mel_frames_per_step
            lg = torch.cat(parts, 1)
    return (lg[0].sigmoid() > 0.5).cpu().numpy()   # (10 ms 格, 8 人)


def app(x, spec, threads):
    """程式裡用的版本（asr/speakers.py，縮小版模型＋onnxruntime）。spec＝step,look,fifo,update（單位 80 毫秒）。"""
    from live_translator.asr.speakers import Diarizer, model_path
    m = model_path()
    d = Diarizer(m, *map(int, spec.split(",")), threads=threads)
    for i in range(0, len(x), 8000):
        d.feed(x[i:i + 8000])
    d.feed(np.zeros(0, np.float32), end=True)
    return np.repeat(d.activity > 0.5, 8, 0)


def label(act, sents):
    """每句：這段時間裡講最久的人；沒人講就 -1。"""
    out = []
    for b, e in sents:
        w = act[int(b * 100):max(int(e * 100), int(b * 100) + 1)].sum(0)
        out.append(int(w.argmax()) if len(w) and w.max() > 0 else -1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tools", nargs="+", help="nemo-live、nemo-full（原版），或 step,look,fifo,update（程式裡的版本）")
    ap.add_argument("--set", nargs="+", default=["mix3", "mix4", "solo", "collab"])
    ap.add_argument("--finals", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sec", type=float, default=300)
    a = ap.parse_args()
    import psutil
    if a.device == "cpu":
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.name == "nt" else 19)
    if any(t.startswith("nemo") for t in a.tools):
        import torch
        torch.set_num_threads(a.threads)
    from scipy.optimize import linear_sum_assignment
    sents = {}
    for v in pickle.load(open(a.finals, "rb")).values():
        sents.setdefault(v["vid"], [(f.start, f.end, f.source) for f in v["finals"]])
    jobs = []
    for n in a.set:
        if n in MIX:
            jobs.append((n, *build(MIX[n], sents, a.sec), len(MIX[n])))
        else:
            for v in (SOLO if n == "solo" else COLLAB):
                x = pcm(v, a.sec)
                jobs.append((f"{n}:{v}", x, [(b, e, None) for b, e, _ in sents[v] if e < len(x) / SR], 1 if n == "solo" else COLLAB[v]))
    for tool in a.tools:
        for name, x, turns, k in jobs:
            t = time.time()
            act = app(x, tool, a.threads) if "," in tool else nemo(x, tool == "nemo-live", a.threads, a.device)
            dt = time.time() - t
            lab = label(act, [(b, e) for b, e, _ in turns])
            used = [lab.count(i) for i in range(act.shape[1])]
            big = sum(u >= max(2, 0.03 * len(lab)) for u in used)
            msg = f"{tool:9s} {name:22s} 真 {k} 人 → 分出 {big} 人 {sorted([u for u in used if u], reverse=True)}（{len(lab)} 句，沒標到 {lab.count(-1)}）"
            if turns and turns[0][2] is not None:
                m = np.zeros((k, act.shape[1]))
                for l, (_, _, w) in zip(lab, turns):
                    if l >= 0:
                        m[w, l] += 1
                r, c = linear_sum_assignment(-m)
                msg += f" 標對 {m[r, c].sum() / len(turns) * 100:.1f}%"
            elif k == 1:
                msg += f" 同一人 {max(used) / max(1, len(lab)) * 100:.1f}%"
            print(msg + f"｜{len(x) / SR:.0f} 秒聲音花 {dt:.1f} 秒", flush=True)
