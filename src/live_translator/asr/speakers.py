"""分辨說話者：聽出「這段時間是第幾個人在說話」（多人直播、聯動用，E246）。

模型是 NVIDIA Nemotron 3 Diarization 的縮小版（sherpa-onnx 官方轉檔，約 100MB，最多分 8 人），用 onnxruntime 在處理器上跑，
不佔顯示記憶體，也不需要 PyTorch。只分得出「不同的人」，不知道名字：依出聲順序編成 1、2、3…。

說話者記憶（SpeakerMemory）照官方做法改寫成 numpy：每個人留幾段最清楚的聲音當記憶，後面的聲音都和它比對，
所以同一個人隔很久再開口，編號還是同一個。
原始程式：Hugging Face transformers 的 nemotron3_diarization（Apache-2.0，Copyright 2026 The HuggingFace Inc. team）。
"""
from __future__ import annotations

import math
import queue
import threading
from pathlib import Path
from typing import Callable

import numpy as np

SR = 16000
HOP, N_FFT = 160, 512      # 每 10 毫秒一格、每格看 32 毫秒
SUB = 8                    # 模型內部 8 格併成一格（80 毫秒）
FRAME_S = HOP * SUB / SR   # 0.08 秒
DIM, SPK = 512, 8
PRE = 0.97


class SpeakerMemory:
    """每個人的聲音記憶（cache）＋最近一段聲音（fifo）。"""

    def __init__(self, fifo: int, update: int, length: int = 264):
        self.fifo_len, self.update_n, self.length = fifo, update, length
        budget = length // SPK - 1
        self.min_pos, self.strong, self.weak = (math.floor(budget * r) for r in (0.5, 0.75, 1.5))
        self.cache = np.zeros((0, DIM), np.float32)
        self.probs = np.zeros((0, SPK), np.float32)
        self.fifo = np.zeros((0, DIM), np.float32)
        self.compressed = False

    def context(self) -> np.ndarray:
        return np.concatenate([self.cache, self.fifo])

    def push(self, chunk: np.ndarray, probs: np.ndarray, silence: np.ndarray) -> None:
        """chunk：這一段的聲音特徵；probs：這次算出來的機率，依序是記憶、最近、這一段。"""
        nc, nf = len(self.cache), len(self.fifo)
        fifo = np.concatenate([self.fifo, chunk])
        pop = min(max(self.update_n, len(fifo) - self.fifo_len), len(fifo)) if len(fifo) > self.fifo_len else 0
        if pop:
            old = self.probs if self.compressed else probs[:nc]
            cache = np.concatenate([self.cache, fifo[:pop]])
            p = np.concatenate([old, probs[nc:nc + nf + len(chunk)][:pop]])
            if len(cache) > self.length:
                cache, p = self._compress(cache, p, silence)
                self.compressed = True
            self.cache, self.probs, fifo = cache, p, fifo[pop:]
        self.fifo = fifo

    def _compress(self, emb: np.ndarray, p: np.ndarray, silence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """只留最有代表性的 length 格：每個人都有保障名額，剛聽到的稍微優先。"""
        n = len(p)
        lp, lq = np.log(np.maximum(p, 0.25)), np.log(np.maximum(1 - p, 0.25))
        s = lp - lq + lq.sum(1, keepdims=True) - math.log(0.5)
        talk = p > 0.5
        s[~talk] = -np.inf
        pos = s > 0
        s[~pos & talk & (pos.sum(0, keepdims=True) >= self.min_pos)] = -np.inf
        s[self.length:] += 0.05
        for k, boost in ((self.strong, 2 * math.log(2)), (self.weak, math.log(2))):
            k = min(k, n)
            top = np.argpartition(-s, k - 1, axis=0)[:k]
            np.put_along_axis(s, top, np.take_along_axis(s, top, 0) + boost, 0)
        s = np.concatenate([s, np.full((1, SPK), np.inf, s.dtype)])   # 每人一格固定放「安靜」
        flat = s.T.reshape(-1)
        top = np.argpartition(-flat, self.length - 1)[: self.length]
        end = (n + 1) * SPK
        top = np.sort(np.where(np.isneginf(flat[top]), end, top))
        idx = np.where(top == end, n, np.minimum(top % (n + 1), n))
        return (np.concatenate([emb, silence[None]]).astype(np.float32)[idx],
                np.concatenate([p, np.zeros((1, SPK), p.dtype)])[idx])


class Diarizer:
    """feed() 餵聲音、activity 是目前算好的結果：(80 毫秒格, 8 人) 的說話機率。
    step／look：一次算幾格、多聽後面幾格才算（越大越省處理器、越慢出來）。"""

    def __init__(self, model: str | Path, step: int, look: int, fifo: int, update: int, threads: int = 2):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")   # 沒工作時不要空轉佔處理器
        self.net = ort.InferenceSession(str(model), o, providers=["CPUExecutionProvider"])
        self.step, self.look, self.fifo, self.update = step, look, fifo, update
        self.reset()

    def reset(self) -> None:
        self.mem = SpeakerMemory(self.fifo, self.update)
        self.buf = np.zeros(N_FFT // 2, np.float32)   # 第一格的視窗中心在 0 秒，前面補安靜
        self._last = 0.0
        self.parts: list[np.ndarray] = []
        self.frames = 0

    def feed(self, x: np.ndarray, end: bool = False) -> None:
        if x.size:
            pre = np.empty(x.size, np.float32)
            pre[0], pre[1:] = x[0] - PRE * self._last, x[1:] - PRE * x[:-1]
            self._last = float(x[-1])
            self.buf = np.concatenate([self.buf, pre])
        full = (self.step + self.look) * SUB
        while self.buf.size >= (full - 1) * HOP + N_FFT:
            self._run(full, self.step)
        if end:
            self.buf = np.concatenate([self.buf, np.zeros(N_FFT // 2, np.float32)])
            n = (self.buf.size - N_FFT) // HOP + 1
            n = n // SUB * SUB
            while n >= SUB:
                self._run(min(n, full), min(n // SUB, self.step))
                n = (self.buf.size - N_FFT) // HOP + 1
                n = n // SUB * SUB

    def peek(self) -> np.ndarray:
        """還沒湊滿一次的最後一小段先算來看（不影響之後的結果）：一句話剛講完就要知道中間有沒有換人。"""
        buf = np.concatenate([self.buf, np.zeros(N_FFT // 2, np.float32)])
        n = ((buf.size - N_FFT) // HOP + 1) // SUB * SUB
        if n < SUB:
            return np.zeros((0, SPK), np.float32)
        p, _, _, c = self._infer(buf, n)
        return p[c:c + n // SUB].astype(np.float32)

    def _infer(self, buf: np.ndarray, mels: int):
        ctx = self.mem.context()
        logits, emb, silence = self.net.run(None, {
            "frontend/preemphasized": buf[None, : (mels - 1) * HOP + N_FFT],
            "chunk_mel_length": np.array(mels, np.int64),
            "context_embeds": ctx[None], "context_length": np.array(len(ctx), np.int64)})
        p = 1 / (1 + np.exp(-logits.reshape(-1, SPK)))
        return p[: len(p) // SUB * SUB].reshape(-1, SUB, SPK).mean(1), emb, silence, len(ctx)

    def _run(self, mels: int, keep: int) -> None:
        p, emb, silence, c = self._infer(self.buf, mels)
        self.mem.push(emb[0][c:c + keep], p, silence)
        self.parts.append(p[c:c + keep].astype(np.float32))
        self.frames += keep
        self.buf = self.buf[keep * SUB * HOP:]

    @property
    def activity(self) -> np.ndarray:
        if len(self.parts) > 1:
            self.parts = [np.concatenate(self.parts)]
        return self.parts[0] if self.parts else np.zeros((0, SPK), np.float32)


# ---- 模型檔 ----
MODEL_NAME = "nemotron-3-diarization.int8.onnx"
MODEL_SHA256 = "f8080df07a3d4f9410cca87d2af09f07d0d71eb293665a7913ae13a262af3040"
MODEL_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
             "sherpa-onnx-nemotron-3-diarization-int8-2026-12-21.tar.bz2")
LIVE = dict(step=25, look=6, fifo=264, update=222)       # 每 2 秒算一次，最慢約 2.5 秒後知道是誰
OFFLINE = dict(step=340, look=40, fifo=40, update=300)   # 整段錄音：一次算 27 秒，快很多


def model_path() -> Path:
    from ..config import ROOT

    return ROOT / "models" / "speakers" / MODEL_NAME


def ensure_model(notify=lambda s: None) -> Path:
    """沒有模型就從 sherpa-onnx 官方下載（65MB），核對後只取出模型檔，壓縮檔不留。"""
    import hashlib
    import tarfile

    import httpx

    path = model_path()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    pack, tmp = path.with_suffix(".download"), path.with_suffix(".tmp")
    try:
        with httpx.stream("GET", MODEL_URL, follow_redirects=True, timeout=30) as r, open(pack, "wb") as f:
            r.raise_for_status()
            total, got, shown = int(r.headers.get("content-length") or 0), 0, -1
            for part in r.iter_bytes(1 << 20):
                f.write(part)
                got += len(part)
                if total and got * 10 // total != shown:
                    shown = got * 10 // total
                    notify(f"下載分辨說話者模型…{shown * 10}%（共 {total / 1e6:.0f}MB）")
        h = hashlib.sha256()
        with tarfile.open(pack, "r:bz2") as t, open(tmp, "wb") as f:
            src = t.extractfile(next(m for m in t.getmembers() if m.isfile() and m.name.endswith("/" + MODEL_NAME)))
            while chunk := src.read(1 << 20):
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != MODEL_SHA256:
            raise ValueError("下載的檔案核對不符")
        tmp.replace(path)
    finally:
        pack.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
    return path


# ---- 誰說了哪一句 ----
class Roster:
    """把模型的聲道換成「說話者 1、2、3」。說過兩句以上、或加起來滿 3 秒才算一個人，
    而且確定有兩個人以上才標：單人直播不會出現標示。"""

    def __init__(self):
        self.talk: dict[int, list] = {}   # 聲道 → [句數, 秒數]
        self.order: list[int] = []

    def add(self, who: list[tuple[int, float]]) -> bool:
        """who＝這句的 talkers()，只算講最久的人。回傳「有沒有新確定一個人」（之前的句子要補標）。"""
        if not who:
            return False
        ch, sec = who[0]
        t = self.talk.setdefault(ch, [0, 0.0])
        t[0], t[1] = t[0] + 1, t[1] + sec
        if ch in self.order or not (t[0] >= 2 or t[1] >= 3.0):
            return False
        self.order.append(ch)
        return True

    def number(self, who: list[tuple[int, float]] | None) -> int:
        """標示用的號碼（寫法見 events.SubtitleEvent.speaker）；講最久的人還沒確定就先不標。"""
        if not who or len(self.order) < 2 or who[0][0] not in self.order:
            return 0
        return int("".join(str(self.order.index(ch) + 1) for ch, _ in who if ch in self.order))


def talkers(act: np.ndarray, f0: float, f1: float) -> list[tuple[int, float]]:
    """第 f0～f1 格是誰在講：[（聲道, 秒數）]，講最久的在前；沒人講就是空的。
    第二個人講滿 1 秒、而且有第一個人的四分之一以上才列（真的多人直播約 2～6 成的句子這樣，E246）。"""
    a = max(0, int(f0))
    w = (act[a:max(a + 1, math.ceil(f1))] > 0.5).sum(0) * FRAME_S
    top = [(int(i), float(w[i])) for i in np.argsort(-w, kind="stable")[:2] if w[i] > 0]
    return top[:1] + [t for t in top[1:] if t[1] >= 1.0 and t[1] >= top[0][1] / 4]


def turns(act: np.ndarray, min_s: float = 0.6) -> list[tuple[int, float, float]]:
    """一段機率（通常是一句話的時間）裡輪流說話的情形：[(聲道, 開始秒, 結束秒)]，相鄰的一定是不同人。
    兩人同時講時算原本在講的人；不到 min_s 秒的插話（「うん」、笑聲）不算換人。"""
    runs: list[list] = []
    cur = -1
    for i, row in enumerate(act > 0.5):
        if not row.any():
            continue
        if cur < 0 or not row[cur]:
            cur = int(act[i].argmax())
        if runs and runs[-1][0] == cur and i - runs[-1][2] <= 1.0 / FRAME_S:
            runs[-1][2] = i + 1
        else:
            runs.append([cur, i, i + 1])
    out: list[list] = []
    for r in runs:
        if (r[2] - r[1]) * FRAME_S < min_s:
            continue
        if out and out[-1][0] == r[0]:
            out[-1][2] = r[2]
        else:
            out.append(r)
    return [(c, a * FRAME_S, b * FRAME_S) for c, a, b in out]


def split_words(words: list[tuple[str, float, float]], who: list[tuple[int, float, float]],
                punct_s: float = 0.8, any_s: float = 0.0) -> list[tuple[str, float, float]]:
    """換人說話的地方把一句切開。words＝[(字, 開始, 結束)]、who＝turns()。
    只切在離換人最近的「。！？」後面（差 punct_s 秒以內）；any_s > 0 時，沒有標點也可以切在這麼近的字中間。
    找不到適合的地方就不切：切在一句話中間，兩邊都會翻壞。回傳 [(文字, 開始, 結束)]。"""
    cuts: list[int] = []
    for (_, _, a), (_, b, _) in zip(who, who[1:]):
        lo, hi = min(a, b), max(a, b)
        best = None
        for i in range(1, len(words)):
            t = (words[i - 1][2] + words[i][1]) / 2
            far = max(lo - t, t - hi, 0.0)
            if not words[i][0].strip() or words[i][0].strip()[0] in "。！？!?、」』）)":
                continue
            end = words[i - 1][0].strip()[-1:] in tuple("。！？!?")
            if far <= punct_s if end else 0 < any_s >= far:
                key = (not end, far, abs(t - (lo + hi) / 2))
                if best is None or key < best[0]:
                    best = (key, i)
        if best:
            cuts.append(best[1])
    def tiny(a: int, b: int) -> bool:   # 只剩標點或一個字：不值得自成一句
        return sum(c.isalnum() for w, _, _ in words[a:b] for c in w) < 2

    edge = [0]
    for i in sorted(set(cuts)):
        if not tiny(edge[-1], i):
            edge.append(i)
    while len(edge) > 1 and tiny(edge[-1], len(words)):
        edge.pop()
    return [("".join(w for w, _, _ in words[i:j]).strip(), words[i][1], words[j - 1][2])
            for i, j in zip(edge, [*edge[1:], len(words)]) if j > i]


def label_lines(audio: np.ndarray, spans: list[tuple[float, float]], model: str | Path, threads: int = 4) -> list[int]:
    """整段錄音：每一句（開始, 結束）是說話者幾號；只有一個人就全部是 0。"""
    d = Diarizer(model, **OFFLINE, threads=threads)
    for i in range(0, audio.size, SR * 30):
        d.feed(audio[i:i + SR * 30])
    d.feed(np.zeros(0, np.float32), end=True)
    act, r = d.activity, Roster()
    who = [talkers(act, a / FRAME_S, b / FRAME_S) for a, b in spans]
    for w in who:
        r.add(w)
    return [r.number(w) for w in who]


class LiveSpeakers:
    """即時模式：另開一個執行緒聽同一份聲音，知道某句是誰說的就送出 state="speaker" 的事件（同一個 id，只補標示）。
    字幕照常先出，不等這裡；處理不來就丟掉聲音，不拖慢聽譯。"""

    KEEP_S = 600.0      # 機率只留最近 10 分鐘
    MAX_LINES = 3000

    def __init__(self, model: str | Path, emit, threads: int = 2, diarizer: Diarizer | None = None):
        self.emit = emit
        self.d = diarizer or Diarizer(model, **LIVE, threads=threads)
        self.q: queue.Queue = queue.Queue(maxsize=2000)   # 約 1 分鐘的聲音
        self.lines: dict[int, list] = {}                  # 句子 id → [開始, 結束, 誰在講（None＝還不知道）]
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._clear()

    def _clear(self) -> None:
        self.d.reset()
        self.roster = Roster()
        self.anchors: list[tuple[int, float]] = []   # （已餵的取樣數, 當時的串流秒數）：暫停、丟聲音後時間會跳
        self.fed = 0
        self.base = 0                                # activity 第 0 列是第幾格（舊的會丟掉）
        with self._lock:
            self.lines.clear()

    # ---- 任何執行緒 ----
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="speakers", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread and self._thread.is_alive():
            try:
                self.q.put(("stop", 0.0, None), timeout=5)
            except queue.Full:
                return
            self._thread.join(timeout=5)

    def reset(self) -> None:
        """換一個分頁聽：重新認人。"""
        self._put("reset", 0.0, None)

    def feed(self, t0: float, chunk: np.ndarray) -> None:
        self._put("audio", t0, chunk)

    def on_event(self, ev) -> None:
        """訂閱事件匯流排：記下定稿的句子和時間。"""
        if ev.state in ("retract", "drop"):
            with self._lock:
                self.lines.pop(ev.id, None)
        elif ev.state in ("final", "translated"):
            with self._lock:
                old = self.lines.get(ev.id)
                if old is None:
                    self.lines[ev.id] = [ev.start, ev.end, None]
                    while len(self.lines) > self.MAX_LINES:
                        self.lines.pop(next(iter(self.lines)))
            if old is None:
                self._put("check", 0.0, None)

    def ask_turns(self, t0: float, t1: float) -> Callable[[], list[tuple[int, float, float]]]:
        """問 t0～t1 秒（一句話）裡是誰輪流在說。馬上回來，不等計算；要用時再呼叫回傳的函式拿 turns()，
        最多等 1 秒，拿不到就是空的（那句照原樣不切）。"""
        reply: queue.Queue = queue.Queue(maxsize=1)
        if not (self._thread and self._thread.is_alive()) or not self._put("turns", t0, (t1, reply)):
            return list

        def result() -> list[tuple[int, float, float]]:
            try:
                return reply.get(timeout=1.0)
            except queue.Empty:
                return []
        return result

    def _put(self, *item) -> bool:
        try:
            self.q.put_nowait(item)
            return True
        except queue.Full:
            return False

    # ---- 自己的執行緒 ----
    def _run(self) -> None:
        while True:
            kind, t0, chunk = self.q.get()
            try:
                if kind == "audio":
                    self._audio(t0, chunk)
                elif kind == "reset":
                    self._clear()
                elif kind == "turns":
                    chunk[1].put(self._turns(t0, chunk[0]))
                elif kind == "check":
                    self._label()
                else:
                    self.d.feed(np.zeros(0, np.float32), end=True)
                    self._label(final=True)
                    return
            except Exception as e:  # noqa: BLE001  分辨失敗不影響字幕
                print(f"[speakers] 分辨說話者停止：{e!r}")
                return

    def _audio(self, t0: float, chunk: np.ndarray) -> None:
        if not self.anchors or abs(self._time(self.fed) - t0) > 0.05:
            self.anchors.append((self.fed, t0))
        self.fed += chunk.size
        before = self.d.frames
        self.d.feed(chunk)
        if self.d.frames == before:
            return
        keep = int(self.KEEP_S / FRAME_S)
        if len(self.d.activity) > keep * 1.2:
            cut = len(self.d.activity) - keep
            self.d.parts = [self.d.activity[cut:].copy()]
            self.base += cut
            while len(self.anchors) > 1 and self.anchors[1][0] <= self.base * SUB * HOP:
                self.anchors.pop(0)
        self._label()

    def _turns(self, t0: float, t1: float) -> list[tuple[int, float, float]]:
        if not self.anchors:
            return []
        act, f0, f1 = self.d.activity, self._frame(t0), self._frame(t1)
        if f1 > len(act):
            act = np.concatenate([act, self.d.peek()])
        return turns(act[max(0, int(f0)):math.ceil(f1)])

    def _time(self, n: int) -> float:
        n0, t0 = self.anchors[-1]
        return t0 + (n - n0) / SR

    def _frame(self, t: float) -> float:
        """串流秒數 → activity 的第幾列。"""
        n, end = 0.0, None
        for i, (n0, t0) in enumerate(self.anchors):
            if t0 <= t or i == 0:
                n = n0 + max(0.0, t - t0) * SR
                end = self.anchors[i + 1][0] if i + 1 < len(self.anchors) else None
        if end is not None:
            n = min(n, end)
        return n / (SUB * HOP) - self.base

    def _label(self, final: bool = False) -> None:
        if not self.anchors:
            return
        act, out, grew = self.d.activity, [], False
        with self._lock:
            todo = [(i, ln) for i, ln in self.lines.items() if ln[2] is None]
            for i, ln in todo:
                f0, f1 = self._frame(ln[0]), self._frame(ln[1])
                if f1 > len(act) and not final:
                    continue
                ln[2] = talkers(act, f0, f1)
                grew |= self.roster.add(ln[2])
                out.append(i)
            if grew:     # 新確定一個人：之前的句子一起補標
                out = [i for i, ln in self.lines.items() if ln[2] is not None]
            nums = [(i, self.roster.number(self.lines[i][2])) for i in out]
        from ..events import SubtitleEvent

        for i, n in nums:
            if n:
                self.emit(SubtitleEvent(i, "speaker", "", speaker=n))
