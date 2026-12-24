"""本機 Ollama 翻譯。"""
from __future__ import annotations

import os
from pathlib import Path

import httpx

from .base import Translator


class OllamaTranslator(Translator):
    def __init__(self, cfg, glossary):
        super().__init__(cfg, glossary)
        self.base_url = (cfg.get("base_url") or "http://127.0.0.1:11434").rstrip("/")
        self.model = cfg["model"]
        # 即時字幕不能等太久：模型卡住（一直生成不停）時 45 秒內放棄，改用備援模型
        self.client = httpx.Client(timeout=httpx.Timeout(45.0, connect=5.0))
        self._supports_think = True
        # 用完後模型留在顯示記憶體多久（Ollama 的 keep_alive）；RoutingTranslator 會把「次要」模型改短
        self.keep_alive = str(cfg.get("keep_alive") or "30m")
        # 模型放在處理器、不佔顯示記憶體（小顯示卡的「次要」模型，見 RoutingTranslator.set_main）
        self.on_cpu = False

    def installed(self, model: str) -> bool:
        """Ollama 裡有沒有這個模型。查不到（Ollama 沒開）就當作有，翻譯時會照原本的錯誤處理。"""
        try:
            r = self.client.get(f"{self.base_url}/api/tags", timeout=5)
            names = {str(m.get("name", "")).lower() for m in r.json()["models"]}
        except Exception:  # noqa: BLE001
            return True
        return model.lower() in names or f"{model.lower()}:latest" in names

    def unload(self, model: str | None = None) -> None:
        """讓 Ollama 立刻把模型移出顯示記憶體（關閉程式、換模型時呼叫）。"""
        try:
            self.client.post(f"{self.base_url}/api/generate",
                             json={"model": model or self.model, "keep_alive": 0}, timeout=5)
        except Exception:
            pass

    def default_options(self) -> dict:
        return {"temperature": float(self.cfg.get("temperature", 0.2)), "num_ctx": 4096}

    def chat(self, system: str, user: str, options: dict | None = None) -> str:
        return self.chat_messages([{"role": "system", "content": system}, {"role": "user", "content": user}], options)

    def chat_messages(self, messages: list[dict], options: dict | None = None) -> str:
        """送出多輪對話（最後一則是要翻的內容），回傳模型原始輸出。"""
        user = messages[-1]["content"]
        options = dict(options or {})
        # 固定隨機種子：同樣的輸入每次得到同樣的譯文（評分才能比較；即時字幕也比較穩定）
        options.setdefault("seed", int(self.cfg.get("seed", 42)))
        # 輸出長度上限：一般譯文遠低於此；偶爾模型會重複生成停不下來，靠這個保證會結束
        options.setdefault("num_predict", min(1024, 128 + len(user)))
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,     # 模型常駐顯示記憶體
            "options": {**self.default_options(), **options},
        }
        if self._supports_think:
            body["think"] = False    # Qwen3 等推理模型：關掉思考，降低延遲
        r = self.post(f"{self.base_url}/api/chat", body)
        if getattr(r, "status_code", 200) == 400 and "think" in r.text:
            # 不支援 think 參數的模型（例如 Sakura）
            self._supports_think = False
            body.pop("think", None)
            r = self.post(f"{self.base_url}/api/chat", body)
        return r.json()["message"]["content"]

    def post(self, url: str, body: dict) -> httpx.Response:
        """送出請求。模型一直重複同一個字時，Ollama 會中止並回 500「token repeat limit reached」
        （11-26 查到：影片字幕翻到一半停住、即時字幕偶爾沒譯文都是這個）。
        這時提高重複懲罰、換一個隨機種子重試一次；其他錯誤照原樣丟出（含 Ollama 回的錯誤內容）。"""
        if self.on_cpu:
            body = {**body, "options": {**(body.get("options") or {}), "num_gpu": 0}}
        r = self.client.post(url, json=body)
        code = getattr(r, "status_code", 200)   # 測試用的假回應可能沒有狀態碼
        if code == 500 and "repeat limit" in r.text:
            opts = dict(body.get("options") or {})
            opts["repeat_penalty"] = float(opts.get("repeat_penalty", 1.0)) + 0.15
            opts["seed"] = int(opts.get("seed", 42)) + 1
            print(f"[translate] 模型重複同一個字被 Ollama 中止，提高重複懲罰重試（{opts['repeat_penalty']:.2f}）")
            r = self.client.post(url, json={**body, "options": opts})
            code = r.status_code
        if code >= 400 and not (code == 400 and "think" in r.text):
            raise httpx.HTTPStatusError(f"Ollama {r.status_code}：{r.text[:300]}", request=r.request, response=r)
        return r


def ollama_log_files() -> list[Path]:
    """Ollama 自己的工作紀錄（Windows 在 %LOCALAPPDATA%/Ollama/server*.log）。"""
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "Ollama" if os.name == "nt" else Path.home() / ".ollama" / "logs"
    return sorted(base.glob("server*.log")) if base.is_dir() else []


def trim_ollama_log(limit_mb: float) -> int:
    """Ollama 的紀錄每個翻譯請求都寫好幾行、只在 Ollama 重開時換新檔，幾天就長到好幾 GB（11-26 發現 3.6GB）。
    超過 limit_mb 就清空：正在寫的 server.log 清成 0（Ollama 開著也可以，之後接著從頭寫），
    舊的 server-1.log 等直接刪。回傳清掉的位元組數。limit_mb <= 0 就不做。"""
    if limit_mb <= 0:
        return 0
    freed = 0
    for f in ollama_log_files():
        try:
            size = f.stat().st_size
            if size < limit_mb * 1024 * 1024:
                continue
            if f.name == "server.log":
                with open(f, "r+b") as fh:
                    fh.truncate(0)
            else:
                f.unlink()
            freed += size
        except OSError as e:
            print(f"[ollama] 清不掉紀錄 {f.name}：{e}")
    return freed

