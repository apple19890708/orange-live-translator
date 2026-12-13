# 英文新人組基準（newtalent_en）

hololive English -Justice-（2024 出道）的單人雜談／單人遊戲剪輯，用中英雙語燒錄字幕當答案。12-07 建立（使用者：「找 hololive 新的英文主播跟日文主播的個人雜談或一個人的遊戲直播來做校準」）。

- 來源：YouTube 頻道「DD烤肉MAN」的【中英字幕】剪輯（英文剪輯頻道都沒有附字幕檔，只有燒在畫面上的字幕）。只供本機測試，錄音和答案不進版控。
- 英文行（`<id>.en_lines.json`、`<id>.en.json`）→ 辨識答案（`eval_asr_multi.py --newtalent-en`）。OCR 偶爾把空格吃掉、句首的 I 讀成 T 或 l，所以評分只比小寫字母和數字，**只看設定之間的差，不看絕對數字**。
- 中文行（`<id>.ref.json`）→ 翻譯答案（`eval_translation.py --group newtalent_en`）。是字幕組的人工翻譯；OCR 會混簡體字（評分會先轉繁體）。
- 建立工具：`tuning/ocr_ref/make_en_ref.py`（先抽樣整張畫面找到中文列、英文列的位置，再每 0.5 秒只讀這兩列；英文以中文行切句）。
- `4C5UdSbVPzk`（Liz 出道直播剪輯）開頭約 2 分鐘是出道影片的旁白，字幕位置不同、沒收進答案（旁白不是主播本人，剛好不用）。
- Raora Panthera：12-07 沒找到；12-11 夜間用「Raora Panthera 中英字幕」搜尋找到 DD烤肉MAN 的 4 部單人剪輯，已加入（`pjkTrfptghM` 出道直播剪輯）。
- 用途：量英文相關的改動（語言判斷、英文翻譯 Hy-MT2、英文提示詞）。**不要針對這批影片的個別聽錯加修正清單**（CLAUDE.md §2-9）。

共 12 部、約 78 分鐘（12-11 加 Raora 4 部；之前的基準是 8 部、約 55 分鐘）。

| 主播 | 影片 | 長度（分） | 英文行數 | 中文行數 | 標題 |
|---|---|---|---|---|---|
| Cecilia Immergreen | `7RLUklpsk4o` | 3.3 | 86 | 86 | Ceci終於學到了教訓，不能什麼都回答好w【Cecilia Immergreen】【hololive-EN】【中英字幕】 |
| Cecilia Immergreen | `DqgHVQaM7y0` | 11.7 | 193 | 212 | 精通多國語言和多種樂器的超強自動人偶！又是一個自由過頭的靈魂w【Cecilia Immergreen】 【hololiv |
| Elizabeth Rose Bloodflame | `4C5UdSbVPzk` | 14.6 | 198 | 226 | EN有史以來名字最長的成員？說著一口英國腔但不喜歡喝茶的緋紅女王！【Elizabeth Rose Bloodflame】 |
| Gigi Murin | `MHVfXvmsXns` | 3.4 | 71 | 71 | 死神希望Gigi搬去日本？Gigi對這件事的想法！【Gigi Murin】【hololive-EN】【中英字幕】 |
| Gigi Murin | `Q0u_7Gq9mf8` | 7.0 | 159 | 160 | Gigi在出道後的前半年陷入了低潮期？Gigi提醒觀眾別失去了自己的想像力！【Gigi Murin】【hololive- |
| Gigi Murin | `fOEM7--a_Mo` | 3.2 | 59 | 60 | Fauna不在了我該怎麼辦？！懶惰問遊戲授權的Gigi現在只能自己來了w【Gigi Murin】【hololive-EN |
| Gigi Murin | `vHYrPzm-UQ8` | 9.0 | 183 | 184 | 史上最荒誕的3D出道直播？Gigi覺得工作人員很認真地開會討論她荒謬的想法覺得很搞笑w【Gigi Murin】【holo |
| Gigi Murin | `xay2vzkswUk` | 2.9 | 59 | 59 | Gigi危險的過去？聽了都捏一把冷汗w【Gigi Murin】 【hololive-EN】 【中英字幕】 |
| Raora Panthera | `pjkTrfptghM` | 13.7 | 196 | 240 | 繪畫力點滿的意大利粉紅豹！剛出道就宣佈不追捕降臨組了？【Raora Panthera】 |
| Raora Panthera | `_FTdQ46v4uw` | 3.5 | 69 | 74 | 粉絲問的這些問題讓粉豹不知道該怎麼回應w【Raora Panthera】 |
| Raora Panthera | `JRuIy8ISePE` | 3.3 | 62 | 63 | 原來Raora很久以前就在看Ina了？還說祭司在她繪畫的路上幫了她很多！【Raora Panthera】 |
| Raora Panthera | `7IGhkgKTXE8` | 2.5 | 50 | 51 | Raora出道前一週電腦突然壞了？為了hololive投資了一台超頂的電腦！【Raora Panthera】 |
