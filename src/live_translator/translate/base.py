"""翻譯層介面。要換翻譯來源（本機 Ollama、雲端 API）只要改 config 的 translate.provider。"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Sequence

from .postprocess import postprocess

LANG_NAMES = {"ja": "日文", "en": "英文", "ko": "韓文", "zh": "中文"}

FILLERS = {
    "ja": "「えっと」「あの」「なんか」",
    "en": "「um」「uh」「like」「you know」",
}


def system_prompt(lang: str) -> str:
    name = LANG_NAMES.get(lang, "外文")
    fillers = FILLERS.get(lang, "口頭禪")
    return f"""你是專業的{name}翻中字幕譯者，負責即時翻譯直播主、VTuber、影片的語音辨識結果。
規則：
- 只輸出「目前這句」的繁體中文（台灣用語）譯文，不要解釋、不要加引號、不要附原文。
- 語音辨識可能有錯字或斷句不完整，請依前文推測合理意思。
- 原文可能夾雜英文單字或英文句子，英文部分也要一起翻成自然的中文，不要保留英文（專有名詞、歌名除外）。
- 口語自然簡潔，像台灣字幕組。{fillers}等口頭禪可省略。
- 人名、專有名詞依詞彙表；沒有的人名保留原文或用常見譯名。
- 如果這句只有語助詞或無意義，輸出原意的簡短中文（例如「嗯」「欸？」）。"""


def batch_system_prompt(lang: str) -> str:
    name = LANG_NAMES.get(lang, "外文")
    return f"""你是專業的{name}翻中字幕譯者。使用者會給你編號的{name}字幕行，請逐行翻成繁體中文（台灣用語）。
規則：
- 輸出行數必須與輸入相同，每行格式為「編號|譯文」，不要多餘說明。
- 字幕常把一句話拆成多行，請參考上下文讓譯文通順，但每行只放該行對應的內容。
- 原文可能夾雜英文，英文部分也要翻成中文（專有名詞、歌名除外）。
- 口語自然簡潔，像台灣字幕組。人名、專有名詞依詞彙表。"""


# 舊名稱相容
SYSTEM_PROMPT = system_prompt("ja")
BATCH_SYSTEM_PROMPT = batch_system_prompt("ja")


# 「草」在直播裡是「笑死」，但也是一般的字：天草、浅草、煙草、「草が生えてる」「草って食えるんだよ」（E151）。
# 只有句尾的「〜て草」「草!」和「草生える、草すぎ、草なんだけど」才是口頭用語
_ONLY_WHEN = {"草": re.compile(r"(?<![一-鿿々の])草(?=[。、!！…\swWｗ]|$|生え[るた](?!ところ|場所)|すぎ|なんだ[がけよ])"),
          # ハッピ（法被）：「ハッピーターン、ハッピーバースデー」不是；「ハッピーの再販、ハッピー欲しい」是聽錯的寫法
          "ハッピ": re.compile(r"ハッピ(?!ー)|ハッピー(?=の|を|欲し)"),
          # レポ（repo，看完活動的心得、遊戲 R.E.P.O.）：「レポート」是報告、「レポラボ」是聽錯的 ねぽらぼ（E177）
          # E214：ワンちゃん（狗狗）聽寫後和「ワンチャン（有機會）」同音，後面接「ある、いける、勝てる」才是後者
          "ワンちゃん": re.compile(r"ワンちゃん(?=ある(?:か|ぞ|かも|っしょ|でしょ|よ|な|[、。!！?？]|$)|(?:いけ|行け|勝て|狙え)る)"),
          # E216：千葉 是「千速」聽錯的寫法（標題有輪堂千速才在詞庫裡）；真的講千葉縣時不動
          "千葉": re.compile(r"千葉(?![県市線駅都港]|ロッテ|出身|の(?:方|ほう|実家))"),
          "ポラボ": re.compile(r"(?<![ァ-ヶー])ポラボ"),
          # E217 品牌、角色：整個片假名詞相同才套用（ドンキーコング、ジャイアント、ニトリル、カテゴリ 不是）；
          # ガチャガチャ 是聲音或抽卡時不動，講機台、店、轉的時候才是扭蛋
          **{w: re.compile(rf"(?<![ァ-ヶー]){w}(?![ァ-ヶー])")
             for w in ("セガ", "コナミ", "トミカ", "レゴ", "ニトリ", "イケア", "ドンキ", "ダイソー", "ダイソン", "ルンバ",
                       "ジャイアン", "クロミ", "マイメロ", "バンダイ", "ミスド", "ヨドバシ",
                       "タイパ", "インフル", "オールした")},
          "ガチャガチャ": re.compile(r"ガチャガチャ(?=(?:を)?回|の(?:機械|景品|中身|店|コーナー|カプセル)|屋|コーナー|専門店|で(?:当|出|取|ゲット)|(?:を)?(?:買|見つけ))|(?:カプセル|百円|100円|500円).{0,8}ガチャガチャ"),
          # E220 遊戲角色、怪物：四個字以內的片假名要整個詞相同才套用（ネザーランド、ブレイズン 不是）
          **{w: re.compile(rf"(?<![ァ-ヶー]){w}(?![ァ-ヶー])") for w in (
              "エンドラ", "ネザー", "ウィザー", "ピグリン", "ツルハシ", "エリトラ", "ブレイズ", "スポナー",
              "ヒトカゲ", "ゼニガメ", "ロコン", "ニャース", "コダック", "ヤドン", "ヤドラン", "ラプラス",
              "イーブイ", "エーフィ", "カビゴン", "メタモン", "ゲンガー", "ワニノコ", "トゲピー", "ウパー",
              "ドオー", "ルギア", "ホウオウ", "ハッサム", "キモリ", "アチャモ", "ラルトス", "ナエトル",
              "ヒコザル", "ルカリオ", "パチリス", "パルキア", "ポカブ", "ケロマツ", "モクロー", "ニャビー",
              "アシマリ", "サルノリ", "ヒバニー", "メッソン", "ウールー", "ワンパチ", "ニャオハ", "ホゲータ",
              "クワッス", "パモ", "ルイージ", "キノピオ", "ヨッシー", "クリボー", "コログ",
          )},
          # E222 動漫角色：整個片假名詞相同才套用；「ゾロ目」是同數字
          **{w: re.compile(rf"(?<![ァ-ヶー]){w}(?![ァ-ヶー目])") for w in (
              "ルフィ", "ゾロ", "サンジ", "ミカサ", "デンジ", "アルミン", "リヴァイ", "フェルン", "エミリア", "ハウル", "ピッコロ", "アシタカ")},
          # E224 射擊遊戲用語：グレ（グレる、グレー 不是）、スナ（スナック 不是）、スモーク（燻製不是）、チーター（獵豹）、
          # 野良（野良貓、野良仕事）、安置（安置所）只在像遊戲的說法時套用
          "グレ": re.compile(r"(?<![ァ-ヶー])グレ(?=投|飛|を?(?:持|使|くら|食ら|当)|で(?:倒|やら|困|死|削)|(?:が|は)?(?:ある|ない)|\s?\d|[、。!！?？]|$)"),
          "スモーク": re.compile(r"(?<![ァ-ヶー])スモーク(?=を?(?:焚|炊|たい|投|張)|グレ)"),
          "スナ": re.compile(r"(?<![ァ-ヶー芋])スナ(?=に(?:抜|撃|やら)|(?:が)?い(?:る|た)|で抜)"),
          "芋って": re.compile(r"(?<![一-鿿])芋って(?=[るた]|ん[だじな])"),   # 「長芋って言う」不是
          "リスキル": re.compile(r"(?<![ァ-ヶー])リスキル(?![ァ-ヶー])"),
          "キルレ": re.compile(r"(?<![ァ-ヶー])キルレ(?![ァ-ヶー])"),
          "タレット": re.compile(r"(?<![ァ-ヶー])タレット(?![ァ-ヶー])"),
          "野良": re.compile(r"野良(?=の(?:人|方|味方)|で(?:やっ|やる|入|回|遊)|さん|パ|募集)"),
          "安置": re.compile(r"安置(?!所|室|さ|し)"),
          "チーター": re.compile(r"^(?!.*(?:動物|サバンナ|速い|足)).*チーター(?=(?:が|を|は)?(?:通報|BAN|バン|対策)|(?:が)?(?:いる|い)(?:ん|た|っ)|に(?:撃|やら|殺)|(?:だ|じゃ)[ろねん])", re.S),
          "色違い": re.compile(r"色違い(?=厳選|(?:が|も)?(?:出|粘|来た|孵化|ゲット)|の?(?:ポケモン|個体))|ポケモン.{0,20}色違い"),
          # 12-25：バックナンバー（樂團 back number）也是「過期雜誌」；優里 是「優里さん」這種人名以外、講歌的時候；ハチワレ 也是賓士貓的花色
          "バックナンバー": re.compile(r"バックナンバー(?!を?(?:読|買|取り寄せ|購入)|の?(?:雑誌|号))(?<!雑誌のバックナンバー)"),
          "ラルク": re.compile(r"(?<![ァ-ヶー])ラルク(?![ァ-ヶー])"),
          "マーベル": re.compile(r"(?<![ァ-ヶー])マーベル(?!ラス)"),
          "ハチワレ": re.compile(r"ハチワレ(?!猫|の(?:猫|ネコ|柄|子猫))"),
          # E232：「好感度、高感度」不是靈敏度；「チェイス」也是人名；漫威角色名不可以是別的片假名詞的一部分
          "感度": re.compile(r"(?<![好高])感度"),
          "チェイス": re.compile(r"(?<![ァ-ヶー])チェイス(?=(?:が|は)?(?:始|開始|終|長|中|うま|上手))"),
          **{w: re.compile(rf"(?<![ァ-ヶー]){w}(?![ァ-ヶー])") for w in ("ハルク", "グルート", "サノス", "ヴェノム")},
          "メリクリ": re.compile(r"(?<![ァ-ヶー])メリクリ(?!ス)"),
          # E215 歌手、歌名：和一般詞、角色名同字的，前後有「歌、曲、ライブ」等才套用
          **{w: re.compile(rf"(?<![ァ-ヶー]){w}(?![ァ-ヶー・]).{{0,15}}(?:歌|曲|唄|ライブ|カラオケ|アルバム)|(?:歌|曲|唄|ライブ|カラオケ|アルバム).{{0,15}}(?<![ァ-ヶー]){w}(?![ァ-ヶー・])")
             for w in ("ロキ", "シャルル", "サザン", "バンプ", "ラッド", "スピッツ", "マリーゴールド")},
          "すすきの": re.compile(r"(?:札幌|北海道).*すすきの|すすきの(?=に(?:行|い[っく])|行っ|で(?:飲|食|遊)|駅|の(?:街|店|夜|居酒屋|ラーメン))"),
          # E212：ゲーマーズ 是 hololive 的團名才套用（一般是「玩家們」）；中の人（「世の中の人、家の中の人」不是）；
          # コール 是演唱會喊應援（電話、イコール、アルコール 不是）；歌ってみた 是翻唱影片（「一回歌ってみた」是唱了看看）
          "ゲーマーズ": re.compile(r"(?:ホロライブ|ホロ)ゲーマーズ|(?:フブキ|ミオ|おかゆ|ころね).{0,20}ゲーマーズ|ゲーマーズ.{0,20}(?:フブキ|ミオ|おかゆ|ころね)"),
          "中の人": re.compile(r"(?<![一-鿿の])中の人(?![一-鿿])"),
          "コール": re.compile(r"(?<![ァ-ヶー])コール(?=(?:の)?(?:練習|覚え|入れ|して|し[たて]|が揃|が聞|ありがと)|[&＆・]レス|動画)"),
          "歌ってみた": re.compile(r"歌ってみた(?=動画|(?:を|も|は|の|が)?(?:出|投稿|上げ|アップ|公開|撮|録|ありがと|話|企画|コラボ))"),
          "セトリ": re.compile(r"(?<![ァ-ヶー])セトリ(?![ァ-ヶー])"),
          # E209 遊戲術語：天井（天花板）、ラグ（地毯、ラグビー）、キャリー（行李箱）、エイム（エイムズ）只在講遊戲時套用
          "天井": re.compile(r"天井(?=まで(?:回|引|いっ|行)|到達|分(?:の|回)|叩|した|する)|(?:ガチャ|すり抜け|ピックアップ).{0,10}天井"),
          "ラグ": re.compile(r"(?<![ァ-ヶー])ラグ(?![ァ-ヶー]|マット|を敷)"),
          "キャリー": re.compile(r"(?<![ァ-ヶー])キャリー(?![ァ-ヶー])"),
          "エイム": re.compile(r"(?<![ァ-ヶー])エイム(?![ァ-ヶー])"),
          "ナーフ": re.compile(r"(?<![ァ-ヶー])ナーフ(?![ァ-ヶー])"),
          # E208 成員名字：フレア（裙子、太陽閃焰）、フワモコ（輕飄飄）、オリー（オリーブ）等只在像人名時套用
          "フレア": re.compile(r"(?<![ァ-ヶー])フレア(?![ァ-ヶー]|スカート|パンツ)(?<!太陽フレア)(?<!ソーラーフレア)"),
          "フワモコ": re.compile(r"フワモコ(?=ちゃん|さん|先輩|と|が|も|は|、|!|！|$)"),
          "フワワ": re.compile(r"(?<![ァ-ヶー])フワワ(?![ァ-ヶー])"),
          "モココ": re.compile(r"(?<![ァ-ヶー])モココ(?![ァ-ヶー])"),
          "オリー": re.compile(r"(?<![ァ-ヶー])オリー(?![ァ-ヶー])"),
          "カエラ": re.compile(r"(?<!木村)(?<![ァ-ヶー])カエラ(?![ァ-ヶー])"),
          "ムーナ": re.compile(r"(?<![ァ-ヶー])ムーナ(?![ァ-ヶー])"),
          "キアラ": re.compile(r"(?<![ァ-ヶー])キアラ(?![ァ-ヶー])"),
          "ちょこ先": re.compile(r"ちょこ先(?!生)"),
          "こぼちゃん": re.compile(r"(?<!で)こぼちゃん"),
          "すいちゃん": re.compile(r"(?<![やうぐく])すいちゃん"),
          "かなたん": re.compile(r"かなたん(?![だで])"),
          "おまるん": re.compile(r"おまるん(?!で|だ)"),
          "まつりちゃん": re.compile(r"(?<!お)まつりちゃん"),
          # E207：セブン（數字 7、遊戲角色）、レバー（拉桿）、いくら（多少）、もんじゃ（〜もんじゃない）只在講店家、食物時套用
          "セブン": re.compile(r"セブン(?=イレブン|で(?:買|売)|に(?:行|寄)|行っ|の(?:おにぎり|弁当|コーヒー|スイーツ|アイス|チキン))"),
          "レバー": re.compile(r"レバー(?=.{0,6}(?:食|焼|刺|肉|ニラ|串))|(?:食べ|焼|鶏|豚|牛|ニラ).{0,4}レバー"),
          "いくら": re.compile(r"いくら(?:丼|の軍艦|の醤油)|(?:ウニ|サーモン|マグロ|鮭)[とやも、].{0,3}いくら|いくら[とやも、].{0,3}(?:ウニ|サーモン|マグロ|鮭)"),
          "イクラ": re.compile(r"(?<![ァ-ヶー])イクラ(?![ァ-ヶー])"),
          "もんじゃ": re.compile(r"(?<![んなるたいの])もんじゃ(?=焼|屋|食|を|ストリート)"),
          "ユニバ": re.compile(r"(?<![ァ-ヶー])ユニバ(?![ァ-ヶー])"),
          "パフェ": re.compile(r"(?<![ァ-ヶー])パフェ(?!クト)"),
          # E206 作品名：ワンピース 平常是洋裝，前後有作品的詞才算；ナルト 也是拉麵的魚板；バイオ 只算遊戲的說法
          "ワンピース": re.compile(r"ワンピース(?=の(?:漫画|アニメ|映画|最新|最終|キャラ|話|実写)|を?全巻|って(?:漫画|アニメ))|(?:漫画|アニメ|ルフィ|ゾロ|尾田|ジャンプ).*ワンピース|ワンピース.*(?:漫画|アニメ|ルフィ|ゾロ|尾田|ジャンプ|\d+巻)"),
          "ナルト": re.compile(r"^(?!.*(?:ラーメン|チャーシュー|かまぼこ|具材|うどん)).*(?<![ァ-ヶー])ナルト(?![ァ-ヶー]|たい焼|鯛)", re.S),
          "バイオ": re.compile(r"(?<![ァ-ヶー])バイオ(?=\s?[0-9０-９]|\s?RE|やっ|やる|やり|の配信|の新作|ヴィレッジ)"),
          "エヴァ": re.compile(r"(?<![ァ-ヶー])エヴァ(?![ァ-ヶー]|[・･])"),
          "スプラ": re.compile(r"(?<![ァ-ヶー])スプラ(?![ァ-ヶー])"),
          "マリカ": re.compile(r"(?<![ァ-ヶー])マリカ(?![ァ-ヶー]|ちゃん|さん|様)"),
          "ニーア": re.compile(r"(?<![ァ-ヶー])ニーア(?!ちゃん|さん)"),
          "スタレ": re.compile(r"(?<![ァ-ヶー])スタレ(?![ァ-ヶー])"),
          "ペルソナ": re.compile(r"(?<![ァ-ヶー])ペルソナ(?=\s?[0-9０-９]|やっ|やる|やり|の|シリーズ|好き|が|は|も|、|$)"),
          "ひぐらし": re.compile(r"ひぐらし(?!の(?:声|鳴き)|が鳴|鳴)"),
          "コボ": re.compile(r"(?<![ァ-ヶー])コボ(?![ァ-ヶー])"),
          "白神": re.compile(r"白神(?!山|岳|社)"),
          "ロゴ": re.compile(r"(?<![ァ-ヶー])ロゴ(?![スァ-ヶ])"),
          # コンボ（連擊）：「コンボタン」是「〜ボタン」聽錯黏在一起（E204）
          "コンボ": re.compile(r"(?<!フル)コンボ(?!タ|イ)"),
          "レポ": re.compile(r"レポ(?![ーラ])"),
          # 標題提到戌神ころね時的 コロネ（E177）：「コロネスキー」是粉絲名
          "コロネ": re.compile(r"コロネ(?!スキー)"),
          # 「マイクロメートル」是微米，不是公尺；「ニャアニャア」是貓叫，不是安雅（E183、E186）
          # E190：ヤゴ＝YAGOO；ポン＝出包（「ポンする」是麻將的碰）；ロケ＝外景（ロケット、ロケラン不是）
          "ヤゴ": re.compile(r"(?<![ァ-ヶー])ヤゴ(?![ァ-ヶ])"),
          "ポン": re.compile(r"(?<![ァ-ヶー])ポン(?=です|じゃ|だ|[はがをの。、!！?？\d]|$)"),
          "ロケ": re.compile(r"(?<![ァ-ヶー])ロケ(?![ァ-ヶー])"),
          # E199：ブリーチ＝漫畫《死神》（漂白、染髮的不動）；リーチ＝麻將立直（攻擊距離「リーチが長い」不動）；メイプル＝遊戲（楓糖不動）
          "ブリーチ": re.compile(r"ブリーチ(?=読|見|の(?:キャラ|作者|アニメ|漫画)|\d+番隊|はもう)|(?:漫画|アニメ|ジャンプ).{0,8}ブリーチ"),
          "リーチ": re.compile(r"(?<![ァ-ヶー])リーチ(?=[!！?？。、\s]|$|し[てたま]|する|も入|の鬼|か[かけ])"),
          "メイプル": re.compile(r"(?<![ァ-ヶー])メイプル(?![ァ-ヶー]|味|の[木葉香])"),
          "ウルト": re.compile(r"(?<![ァ-ヶー])ウルト(?![ァ-ヶー])"),
          "フルコン": re.compile(r"フルコン(?![ァ-ヶー])"),
          "ハンゲ": re.compile(r"(?<![ァ-ヶー])ハンゲ(?![ァ-ヶ])"),
          "リリカ": re.compile(r"リリカ(?!ル)"),
          "メートル": re.compile(r"(?<![ァ-ヶー])メートル"),
          "アニャ": re.compile(r"(?<![ァ-ヶー])アニャ(?![ァ-ヶー])")}


def glossary_for(glossary: dict[str, str], text: str) -> dict[str, str]:
    """這句可以用的詞彙表：原文裡只是碰巧同字的（天草、ハッピーターン）拿掉，提示詞和譯文取代都不會把真的草換成「笑死」。"""
    drop = [k for k, pat in _ONLY_WHEN.items() if k in glossary and not pat.search(text)]
    return {k: v for k, v in glossary.items() if k not in drop} if drop else glossary


def relevant_glossary(glossary: dict[str, str], texts: Sequence[str]) -> dict[str, str]:
    """只留原文裡真的出現的詞。全部塞進提示詞的話，模型會把詞彙表的詞亂套到無關的句子。"""
    joined = " ".join(texts)
    return {k: v for k, v in glossary_for(glossary, joined).items() if k and k in joined}


def glossary_block(glossary: dict[str, str]) -> str:
    if not glossary:
        return ""
    return "詞彙表（原文 → 譯文）：\n" + "\n".join(f"- {k} → {v}" for k, v in glossary.items())


def build_user_prompt(text: str, context: Sequence[tuple[str, str]], glossary: dict[str, str]) -> str:
    parts = []
    g = glossary_block(glossary)
    if g:
        parts.append(g)
    if context:
        parts.append("前文（原文 → 譯文）：\n" + "\n".join(f"- {s} → {t}" for s, t in context))
    parts.append(f"目前這句：\n{text}")
    return "\n\n".join(parts)


_TITLE_DROP = re.compile(r"^\(\d+\)\s*|\s*-\s*YouTube\s*$|#\S+")


def clean_title(title: str, limit: int = 80) -> str:
    """分頁標題 → 翻譯背景用的直播標題：去掉「- YouTube」、通知數「(3)」、hashtag，最多 limit 字。"""
    t = _TITLE_DROP.sub(" ", title or "")
    t = re.sub(r"\s+", " ", t).strip()
    return t[:limit]


class Translator(ABC):
    def __init__(self, cfg, glossary: dict[str, str]):
        self.cfg = cfg
        self.glossary = glossary
        self.opencc = cfg.get("opencc") or None
        self.topic = ""  # 直播標題（B2：translate.title_context 開啟時給 Sakura 當背景）
        self._base_glossary = glossary   # 不含「標題提到的成員暱稱」的詞彙表（set_title_names）
        self._members: dict | None = None

    def set_topic(self, title: str) -> None:
        """設定目前聽譯分頁的標題（關掉聽譯時給空字串）。"""
        self.topic = clean_title(title)
        self.set_title_names(title)

    def set_title_names(self, title: str) -> None:
        """標題提到的成員，把她容易和一般詞搞混的暱稱（ねね→音音）加進翻譯詞彙表；換標題就換掉（E149）。
        已經在詞彙表的詞不覆蓋（使用者優先）。換成新的 dict，不改到共用的那一份。"""
        if not self.cfg.get("title_names", True):
            return
        from ..asr.title_names import load_members, title_glossary

        if self._members is None:
            self._members = load_members(self.cfg.get("auto_glossary"))
        extra = {k: v for k, v in title_glossary(title, self._members).items() if k not in self._base_glossary}
        self.glossary = {**self._base_glossary, **extra} if extra else self._base_glossary

    @abstractmethod
    def chat(self, system: str, user: str) -> str:
        """送出一次對話，回傳模型原始輸出。"""

    def translate(self, text: str, context: Sequence[tuple[str, str]] = (), lang: str = "ja") -> str:
        raw = self.chat(system_prompt(lang), build_user_prompt(text, context, relevant_glossary(self.glossary, [text])))
        return postprocess(raw, self.opencc, glossary_for(self.glossary, text))

    def translate_batch(self, lines: Sequence[str], context: Sequence[tuple[str, str]] = (),
                        lang: str = "ja") -> list[str]:
        """一次翻多行（字幕檔用）。解析失敗的行退回逐句翻譯。"""
        if not lines:
            return []
        parts = []
        g = glossary_block(relevant_glossary(self.glossary, lines))
        if g:
            parts.append(g)
        if context:
            parts.append("前文（已翻譯，僅供參考）：\n" + "\n".join(f"- {s} → {t}" for s, t in context))
        parts.append("請翻譯：\n" + "\n".join(f"{i + 1}|{ln}" for i, ln in enumerate(lines)))
        raw = self.chat(batch_system_prompt(lang), "\n\n".join(parts))
        result = parse_batch(raw, len(lines))
        out = []
        for i, src in enumerate(lines):
            t = result.get(i + 1)
            if t is None:
                out.append(self.translate(src, context, lang))
            else:
                out.append(postprocess(t, self.opencc, glossary_for(self.glossary, src)))
        return out

    def unload(self) -> None:
        """釋放模型佔用的資源；雲端 API 不需要。"""

    def keep_only(self, lang: str) -> None:
        """只留翻這個語言的模型，其他移出顯示記憶體（只有一個模型時不用做事）。"""

    def set_main(self, lang: str) -> None:
        """指定主要語言（它的模型用完留久一點）；只有一個模型時不用做事。"""

    def can_save_gpu(self) -> bool:
        """選單「省顯示卡模式」有沒有作用；只有依語言選模型時才有。"""
        return False

    def set_save_gpu(self, on: bool) -> bool:
        """省顯示卡模式開／關；回傳 False＝省記憶體版的模型沒有下載。"""
        return True

    def unload_unused_ja(self) -> None:
        """省顯示卡模式換掉的日文模型再移出一次；只有依語言選模型時才有。"""

    def all_models(self) -> list[str]:
        m = getattr(self, "model", "")
        return [m] if m else []

    def warmup(self) -> None:
        try:
            self.translate("こんにちは")
        except Exception as e:
            print(f"[translate] warmup failed: {e!r}")


def parse_batch(raw: str, n: int) -> dict[int, str]:
    from .postprocess import _THINK_RE

    raw = _THINK_RE.sub("", raw)
    out: dict[int, str] = {}
    for line in raw.splitlines():
        line = line.strip()
        if "|" not in line:
            continue
        num, _, text = line.partition("|")
        num = num.strip().lstrip("#").rstrip(".")
        if num.isdigit() and 1 <= int(num) <= n and text.strip():
            out.setdefault(int(num), text.strip())
    return out


def build_translator(cfg, glossary: dict[str, str]) -> Translator:
    """cfg.models 有設定（例如 {ja: sakura, en: qwen3:8b}）時，依語言選模型；否則全部用 cfg.model。"""
    models = dict(cfg.get("models") or {})
    if models:
        from .router import RoutingTranslator

        default = _build_single(cfg, glossary)
        by_lang = {}
        for lang, model in models.items():
            if not model:
                continue
            sub = dict(cfg)
            sub["model"] = model
            sub.pop("models", None)
            by_lang[lang] = _build_single(sub, glossary)
        return RoutingTranslator(cfg, glossary, by_lang, default)
    return _build_single(cfg, glossary)


def build_partial_translator(cfg, glossary: dict[str, str]) -> Translator | None:
    """暫定譯文（長句還沒講完時先翻的灰字）另用的模型（translate.partial_model）；沒設定＝和定稿同一個，回傳 None。"""
    model = str(cfg.get("partial_model") or "").strip()
    if not model:
        return None
    sub = dict(cfg)
    sub["model"] = model
    sub.pop("models", None)
    return _build_single(sub, glossary)


def _build_single(cfg, glossary: dict[str, str]) -> Translator:
    provider = (cfg.get("provider") or "ollama").lower()
    if provider == "ollama":
        if "sakura" in str(cfg["model"]).lower():
            from .sakura import SakuraSmallTranslator, SakuraTranslator

            small = "1.5b" in str(cfg["model"]).lower()
            return (SakuraSmallTranslator if small else SakuraTranslator)(cfg, glossary)
        if any(k in str(cfg["model"]).lower() for k in ("hy-mt", "hunyuan-mt")):
            from .hymt import HyMTTranslator

            return HyMTTranslator(cfg, glossary)
        from .ollama import OllamaTranslator

        return OllamaTranslator(cfg, glossary)
    if provider in ("openai", "openrouter"):
        from .openai_compat import OpenAICompatTranslator

        return OpenAICompatTranslator(cfg, glossary)
    raise ValueError(f"未知的翻譯 provider：{provider}")
