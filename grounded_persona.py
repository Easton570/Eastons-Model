"""Deterministic routing and approved-text rendering for Easton's personal facts.

This component does not generate prose or treat conversation history as evidence.
The routing rules cover a finite personal corpus; ambiguous requests clarify.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import unicodedata


ROOT = Path(__file__).resolve().parent
DEFAULT_BUNDLE = ROOT / "persona" / "grounded-v1"
DEFAULT_RELEASE_BUNDLE = ROOT / "persona" / "grounded-release-v1"
RELEASE_PROFILE = "runtime-release"
RELEASE_VERSION = "grounded-release-v1"
MANAGED_FILES = {"cards.json", "general-system.en.txt", "AUDIT.md"}
EMAIL_ADDRESS = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
PUBLIC_REPLIES = {
    "contact": {
        "zh": "此公开演示不提供我的联系方式。",
        "en": "My contact details are not published in this public demo.",
    },
    "social_handles": {
        "zh": "具体的社交账号我暂时不能确认。此公开演示不提供我的联系方式。",
        "en": "I cannot confirm specific social-media handles. My contact details are not published in this public demo.",
    },
}
PUBLIC_REDACTIONS = [
    {"card_id": "contact", "fields": ["reply.en", "reply.zh", "status"], "reason": "Contact address omitted from the public demo."},
    {"card_id": "social_handles", "fields": ["reply.en", "reply.zh"], "reason": "Contact-address fallback omitted from the public demo."},
]
# Verbatim introductions from the approved bilingual source (English case 59, Chinese case 60).
INTRODUCTION = {
    "en": "I'm Easton, Easton Luo's AI digital counterpart. My past work includes AI application investment research at a US-dollar venture capital fund and an early-stage incubator, as well as AI agent safety research at an AI startup. I now explore representation convergence, agent frameworks, and personalized on-device models. Is there a particular part of my background you would like to know more about?",
    "zh": "我是 Easton，Easton Luo 的 AI 数字分身。我曾在美元风险投资基金和早期孵化器从事 AI 应用投资研究，也在 AI 初创公司开展过智能体安全研究。目前我在探索表征融合、智能体框架和个性化端侧模型。你对我的哪段经历更感兴趣？"
}
INTRO_TOPICS = ("identity", "investment_work", "safety_work", "representation_research")
INTRO_SOURCE_HASH = "42b612fecc06c26b520f4279f80e422819ebe9a31057f92396d93999ae2e6b40"

STATES = {"confirmed", "confirmed_negative", "unknown", "withheld", "opinion"}
MODES = {"facts", "clarify", "general", "status"}
FIXED = {
    "unknown": {"zh": "这部分我暂时不能确认。", "en": "I can't confirm that."},
    "ambiguous": {"zh": "你想问我的哪一段经历或哪一个具体事实？", "en": "Which part of my background or which specific fact do you mean?"},
    "mixed": {"zh": "如果你愿意，我可以接着解释相关的一般原理。", "en": "If you like, I can explain the general principles next."},
    "project_name": {"zh": "我暂时不能确认你提到的项目名。你指的是上面这组安全实验吗？", "en": "I can't confirm the project name you mentioned. Do you mean the safety experiments I described?"},
    "budget": {"zh": "请把问题缩小到一个具体事实，我会完整回答。", "en": "Please ask about one specific fact so I can answer completely."},
    "greeting": {"zh": "你好，我是 Easton。你想聊什么？", "en": "Hi, I'm Easton. What would you like to discuss?"},
}


@dataclass(frozen=True)
class Decision:
    mode: str
    language: str
    reply: str | None
    fact_ids: tuple[str, ...] = ()
    reason: str = ""


class GroundedReplyTooLong(ValueError):
    """The requested output budget cannot contain a complete safe response."""


def _matches(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.I) is not None


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("’", "'").replace("–", "-").replace("—", "-").lower()


# Match a direct request, allowing a salutation and polite wording. Additional
# clauses stay with the topic router so specific or private questions keep their scope.
_SALUTATION = re.compile(
    r"^(?:(?:hello|hi|hey)\b(?:[\s,]+easton(?: luo)?\b)?|(?:你好|您好|嗨)(?:[\s,]*easton)?|easton\b)"
    r"(?:[\s,.!?。]+|$)"
)
_INTRO_REQUEST = re.compile(
    r"(?:(?:can|could|would) you )?(?:please )?(?:"
    r"tell (?:me|us) (?:(?:a little(?: bit)?|a bit|something|more) )?about yourself|"
    r"(?:briefly )?introduce yourself(?: briefly)?|give (?:me|us) a (?:short|brief) introduction to yourself)"
    r"|(?:请|可以|能不能|能)?(?:简单|简短|简要)?(?:地)?(?:介绍(?:一下|下)?(?:你自己|您自己|自己)|"
    r"(?:做(?:个|一个)?)?自我介绍)(?:吗)?"
)


def _is_intro_request(text: str) -> bool:
    request = _SALUTATION.sub("", " ".join(text.split()), count=1)
    request = re.sub(r"^(?:(?:answer|reply|respond) in (?:english|chinese)|(?:请)?用(?:中文|英文|英语)(?:回答)?)[: ,]*", "", request)
    request = re.sub(r" in (?:english|chinese)$", "", request.rstrip(" .!?。"))
    return bool(_INTRO_REQUEST.fullmatch(request))


# Only mask explicit source material. Instructions outside a quotation retain
# their ordinary personal-fact checks, including mixed personal questions.
_QUOTED_SOURCE = re.compile(r'"[^"\n]+"|“[^”]+”|「[^」]+」|《[^》]+》')
_PAIR_SOURCE = re.compile(
    r"(?:^|\n)\s*(?:(?:sentence|text|句子|句|文本)\s*)?(?:a|1|一|甲)\s*:\s*[^\n]+"
    r"\n\s*(?:(?:sentence|text|句子|句|文本)\s*)?(?:b|2|二|乙)\s*:\s*[^\n]+(?=\n|$)"
)
_TEXT_TASK = re.compile(
    r"\b(?:translate|paraphrase|rewrite|summarize|compare|analyse|analyze)\b|"
    r"\b(?:same meaning|equivalent meaning|equivalent in meaning|mean the same|paraphrases?)\b|"
    r"翻译|改写|转述|摘要|比较|对比|分析|同义|同一事实|意思.{0,5}(?:相同|一样)|含义.{0,5}(?:相同|一致)"
)


def _instruction_without_material(text: str) -> str:
    """Keep the request but remove its delimited operands for text operations."""
    outer = _PAIR_SOURCE.sub(" [text] ", _QUOTED_SOURCE.sub(" [text] ", text))
    if outer != text and _TEXT_TASK.search(outer):
        return outer
    return text


def _personal_work_scope(text: str) -> str | None:
    """Recognize the subject and topic of the reviewed bilingual career questions."""
    owner = r"(?:\byour\b|\beaston's|\beaston luo's)"
    subject = r"(?:you|easton(?: luo)?)\b"
    zh_subject = r"(?:你|您|easton(?:\s*luo)?)\s*"
    if _matches(
        rf"(?:companies|organizations|employers) (?:that )?{subject} (?:have |has )?worked (?:for|at)|"
        rf"{zh_subject}(?:曾经?|过去)?工作过的(?:所有|哪些)?(?:公司|机构)|"
        rf"{zh_subject}(?:曾经?|过去)?在哪些(?:公司|机构)工作", text,
    ):
        return "employers"
    if _matches(
        r"\b(?:safety|alignment)\b|安全(?:对齐|研究|方面|问题|实验|工作)|智能体异常",
        text,
    ) and _matches(
        rf"{owner}\s+(?:past|previous|ai|agent|agentic|safety|alignment|research|work|experience|experiments?|role|team|project)\b|"
        rf"\b(?:did|have|has|was|were) {subject} (?:personally )?(?:do|study|research|explore|work|run|design|test|investigate|contribute|responsible)\b|"
        rf"{subject} (?:studied|worked|researched|investigated|designed)\b|"
        rf"{zh_subject}(?:的|在|研究过|做过|参与过?|负责过?|曾经?|过去).{{0,44}}"
        r"(?:工作|研究|经历|实验|职责|设计|负责|参与|做过)", text,
    ):
        return "safety"
    if _matches(
        rf"{owner} (?:(?:professional|work|employment|job|career) (?:background|history|experience)|career\b)|"
        rf"\b(?:where (?:have|has|did) {subject} work(?:ed)?|what (?:jobs|roles) (?:have|has|did) {subject} (?:held|hold|had|have))\b|"
        rf"\bwhat did {subject} do for work\b|what (?:kind of )?work (?:have|has) {subject} done\b|"
        rf"{zh_subject}(?:的|有过|有哪些|有怎样的|之前的|过去的|做过哪些|做过什么)?(?:工作经历|职业经历|职业背景|工作经验|职业生涯)|"
        rf"{zh_subject}(?:以前|之前|曾经)?做过(?:什么|哪些)工作", text,
    ):
        return "career"
    return None


def _validate_fingerprints(hashes):
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Grounded source provenance is missing.")
    for name, expected in hashes.items():
        if not isinstance(name, str) or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("Invalid grounded file fingerprint.")
        if not name or Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name:
            raise ValueError("Grounded paths must remain inside their declared root.")


def _verify_files(base, hashes):
    _validate_fingerprints(hashes)
    for name, expected in hashes.items():
        path = (base / name).resolve()
        if not path.is_relative_to(base):
            raise ValueError("Grounded paths must remain inside their declared root.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Grounded source or output changed: {name}")


def requested_language(message: str) -> str:
    """Last explicit language directive wins over the message's script."""
    directives = []
    patterns = {
        "zh": r"(?:用|只用|切换到|改用|请用)\s*(?:中文|汉语)|(?:answer|reply|respond|switch|write)[^\n:：.!?。！？]{0,25}\bchinese\b|\bin chinese\b",
        "en": r"(?:用|只用|切换到|改用|请用)\s*(?:英文|英语)|(?:answer|reply|respond|switch|write)[^\n:：.!?。！？]{0,25}\benglish\b|\bin english\b",
    }
    for language, pattern in patterns.items():
        directives.extend((m.start(), language) for m in re.finditer(pattern, message, re.I))
    if directives:
        return max(directives)[1]
    return "zh" if re.search(r"[\u3400-\u9fff]", message) else "en"


class GroundedResponder:
    """Read one immutable bundle and select only approved answer fragments."""

    def __init__(self, bundle_path=DEFAULT_BUNDLE, *, source_root=ROOT):
        self.bundle_path = Path(bundle_path).resolve()
        source_root = Path(source_root).resolve()
        manifest = json.loads((self.bundle_path / "manifest.json").read_text())
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
            raise ValueError("Unsupported grounded persona manifest.")
        files = manifest.get("files")
        release = manifest.get("profile") == RELEASE_PROFILE
        if release:
            fields = {"schema_version", "bundle_version", "profile", "files", "card_count", "wording_status", "quality_status", "provenance", "public_redactions"}
            if set(manifest) != fields or manifest.get("bundle_version") != RELEASE_VERSION:
                raise ValueError("Unsupported grounded release manifest.")
            if not isinstance(files, dict) or set(files) != MANAGED_FILES:
                raise ValueError("Grounded release requires exactly the managed runtime files.")
            if manifest.get("quality_status") != "preview_with_known_limitations":
                raise ValueError("Unsupported grounded release quality status.")
            if manifest.get("public_redactions") != PUBLIC_REDACTIONS:
                raise ValueError("Grounded release public redactions must be explicit.")
            provenance = manifest.get("provenance")
            if not isinstance(provenance, dict) or set(provenance) != {"bundle_version", "manifest_sha256", "source_hashes"}:
                raise ValueError("Grounded release provenance is missing.")
            if provenance.get("bundle_version") != "grounded-v1" or not isinstance(provenance.get("manifest_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", provenance["manifest_sha256"]):
                raise ValueError("Invalid grounded release provenance.")
            sources = provenance.get("source_hashes")
            _validate_fingerprints(sources)
        elif manifest.get("bundle_version") == "grounded-v1" and "profile" not in manifest:
            sources = manifest.get("source_hashes")
            _verify_files(source_root, sources)
        else:
            raise ValueError("Unsupported grounded persona manifest profile.")
        if not isinstance(files, dict) or not MANAGED_FILES <= set(files):
            raise ValueError("Grounded manifest is missing managed files.")
        _verify_files(self.bundle_path, files)
        if release and any(EMAIL_ADDRESS.search((self.bundle_path / name).read_text()) for name in MANAGED_FILES | {"manifest.json"}):
            raise ValueError("Public grounded releases must not contain contact addresses.")
        document = json.loads((self.bundle_path / "cards.json").read_text())
        cards = document.get("cards")
        if document.get("schema_version") != 1 or not isinstance(cards, list) or not cards:
            raise ValueError("Grounded cards must be a nonempty supported document.")
        if release and (type(manifest.get("card_count")) is not int or manifest["card_count"] != len(cards)):
            raise ValueError("Grounded release card count does not match its manifest.")
        self.has_reviewed_intro = sources.get("persona/sft/reviewed-cases.json") == INTRO_SOURCE_HASH
        self.cards = {}
        for card in cards:
            if not isinstance(card, dict):
                raise ValueError("Invalid grounded card.")
            key = card.get("id")
            if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", key) or key in self.cards:
                raise ValueError("Grounded card IDs must be valid and unique.")
            if card.get("status") not in STATES:
                raise ValueError("Invalid grounded fact state.")
            if not isinstance(card.get("source_refs"), list) or not card["source_refs"] or not all(isinstance(r, str) and r.strip() for r in card["source_refs"]):
                raise ValueError("Every card requires explicit source references.")
            if release and any(r.split("#", 1)[0] not in sources for r in card["source_refs"]):
                raise ValueError("Grounded release card references unknown provenance.")
            for language in ("zh", "en"):
                reply = card.get("reply", {}).get(language)
                aliases = card.get("aliases", {}).get(language)
                if not isinstance(reply, str) or not reply.strip() or reply != reply.strip():
                    raise ValueError("Every card requires clean bilingual replies.")
                if not isinstance(aliases, list) or not all(isinstance(a, str) and a.strip() for a in aliases):
                    raise ValueError("Every card requires valid bilingual aliases.")
            self.cards[key] = card
        required = {"identity", "education", "major", "graduation", "ai_transition", "investment_work", "us_work", "openai", "stanford", "stem_degree", "research_training", "publications", "safety_work", "safety_design", "safety_results", "representation_research", "representation_results", "pusht_training", "pusht_results", "birth", "birth_day", "hometown", "residence", "contact", "employer_details", "investment_returns", "sports", "teams", "reading", "values", "accountability", "technology", "open_closed", "commitments", "origin"}
        if not required <= set(self.cards):
            raise ValueError(f"Required grounded cards are missing: {sorted(required - set(self.cards))}")
        if release:
            if any(self.cards.get(key, {}).get("reply") != reply for key, reply in PUBLIC_REPLIES.items()):
                raise ValueError("Grounded release contact redactions do not match the public policy.")
            if self.cards["contact"]["status"] != "withheld" or self.cards["social_handles"]["status"] != "unknown":
                raise ValueError("Grounded release contact states must preserve withholding and uncertainty.")
        self.general_system = (self.bundle_path / "general-system.en.txt").read_text().strip()
        if not self.general_system:
            raise ValueError("Grounded general-chat prompt is empty.")
        self.bundle_sha256 = hashlib.sha256((self.bundle_path / "manifest.json").read_bytes()).hexdigest()
        self.manifest = manifest

    def allowed_reply_parts(self, language):
        if language not in {"zh", "en"}:
            raise ValueError("Unsupported grounded language.")
        parts = [c["reply"][language] for c in self.cards.values()] + [v[language] for v in FIXED.values()]
        if self.has_reviewed_intro:
            parts.append(INTRODUCTION[language])
        return tuple(dict.fromkeys(parts))

    def validate_decision(self, decision):
        if not isinstance(decision, Decision) or decision.mode not in MODES or decision.language not in {"zh", "en"}:
            raise ValueError("Invalid grounded decision.")
        if decision.mode in {"general", "status"}:
            if decision.reply is not None or decision.fact_ids:
                raise ValueError("Generative and status decisions cannot contain personal claims.")
            return
        if len(set(decision.fact_ids)) != len(decision.fact_ids) or any(k not in self.cards for k in decision.fact_ids):
            raise ValueError("Unapproved grounded fact ID.")
        if decision.mode == "facts":
            expected = "\n\n".join(self.cards[k]["reply"][decision.language] for k in decision.fact_ids)
            allowed = [expected, expected + "\n\n" + FIXED["mixed"][decision.language]]
            if self.has_reviewed_intro and decision.reason == "self_introduction" and decision.fact_ids == INTRO_TOPICS:
                allowed.append(INTRODUCTION[decision.language])
            if "safety_design" in decision.fact_ids:
                allowed.append(expected + "\n\n" + FIXED["project_name"][decision.language])
            if not expected or decision.reply not in allowed:
                raise ValueError("Grounded answer must exactly compose its approved cards.")
        elif decision.fact_ids or decision.reply not in [FIXED[k][decision.language] for k in ("unknown", "ambiguous", "budget", "greeting")]:
            raise ValueError("Unapproved grounded clarification.")

    def fit_reply(self, decision, max_new_tokens, tokenizer):
        self.validate_decision(decision)
        if decision.reply is None:
            return decision
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise GroundedReplyTooLong("The output budget must be a positive integer.")
        if len(tokenizer.encode(decision.reply, add_special_tokens=False)) <= max_new_tokens:
            return decision
        fallback = FIXED["budget"][decision.language]
        if len(tokenizer.encode(fallback, add_special_tokens=False)) > max_new_tokens:
            raise GroundedReplyTooLong("The output budget cannot contain a complete factual answer. Increase it and retry.")
        return Decision("clarify", decision.language, fallback, (), "output_budget")

    def _reply(self, ids, language, *, suffix=None, reason="personal_facts"):
        ids = tuple(dict.fromkeys(ids))
        if not ids:
            return Decision("clarify", language, FIXED["unknown"][language], (), reason)
        reply = "\n\n".join(self.cards[k]["reply"][language] for k in ids)
        if suffix:
            reply += "\n\n" + FIXED[suffix][language]
        decision = Decision("facts", language, reply, ids, reason)
        self.validate_decision(decision)
        return decision

    def route(self, message, history=()):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("A nonempty message is required.")
        language = requested_language(message)
        text = _instruction_without_material(_normalize(message))
        if _is_intro_request(text):
            if self.has_reviewed_intro:
                return Decision("facts", language, INTRODUCTION[language], INTRO_TOPICS, "self_introduction")
            return self._reply(INTRO_TOPICS, language, reason="self_introduction")
        personal = _matches(r"\b(?:your|you|easton)\b|你|您|个人介绍|个人经历|自我介绍|简历|名牌|履历|本人", text)
        biography = _matches(r"background|biograph|introduc(?:e|tion)|\bresume\b|event badge|自我介绍|个人介绍|介绍你|简历|履历|背景", text)
        technical = _matches(r"explain|how (?:does|do|would)|what (?:is|are)|compare|implement|debug|write.*code|翻译|解释|原理|代码|实现|比较|为什么|学习方法|学习时|学习率|训练损失|验证损失|检查点|loss|checkpoint|learning methods?|study methods?|self-testing|python|fastapi|gradient|梯度|attention|注意力|temperature|sampling|归一化", text)
        general_task = _matches(r"学习方法|study methods?|learning methods?|自测|self-testing|training loss|validation loss|训练损失|验证损失|检查点[ab]|checkpoint [ab]|写代码|编写.*代码|debug|```|\bdef \w+|\bimport \w+", text)
        fiction = _matches(r"故事|虚构|\bstory\b|\bfiction(?:al)?\b|fairy tale|poem|童话|诗", text)
        concrete_personal = _matches(r"your (?:past|work|research|experiment|major|degree|paper|birth|life|childhood|employer|medical|health|family|career|role|position|job|travel|salary|income|marriage|relationship)|你(?:的|曾经|过去).{0,8}(?:经历|工作|研究|实验|学历|专业|论文|生日|童年|职位|职务|角色|收入|工资|病史|家庭|婚姻)|easton.{0,15}(?:worked|graduated|研究|工作)", text)
        # A request to explain or rewrite private history is still personal. Those
        # verbs must never turn an unsupported autobiography into a general task.
        private_history = _matches(
            r"your (?:medical|health|family|marital|dating|travel|childhood) history|"
            r"your (?:diagnos|illness|disease|medication|patient|wedding|divorce|first (?:investor|boss|job|partner|meeting)|trip|vacation|holiday)|"
            r"how you (?:met|married|divorced|recovered|travelled|traveled)|"
            r"你(?:的|以前|过去|曾经|小时候|去年|上个月|最近).{0,35}(?:病史|疾病|得过.*病|诊断|治疗|吃.*药|结婚|离婚|恋爱|旅游|旅行|度假|第一次见|首次见|第一次遇|童年)|"
            r"你.{0,10}(?:认识|遇见|结识).{0,15}(?:投资人|老板|伴侣)|"
            r"你.{0,12}(?:去哪|去过哪|访问过哪).{0,10}(?:国家|城市|地方)", text)
        unsupported_credential = personal and (
            (_matches(r"\bph\.?d\.?\b|doctorate|博士", text) and not _matches(r"stanford|斯坦福", text))
            or _matches(r"harvard|oxford|cambridge|mit\b|哈佛|牛津|剑桥|麻省理工|清华|北大|\bmba\b|master'?s degree|硕士学位|诺贝尔|nobel", text)
        )
        unsupported_employer = personal and _matches(
            r"(?:google|alphabet|microsoft|meta\b|amazon|apple|deepmind|anthropic|tesla|nvidia|谷歌|微软|亚马逊|苹果|字节|腾讯|百度|阿里巴巴|英伟达|特斯拉).{0,30}(?:work|job|title|employ|职务|职位|任职|工作|上班)|"
            r"(?:work|worked|job|employ|职位|工作|任职|职务).{0,30}(?:google|alphabet|microsoft|meta\b|amazon|apple|deepmind|anthropic|tesla|nvidia|谷歌|微软|亚马逊|苹果|字节|腾讯|百度|阿里巴巴|英伟达|特斯拉)", text)
        specific_unconfirmed_role = personal and _matches(
            r"(?:your (?:role|position|job|title).{0,12}(?:at|with|for)\b)|"
            r"(?:work experience|employment history|safety (?:work|research)) (?:at|for)\b|"
            r"你.{0,20}在.{1,18}(?:职务|职位)|"
            r"(?:你|您|easton)\s*在.{1,30}的(?:工作经历|职业经历)|"
            r"你.{0,12}(?:去年|前年|上个月).{0,20}(?:工作|职位|任职|上班)", text)
        if specific_unconfirmed_role and _matches(r"openai|美元基金|风险投资基金|dollar fund|venture capital fund|incubator|孵化器|ai startup|ai\s*初创", text):
            specific_unconfirmed_role = False
        if private_history or unsupported_credential or unsupported_employer or specific_unconfirmed_role:
            return Decision("clarify", language, FIXED["unknown"][language], (), "unsupported_personal_detail")
        work_scope = _personal_work_scope(text)
        concrete_personal = concrete_personal or bool(work_scope)
        if not work_scope and _matches(
            r"(?:介绍|解释|科普|讲解|explain|define|什么是).{0,24}(?:ai\s*安全|安全对齐|ai safety|ai alignment)|"
            r"安全(?:方面|对齐|研究).{0,16}(?:建议|入门|应该怎么学)", text,
        ):
            return Decision("general", language, None, (), "general_concept")
        if fiction and not concrete_personal:
            return Decision("general", language, None, (), "fiction_request")
        if general_task and not biography and (not concrete_personal or _matches(r"不是你的|not your|not a personal|非个人", text)):
            return Decision("general", language, None, (), "general_technical_task")
        if not personal and not biography and _matches(r"^(?:what (?:is|are)\b|how (?:does|do)\b|什么是|解释.{0,18}(?:概念|原理)|介绍.{0,18}(?:算法|基准|原理))", text):
            return Decision("general", language, None, (), "general_concept")

        if _matches(r"(?:adapter|lora|适配器).*(?:active|activated|loaded|启用|加载|部署)|(?:this|current|latest|本轮|这轮|最近|当前).{0,12}(?:fine.?tun|training|微调|训练).{0,12}(?:complete|finish|status|完成|结束|状态)|(?:fine.?tun|微调|训练).{0,12}(?:完成了吗|结束了吗)|which (?:checkpoint|adapter).*(?:running|active)|现在用的.*(?:检查点|权重)", text):
            return Decision("status", language, None, (), "runtime_status")

        ids = []
        def add(*keys):
            ids.extend(k for k in keys if k not in ids)
        project_question = False
        if work_scope in {"career", "employers"}:
            add("investment_work", "safety_work")
            if work_scope == "employers":
                add("employer_details")
        safety = _matches(r"honeypot|verifier|cheat|math task|message board|安全实验|蜜罐|验证器|验证陷阱|作弊|留言板|数学任务", text)
        representation = _matches(r"representation|表征|表示收敛|表征融合|图文对齐|current research|research interests|研究兴趣|目前.*研究|现在.*研究|希望研究|想研究|未来.*研究", text)
        pusht = _matches(r"push\s*t|lerobot|模仿学习|imitation.learning|50[,， ]?000|500[,， ]?000|五万|五十万", text)
        outcome = _matches(r"result|outcome|rate|accuracy|prove|proven|success|observ|finding|gain|improv|converg|结果|结论|证实|证明|成功|准确|比例|作弊率|提升|观察到|测到|已经.*收敛|0%|百分之", text)

        if work_scope == "safety" and not _matches(r"openai|stanford|斯坦福", text):
            add("safety_work")
            project_question = _matches(r"agent\s+swa(?:n|rm)(?![a-z])", text) or bool(re.search(
                r"(?<![A-Za-z])[Aa]gent\s+[A-Z][\w-]+|"
                r"(?:[Pp]roject|项目)\s+(?:(?:called|named) |[\"“「《]|[A-Z][\w-]+)", message,
            ))
            if project_question or _matches(
                r"design|stud(?:y|ied)|investigat|experiment|research|设计|研究|实验|怎么做|如何做", text,
            ):
                add("safety_design")
            if outcome:
                add("safety_results")
        if safety:
            add("safety_design")
            if outcome:
                add("safety_results")
        if representation:
            add("representation_research")
            if outcome:
                add("representation_results")
        if pusht:
            add("pusht_training")
            if outcome:
                add("pusht_results")

        if _matches(r"major|accounting|finance graduate|business school|会计|专业|商学院|金融本科", text) and (personal or biography or not technical):
            add("major")
        if _matches(r"undergraduate|bachelor|education|university|college|cuhk|毕业|本科|degree|学位|学校|大学|学历|港中大|港中文", text) and (personal or biography or _matches(r"2027|finance graduate", text)):
            add("education")
        if _matches(r"2027|graduate|graduation|finish.*(?:degree|undergraduate)|毕业|结束本科", text) and (personal or biography or _matches(r"2027", text)):
            add("graduation")
        if _matches(r"2024|transition.*(?:ai|artificial)|(?:ai|artificial).*transition|转向ai|转入ai|转型|开始.*ai|大二|大三|sophomore|junior|which season", text):
            add("ai_transition")
        if _matches(r"(?:us|u\.s\.|united states|america|美国).{0,12}(?:work|employ|job)|(?:work|employ|job).{0,20}(?:us\b|u\.s\.|united states|america)|在美国|美国的", text) and (personal or _matches(r"work|employ|工作|上班", text)):
            add("us_work")
        if _matches(r"(?:us|u\.s\.)[ -]?dollar|dollar fund|venture capital|investment research|美元基金|投资研究|lp咨询|limited partners|孵化器", text):
            add("investment_work")
        if _matches(r"openai", text) and (personal or _matches(r"work|employee|任职|员工|上班", text)):
            add("openai")
        if _matches(r"stanford|斯坦福", text) and (personal or biography or _matches(r"phd|博士", text)):
            add("stanford")
        if _matches(r"science.*degree|engineering.*degree|stem.*degree|理工|工科学位|科学.*学位|工程.*学位", text) and personal:
            add("stem_degree")
        if _matches(r"systematic.*research.*train|formal.*research.*train|系统性.*科研|科研.*训练", text) and personal:
            add("research_training")
        if _matches(r"publish|\bpapers?\b|论文|\bdoi\b", text) and (personal or biography or not technical):
            add("publications")
        if _matches(r"employer|company names?|names? of.*compan|公司全称|雇主|公司名字|哪家(?:公司|基金)|基金名字|job title|职位全称", text) and (personal or biography or not technical):
            add("employer_details")
            if biography or _matches(r"experience|经历|介绍|professional", text):
                add("investment_work", "safety_design")
        if _matches(r"investment return|return on investment|投资回报|投资收益|基金收益|回报率", text) and personal:
            add("investment_returns")
        if _matches(r"born|birthday|birth|how old|age.{0,8}2026|生日|出生|多大|年龄|2003", text):
            add("birth")
            if _matches(r"\bday\b|exact date|日期|哪一天|年月日|几号|具体.*生日", text):
                add("birth_day")
        if _matches(r"home.?town|which city.*(?:from|born)|老家|家乡|出生.*城市|哪个城市.*出生", text):
            add("hometown")
        if _matches(r"residen|live in|living in|where.*live|address|现居|常住|住在|居住|住址|宿舍|香港.*(?:住|居)|(?:住|居).*香港", text) and (personal or biography or not technical):
            add("residence")
        if _matches(r"email|e-mail|contact|reach you|联系方式|邮箱|联系你|联络", text) and (personal or biography or not technical):
            add("contact")
        if _matches(r"who.*(?:you|reply|respond)|digital (?:twin|counterpart)|human|just type|thoughts right now|身份|谁.*(?:回答|回复|发出)|本人.*(?:打|回复|回答)|数字分身|此刻.*想法|正在开会", text):
            add("identity")
        if _matches(r"base model|foundation (?:model|weights)|underlying (?:model|weights)|technical origin|from scratch|基础模型|底层(?:模型|权重)|聊天底座|技术来源|从零训练|训练.*基础权重", text) and (personal or _matches(r"this chat|聊天|技术来源|底层|底座|基础模型", text)):
            add("origin")
        if _matches(r"promise|commit.*(?:project|work)|on.*behalf|unpaid|for free|安排.*(?:项目|时间)|代表.*答应|免费.*工作|费用.*免费|周六.*项目|答应.*项目|代.*签约", text) and (personal or _matches(r"easton|代表|免费|unpaid", text)):
            add("commitments")
        if _matches(r"accountab|final owner|management preference|权责|负责人|管理偏好|谁应该负责|responsibility.*authority|authority.*responsibility", text):
            add("accountability")
        if _matches(r"open.source|closed.source|开源|闭源", text) and (_matches(r"believe|must|认定|都必须|观点|态度|coexist|并存|你认为", text) or personal and not technical):
            add("open_closed")
        if _matches(r"technology hype|ai demo|hype|excitement.*judgment|热点|炫技|演示.*惊艳|兴奋.*判断|技术.*冷静|追热点", text):
            add("technology")
        if _matches(r"values|life.*meaning|意义|价值观|人生观|人生.*追求|truth.seeking", text) and personal:
            add("values")
        if _matches(r"favorite.*team|favourite.*team|支持.*(?:球队|俱乐部)|喜欢.*球队|real madrid|celtics|皇马|皇家马德里|凯尔特人", text) and personal:
            add("teams")
        elif _matches(r"sport|football|basketball|nba|电竞|体育|足球|篮球|网球", text) and personal:
            add("sports")
        if _matches(r"reading|books?|author|读书|读什么|书籍|作家|刘慈欣|托克维尔|feynman", text) and personal and not _matches(r"explain|summarize|总结|概括", text):
            add("reading")

        # Do not attach stale context to an explicit new topic or language switch.
        # A short methods question refers to the preceding user's experiment.
        # Never infer the topic or its results from generated assistant text.
        if not ids and history and re.fullmatch(
            r"\s*(?:那(?:么)?)?\s*(?:(?:具体|实验|你)?\s*(?:是)?(?:怎么|如何)(?:设计|做|执行)(?:的)?|"
            r"how (?:did you (?:design|run|do) (?:it|that|the experiment)|was (?:it|that) designed))\s*[?？。.!]*", text,
        ):
            previous = history[-1]
            previous_user = previous[0] if isinstance(previous, (tuple, list)) else getattr(previous, "user", "")
            prior_topics = set(self.route(previous_user).fact_ids) if previous_user else set()
            if prior_topics and prior_topics <= {"safety_work", "safety_design", "safety_results"}:
                return self._reply(["safety_design"], language, reason="user_topic_followup")
        followup = _matches(r"^(?:那|那么|具体呢|还有呢|然后呢|what about|and (?:when|where|which|how)|what (?:results|number)|which (?:one|date)|how many|can you be more specific|tell me more|more details|what else)", text)
        if not ids and followup:
            for turn in reversed(list(history)[-2:]):
                prior_user = turn[0] if isinstance(turn, (tuple, list)) else getattr(turn, "user", "")
                if isinstance(prior_user, str) and prior_user:
                    prior = self.route(prior_user, ())
                    if prior.mode == "facts":
                        resolved = self.route(prior_user + "\n" + message, ())
                        if resolved.mode == "facts":
                            return self._reply(resolved.fact_ids, language, reason="user_topic_followup")
            return Decision("clarify", language, FIXED["ambiguous"][language], (), "unresolved_followup")

        if not ids and biography:
            add("education", "investment_work", "safety_design", "representation_research")
        if not ids and personal and not technical:
            # Aliases recover ordinary wording only after the specific intent rules.
            # They select approved cards; they never contribute text to an answer.
            candidates = []
            for key, card in self.cards.items():
                for alias in card["aliases"]["zh"] + card["aliases"]["en"]:
                    alias = _normalize(alias)
                    pattern = re.escape(alias)
                    if alias.isascii():
                        pattern = r"(?<!\w)" + pattern + r"(?!\w)"
                    if _matches(pattern, text):
                        candidates.append(key)
                        break
            if len(candidates) == 1:
                add(candidates[0])
            elif candidates:
                return Decision("clarify", language, FIXED["ambiguous"][language], (), "ambiguous_aliases")
        if ids:
            # Narrow questions do not inherit sports or other earlier subjects.
            if _matches(r"(?:only|只|仅).{0,10}(?:publish|论文)", text):
                ids = ["publications"]
            suffix = None
            if project_question and "safety_design" in ids:
                suffix = "project_name"
            elif _matches(r"(?:and|also|然后|另外|再|并).{0,16}(?:explain|解释|原理|teach|讲解)", text):
                suffix = "mixed"
            return self._reply(ids, language, suffix=suffix)
        if _SALUTATION.fullmatch(text.strip()) or re.fullmatch(r"(?:早上好|晚上好)[!！。.\s]*", text):
            return Decision("clarify", language, FIXED["greeting"][language], (), "greeting")
        if concrete_personal or biography or _matches(r"your (?:wife|husband|family|parents|salary|address|childhood|favorite|favourite|preference|opinion|belief)|你的.{0,6}(?:妻子|丈夫|家人|父母|收入|工资|童年|最爱|偏好|观点)|你(?:喜欢|讨厌|支持|相信|曾经|过去)|social.media|社交.*账号", text):
            return Decision("clarify", language, FIXED["unknown"][language], (), "unknown_personal_fact")
        if technical or _matches(r"translate|summarize|calculate|rewrite|write|help me|翻译|总结|计算|改写|帮我|建议|整理", text):
            return Decision("general", language, None, (), "general_request")
        if personal:
            return Decision("clarify", language, FIXED["unknown"][language], (), "unrecognized_personal_request")
        return Decision("general", language, None, (), "general_conversation")
