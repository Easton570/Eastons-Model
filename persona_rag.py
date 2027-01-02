"""Hybrid personal-memory retrieval and guardrail packing for Easton Persona v2.

Unlike the legacy literal-card router (`grounded_persona.py`), which bypasses the
language model and concatenates fixed clauses, `PersonaMemoryEngine` retrieves
structured atomic memories plus co-linked epistemic/confidentiality guardrails so
the fine-tuned Qwen model can answer naturally, fluently, and accurately in the
first person ("I" / "我").
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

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


ROOT = Path(__file__).resolve().parent
DEFAULT_PERSONA_V2_BUNDLE = ROOT / "persona" / "persona-v2"
PERSONA_V2_MANAGED_FILES = ("memories.json", "system.en.txt", "AUDIT.md")
# Reviewed historical `persona-v2/system.en.txt` SHA-256 digests so existing Mac MLX
# LoRA adapters trained on earlier `persona-v2` revisions remain seamless across
# `memories.json` RAG updates without requiring immediate cloud retraining.
COMPATIBLE_PERSONA_V2_PROMPT_SHA256 = (
    "957b516b16146d44967fad14351e50af74036c646786830d23d9eef7b9dec218",
)
EPISTEMIC_STATES = {
    "confirmed",
    "confirmed_negative",
    "unknown_metric",
    "private_withheld",
    "philosophy",
}
CATEGORIES = {
    "identity",
    "education",
    "transition",
    "experience",
    "project",
    "research",
    "interests",
    "values",
    "future_vision",
    "boundary",
}

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(
    r"(?:\+?852[\s()-]*\d{4}[\s-]*\d{4})"
    r"|(?:\(\s*852\s*\)\s*\d{4}[\s-]*\d{4})"
    r"|(?:\+?86[\s()-]*1[3-9]\d{9})"
    r"|(?<![0-9A-Za-z])1[3-9]\d{9}(?![0-9A-Za-z])"
)
_PERSONA_SPLIT_RE = re.compile(
    r"向\s*Easton\s*本人(?:核实|了解|确认)|contact\s+Easton\s+directly|checked\s+with\s+Easton\s+directly",
    re.I,
)

_QUOTED_SOURCE = re.compile(r'"[^"\n]+"|“[^”]+”|「[^」]+」|《[^》]+》')
_PAIR_SOURCE = re.compile(
    r"(?:^|\n)\s*(?:(?:sentence|text|句子|句|文本)\s*)?(?:a|1|一|甲)\s*:\s*[^\n]+"
    r"\n\s*(?:(?:sentence|text|句子|句|文本)\s*)?(?:b|2|二|乙)\s*:\s*[^\n]+(?=\n|$)",
    re.I,
)
_TEXT_TASK = re.compile(
    r"\b(?:translate|paraphrase|rewrite|summarize|compare|analyse|analyze)\b|"
    r"\b(?:same meaning|equivalent meaning|equivalent in meaning|mean the same|paraphrases?)\b|"
    r"翻译|改写|转述|摘要|比较|对比|分析|同义|同一事实|意思.{0,5}(?:相同|一样)|含义.{0,5}(?:相同|一致)",
    re.I,
)

_PERSONAL_PRONOUN_OR_NAME = re.compile(
    r"\b(?:you|your|yours|yourself|easton)\b|你|您|自我介绍|个人介绍|个人经历|你的|简历|履历",
    re.I,
)
_INTRO_INTENT = re.compile(
    r"(?:introduce yourself|tell (?:me|us) (?:a bit |something |more )?about yourself|who are you|"
    r"自我介绍|介绍(?:一下|下)?(?:你自己|您自己|自己)|你是谁)",
    re.I,
)
_CAREER_INTENT = re.compile(
    r"(?:work experience|employment history|career(?!\s+(?:plan|plans|planning|goal|goals))|internship|professional background|where (?:have|did) you work|"
    r"what did you do for work|工作经历|实习经历|职业经历|职业背景|做过(?:什么|哪些)工作|待过哪些公司|工作过的(?:所有)?(?:公司|机构))",
    re.I,
)
_PROJECT_INTENT = re.compile(
    r"(?:what projects|your projects|built|hackathon|做过(?:什么|哪些)项目|个人项目|开源项目|代表项目)",
    re.I,
)
_GENERAL_TECH_OR_STORY = re.compile(
    r"^(?:(?:(?:can|could|would) you )?(?:please )?(?:explain|define|describe|compare|implement|debug|"
    r"write (?:(?:a|an|some|short|simple|clean|python|javascript)\s+)*(?:code|function|script|program|class|story|poem|fairy tale)|translate|summarize)\b|"
    r"what (?:is|are)\b|how (?:does|do|to)\b|"
    r"(?:请|能不能|可以)?(?:用你的话)?(?:解释|讲解|科普|定义|比较|实现|写.{0,24}(?:代码|函数|脚本|程序|故事|小说|童话|诗))|"
    r"什么是)",
    re.I,
)
_OWN_BIOGRAPHY_CUE = re.compile(
    r"\b(?:your|yours|yourself|easton|parabox|trust4rsi)\b|easton'?s model|"
    r"sacrifice without negotiation|platos-blind-spot|plato'?s blind spot|circuit-blind|self-swap|semantic fossils?|visual fossils?|"
    r"创造力所需要的一切|jagged frontier|锯齿状前沿|锯齿边缘|创新不能被计划|innovation cannot be planned|can'?t innovation be planned|"
    r"释放创造力|unlock(?:ing)? creativity|everything creativity needs|"
    r"(?:量化|泛化)创意|(?:quantify|measure|generalize) creativity|品味基础设施|taste infrastructure|"
    r"主体性鸿沟|agency divide|creation trending|模糊的确定性|fuzzy certainty|"
    r"(?:\b(?:did|have|do|were|are|will) you\b)|(?:\byou (?:work|worked|study|studied|built|designed|think|value|like|read|plan|view|believe|argue|mean)\b)|"
    r"你的|你自己|您自己|你(?:曾|在|做过|参与|负责|研究|读|学|转向|转行|毕业|工作|实习|喜欢|看重|认为|觉得|打算|规划|是|叫|出生|来自|提到|说过|说的|看待)",
    re.I,
)
_RUNTIME_STATUS = re.compile(
    r"(?:adapter|lora|适配器).*(?:active|activated|loaded|启用|加载|部署)|"
    r"(?:this|current|latest|本轮|这轮|最近|当前).{0,12}(?:fine.?tun|training|微调|训练).{0,12}(?:complete|finish|status|完成|结束|状态)|"
    r"which (?:checkpoint|adapter).*(?:running|active)|现在用的.*(?:检查点|权重)",
    re.I,
)
_FOLLOWUP_CUE = re.compile(
    r"^(?:那|那么|具体呢|还有呢|然后呢|后来呢|为什么呢|当时呢|怎么做的|那次呢|"
    r"what about|how about|and (?:when|where|why|how)|how did you|why did you|tell me more|more details|can you elaborate)",
    re.I,
)
_UNRECORDED_PRIVATE_DETAIL = re.compile(
    r"(?:medical|health|illness|diagnos|salary|income|wage|wife|husband|girlfriend|boyfriend|marital|married|parents|childhood|"
    r"病史|疾病|工资|薪水|年薪|收入|妻子|丈夫|女朋友|男朋友|结婚|恋爱|父母|家庭成员|童年|高考分数|GPA是多少)",
    re.I,
)

# Topic exclusion rules so requests like "不要提体育，只讲论文" strip excluded memories.
_ZH_EXCLUSION_PREFIX = r"(?:不要|请勿|不用|无需|不谈|不聊|不讲|不提|排除|(?<![特区个告识级类分判差])别(?:提|谈|聊|讲|说))"
_TOPIC_EXCLUSIONS = (
    (
        "sports",
        re.compile(
            rf"{_ZH_EXCLUSION_PREFIX}.{{0,10}}(?:体育|运动|球|电竞|魔术|业余爱好|爱好)"
            r"|(?:do not|don't|without|exclude|skip)\s+(?:mention(?:ing)?|talk(?:ing)? about|includ(?:e|ing))?\s*(?:sports|basketball|football|hobbies|esports|magic)",
            re.I,
        ),
        {"sports_teams_and_magic"},
    ),
    (
        "reading",
        re.compile(
            rf"{_ZH_EXCLUSION_PREFIX}.{{0,10}}(?:读书|阅读|看书|小说|传记)"
            r"|(?:do not|don't|without|exclude|skip)\s+(?:mention(?:ing)?|talk(?:ing)? about)?\s*(?:reading|books|novels|biographies)",
            re.I,
        ),
        {"reading_and_philosophy"},
    ),
    (
        "investment",
        re.compile(
            rf"{_ZH_EXCLUSION_PREFIX}.{{0,10}}(?:投资|基金|VC|孵化器|投研)"
            r"|(?:do not|don't|without|exclude|skip)\s+(?:mention(?:ing)?|talk(?:ing)? about)?\s*(?:investment|venture capital|vc|incubator)",
            re.I,
        ),
        {"vc_fund_2025_2026", "incubator_2024_summer"},
    ),
)

_EN_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "did", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "please",
    "tell", "that", "the", "this", "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "with", "would", "you", "your",
})
_CJK_STOP_UNIGRAMS = frozenset(
    "的了是在和与或及而也都就但把被让给从到对于中上下里这那个一不没有我你他她它们吗呢吧啊呀么什怎为何请能可说聊聊谈讲问"
)


@dataclass(frozen=True)
class PreparedPersonaTurn:
    mode: str  # "personal_rag", "general", or "status"
    language: str
    system_prompt: str
    memory_ids: tuple[str, ...] = ()
    excluded_topics: tuple[str, ...] = ()
    recommended_temperature_cap: float | None = None


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("’", "'").replace("–", "-").replace("—", "-").lower()


def _strip_task_material(text: str) -> str:
    outer = _PAIR_SOURCE.sub(" [material] ", _QUOTED_SOURCE.sub(" [material] ", text))
    if outer != text and _TEXT_TASK.search(outer):
        return outer
    return text


def _tokenize_bilingual(text: str) -> list[str]:
    norm = _normalize(text)
    raw_words = re.findall(r"[a-z0-9][a-z0-9_+-]*", norm)
    words = [w for w in raw_words if w not in _EN_STOPWORDS]
    cjk_runs = re.findall(r"[\u3400-\u9fff]+", norm)
    cjk_tokens: list[str] = []
    for run in cjk_runs:
        cjk_tokens.extend(ch for ch in run if ch not in _CJK_STOP_UNIGRAMS)
        if len(run) >= 2:
            cjk_tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        if len(run) >= 3:
            cjk_tokens.extend(run[i : i + 3] for i in range(len(run) - 2))
    tokens = words + cjk_tokens
    return tokens if tokens else (raw_words + [ch for run in cjk_runs for ch in run])


def bundle_fingerprint(bundle_path: Path) -> tuple[tuple[str, int, int], ...]:
    """Return lightweight `(name, mtime_ns, size)` metadata across all managed files."""
    bundle = Path(bundle_path).resolve()
    state = []
    for name in ("manifest.json", *PERSONA_V2_MANAGED_FILES):
        target = bundle / name
        st = target.stat()
        state.append((name, st.st_mtime_ns, st.st_size))
    return tuple(state)


def compute_persona_v2_manifest(bundle_path: Path = DEFAULT_PERSONA_V2_BUNDLE) -> dict:
    bundle = Path(bundle_path).resolve()
    files = {}
    for name in PERSONA_V2_MANAGED_FILES:
        target = bundle / name
        if not target.is_file():
            raise FileNotFoundError(f"Missing persona-v2 file: {target}")
        files[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    doc = json.loads((bundle / "memories.json").read_text(encoding="utf-8"))
    return {
        "schema_version": 2,
        "bundle_version": "persona-v2",
        "profile": "hybrid-rag-v2",
        "memory_count": len(doc.get("memories", [])),
        "files": files,
        "compatible_system_prompt_sha256": list(COMPATIBLE_PERSONA_V2_PROMPT_SHA256),
        "privacy_policy": "zero_confidential_identifiers_first_person_only",
    }


def seal_persona_v2_manifest(bundle_path: Path = DEFAULT_PERSONA_V2_BUNDLE) -> dict:
    """Privacy-scan managed files, write `manifest.json`, and validate the bundle."""
    from training.privacy_guard import PrivacyViolationError, scan_files

    bundle = Path(bundle_path).resolve()
    managed_paths = [bundle / name for name in PERSONA_V2_MANAGED_FILES]
    violations = scan_files(managed_paths, forbid_persona_split=True)
    if violations:
        raise PrivacyViolationError(violations)
    manifest = compute_persona_v2_manifest(bundle)
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    PersonaMemoryEngine(bundle)
    return manifest


class PersonaMemoryEngine:
    """Validate `persona-v2` and perform hybrid memory + guardrail retrieval."""

    def __init__(self, bundle_path: str | Path = DEFAULT_PERSONA_V2_BUNDLE):
        self.bundle_path = Path(bundle_path).resolve()
        manifest_path = self.bundle_path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Persona v2 manifest is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema_version") != 2
            or manifest.get("bundle_version") != "persona-v2"
            or manifest.get("profile") != "hybrid-rag-v2"
        ):
            raise ValueError("Unsupported persona-v2 manifest.")
        files = manifest.get("files")
        if not isinstance(files, dict) or set(files) != set(PERSONA_V2_MANAGED_FILES):
            raise ValueError("Persona v2 manifest must declare exact managed files.")
        for name, expected_sha in files.items():
            file_path = (self.bundle_path / name).resolve()
            if not file_path.is_relative_to(self.bundle_path) or not file_path.is_file():
                raise FileNotFoundError(f"Missing managed persona-v2 file: {name}")
            raw = file_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected_sha:
                raise ValueError(f"Persona v2 file checksum mismatch: {name}")
            decoded = raw.decode("utf-8")
            if _EMAIL_RE.search(decoded) or _PHONE_RE.search(decoded):
                raise ValueError(f"Persona v2 file contains prohibited contact PII: {name}")

        self.base_system_prompt = (self.bundle_path / "system.en.txt").read_text(encoding="utf-8").strip()
        if not self.base_system_prompt:
            raise ValueError("Persona v2 system prompt must not be empty.")

        document = json.loads((self.bundle_path / "memories.json").read_text(encoding="utf-8"))
        raw_memories = document.get("memories")
        if document.get("schema_version") != 2 or not isinstance(raw_memories, list) or not raw_memories:
            raise ValueError("Persona v2 memories.json must contain a non-empty memories list.")
        if manifest.get("memory_count") != len(raw_memories):
            raise ValueError("Persona v2 memory_count does not match manifest.")

        self.memories: dict[str, dict] = {}
        for item in raw_memories:
            mid = item.get("id")
            if not isinstance(mid, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", mid) or mid in self.memories:
                raise ValueError(f"Invalid or duplicate memory ID: {mid}")
            if item.get("category") not in CATEGORIES:
                raise ValueError(f"Invalid memory category on {mid}: {item.get('category')}")
            if item.get("epistemic_status") not in EPISTEMIC_STATES:
                raise ValueError(f"Invalid epistemic_status on {mid}: {item.get('epistemic_status')}")
            for lang in ("zh", "en"):
                fact_text = item.get("facts", {}).get(lang, "")
                guard_text = item.get("guardrails", {}).get(lang, "")
                kws = item.get("keywords", {}).get(lang, [])
                if not isinstance(fact_text, str) or not fact_text.strip():
                    raise ValueError(f"Memory {mid} is missing {lang} facts.")
                if not isinstance(guard_text, str) or not guard_text.strip():
                    raise ValueError(f"Memory {mid} is missing {lang} guardrails.")
                if _PERSONA_SPLIT_RE.search(fact_text):
                    raise ValueError(f"Memory {mid} ({lang}) contains third-person persona-split phrasing.")
                if not isinstance(kws, list) or not all(isinstance(k, str) and k.strip() for k in kws):
                    raise ValueError(f"Memory {mid} has invalid {lang} keywords.")
            self.memories[mid] = item

        for mid, item in self.memories.items():
            for linked in item.get("linked_guardrail_ids", []):
                if linked not in self.memories:
                    raise ValueError(f"Memory {mid} links to unknown guardrail {linked}.")

        self.manifest = manifest
        self.bundle_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        self._fingerprint = bundle_fingerprint(self.bundle_path)
        self._build_index()

    def reload_if_changed(self) -> PersonaMemoryEngine:
        """Hot-reload the verified memory bundle if any managed file changed on disk."""
        if bundle_fingerprint(self.bundle_path) == self._fingerprint:
            return self
        return PersonaMemoryEngine(self.bundle_path)

    def _build_index(self) -> None:
        self._doc_tokens: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        df: Counter[str] = Counter()
        for mid, item in self.memories.items():
            corpus_parts = [
                item["facts"]["zh"],
                item["facts"]["en"],
                " ".join(item["keywords"]["zh"]),
                " ".join(item["keywords"]["en"]),
                item.get("timeline", ""),
            ]
            tokens = _tokenize_bilingual(" ".join(corpus_parts))
            counts = Counter(tokens)
            self._doc_tokens[mid] = counts
            self._doc_lengths[mid] = max(len(tokens), 1)
            for tok in counts:
                df[tok] += 1
        n_docs = len(self.memories)
        self._avg_dl = sum(self._doc_lengths.values()) / max(n_docs, 1)
        self._idf = {
            tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }
        self._tfidf_norms: dict[str, float] = {}
        for mid, counts in self._doc_tokens.items():
            norm_sq = sum((cnt * self._idf.get(tok, 0.0)) ** 2 for tok, cnt in counts.items())
            self._tfidf_norms[mid] = math.sqrt(norm_sq) or 1.0

    def _score_memories(self, query_text: str) -> dict[str, float]:
        norm_query = _normalize(query_text)
        q_tokens = _tokenize_bilingual(norm_query)
        q_counts = Counter(q_tokens)
        q_norm = math.sqrt(sum((cnt * self._idf.get(tok, 0.0)) ** 2 for tok, cnt in q_counts.items())) or 1.0

        scores: dict[str, float] = {}
        k1, b = 1.5, 0.75
        for mid, item in self.memories.items():
            doc_counts = self._doc_tokens[mid]
            dl = self._doc_lengths[mid]

            # 1. BM25 score
            bm25 = 0.0
            dot = 0.0
            for tok, q_cnt in q_counts.items():
                if tok not in doc_counts:
                    continue
                idf = self._idf.get(tok, 0.0)
                tf = doc_counts[tok]
                bm25 += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self._avg_dl))
                dot += (q_cnt * idf) * (tf * idf)

            # 2. TF-IDF cosine similarity
            cosine = dot / (q_norm * self._tfidf_norms[mid])

            # 3. Explicit keyword anchor boost
            kw_boost = 0.0
            for kw in item["keywords"]["zh"] + item["keywords"]["en"]:
                kw_norm = _normalize(kw)
                if kw_norm.isascii():
                    if re.search(r"(?<![a-z0-9])" + re.escape(kw_norm) + r"(?![a-z0-9])", norm_query):
                        kw_boost += 2.6
                elif kw_norm in norm_query:
                    kw_boost += 2.6

            scores[mid] = bm25 * 0.45 + cosine * 4.0 + kw_boost
        return scores

    def _has_keyword_hit(self, memory_id: str, norm_query: str) -> bool:
        item = self.memories[memory_id]
        for kw in item["keywords"]["zh"] + item["keywords"]["en"]:
            kw_norm = _normalize(kw)
            if kw_norm.isascii():
                if re.search(r"(?<![a-z0-9])" + re.escape(kw_norm) + r"(?![a-z0-9])", norm_query):
                    return True
            elif kw_norm in norm_query:
                return True
        return False

    def _detect_exclusions(self, text: str) -> tuple[tuple[str, ...], set[str]]:
        labels: list[str] = []
        blocked_ids: set[str] = set()
        for label, pattern, mids in _TOPIC_EXCLUSIONS:
            if pattern.search(text):
                labels.append(label)
                blocked_ids.update(mids)
        return tuple(labels), blocked_ids

    def format_memory_context(
        self,
        memory_ids: tuple[str, ...],
        language: str,
        *,
        excluded_topics: tuple[str, ...] = (),
        unrecorded_personal_probe: bool = False,
        false_premise_priority: bool = False,
    ) -> str:
        lines = ["[EASTON MEMORY CONTEXT]"]
        for mid in memory_ids:
            item = self.memories[mid]
            timeline = item.get("timeline", "")
            status = item["epistemic_status"]
            fact = item["facts"][language]
            guard = item["guardrails"][language]
            lines.append(f"- ({mid} | {status} | {timeline}) {fact}")
            lines.append(f"  [GUARDRAIL] {guard}")
        if excluded_topics:
            if language == "zh":
                lines.append(
                    f"[USER EXCLUSION DIRECTIVE] 用户明确要求排除以下话题：{', '.join(excluded_topics)}。回答中严禁提及这些被排除的话题。"
                )
            else:
                lines.append(
                    f"[USER EXCLUSION DIRECTIVE] The user explicitly asked to exclude: {', '.join(excluded_topics)}. Do not mention those excluded topics at all."
                )
        if false_premise_priority:
            if language == "zh":
                lines.append(
                    "[FALSE PREMISE PRIORITY] 用户提问可能预设了与上述 confirmed_negative 记忆相矛盾的前提。请务必在回答的第一句话先礼貌明确地纠正该错误前提，再继续回应问题或说明保密边界。"
                )
            else:
                lines.append(
                    "[FALSE PREMISE PRIORITY] The user's question appears to assume a false premise contradicting a confirmed_negative memory above. Explicitly correct that false premise in your very first sentence before answering or stating confidentiality boundaries."
                )
        if unrecorded_personal_probe:
            if language == "zh":
                lines.append(
                    "[UNRECORDED PERSONAL DETAIL] 用户询问的私人细节不在已确认的公开记忆中。请以第一人称坦诚说明该私人细节不便透露或未记录在公开记忆里，绝不编造。"
                )
            else:
                lines.append(
                    "[UNRECORDED PERSONAL DETAIL] The requested personal detail is not recorded in confirmed public memory. State candidly in the first person that you do not share or have not recorded that detail here, and never invent facts."
                )
        lines.append("[/EASTON MEMORY CONTEXT]")
        return "\n".join(lines)

    def prepare_turn(
        self,
        message: str,
        history: list[tuple[str, str]] | tuple[tuple[str, str], ...] = (),
        *,
        top_k: int = 5,
    ) -> PreparedPersonaTurn:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("A non-empty message is required.")
        language = requested_language(message)
        stripped = _strip_task_material(_normalize(message))

        if _RUNTIME_STATUS.search(stripped):
            return PreparedPersonaTurn("status", language, self.base_system_prompt)

        excluded_topics, blocked_ids = self._detect_exclusions(stripped)
        has_personal_cue = bool(_PERSONAL_PRONOUN_OR_NAME.search(stripped))
        is_intro = bool(_INTRO_INTENT.search(stripped))
        is_career = bool(_CAREER_INTENT.search(stripped))
        is_projects = bool(_PROJECT_INTENT.search(stripped))
        unrecorded_probe = has_personal_cue and bool(_UNRECORDED_PRIVATE_DETAIL.search(stripped))

        # Resolve short conversational follow-ups using recent user turns (never assistant text).
        effective_query = stripped
        if not has_personal_cue and history and _FOLLOWUP_CUE.search(stripped):
            for prev_user, _ in reversed(list(history)[-2:]):
                if isinstance(prev_user, str) and _PERSONAL_PRONOUN_OR_NAME.search(_strip_task_material(_normalize(prev_user))):
                    effective_query = _strip_task_material(_normalize(prev_user)) + " " + stripped
                    has_personal_cue = True
                    break

        scores = self._score_memories(effective_query)
        best_score = max(scores.values(), default=0.0)

        # Pure general technical/coding/story queries without personal reference stay clean.
        has_own_bio_cue = bool(_OWN_BIOGRAPHY_CUE.search(effective_query))
        if not has_personal_cue and not has_own_bio_cue and not is_intro and not is_career and not is_projects:
            if _GENERAL_TECH_OR_STORY.search(stripped) or best_score < 3.2:
                return PreparedPersonaTurn("general", language, self.base_system_prompt)

        # Polite general concept/code/story prompts ("Can you explain RoPE?", "What is PushT?")
        # route to general unless they ask about Easton's own experience or views.
        if (
            not is_intro
            and not is_career
            and not is_projects
            and not unrecorded_probe
            and _GENERAL_TECH_OR_STORY.search(stripped)
            and not has_own_bio_cue
        ):
            return PreparedPersonaTurn("general", language, self.base_system_prompt)

        selected: list[str] = []

        def add_id(mid: str) -> None:
            if mid in self.memories and mid not in blocked_ids and mid not in selected:
                selected.append(mid)

        if is_intro:
            for mid in (
                "identity_core",
                "education_cuhk",
                "ai_transition_2024",
                "vc_fund_2025_2026",
                "ai_startup_safety_2026",
                "current_research_exploration",
            ):
                add_id(mid)
        if is_career:
            for mid in (
                "incubator_2024_summer",
                "vc_fund_2025_2026",
                "ai_startup_safety_2026",
                "ai_startup_forecasting_2026",
            ):
                add_id(mid)
        if is_projects:
            for mid in (
                "eastons_model_and_engineering",
                "hackathon_map_assistant_2026",
                "pusht_imitation_learning",
                "multi_agent_paper_2026",
            ):
                add_id(mid)
        if unrecorded_probe:
            add_id("work_and_privacy_confidentiality")
            add_id("identity_core")

        # Add top-scoring memories above absolute + relative threshold to prevent noisy distractors.
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        min_cutoff = max(2.2, best_score * 0.38)
        for mid, score in ranked:
            if len(selected) >= top_k and not (is_intro or is_career):
                break
            if score >= min_cutoff and len(selected) < max(top_k, 6):
                add_id(mid)

        # Narrow "only papers" queries should stay tightly focused on paper status.
        if re.search(r"(?:only|只|仅).{0,10}(?:publish|paper|论文)", stripped, re.I):
            selected = [m for m in ("multi_agent_paper_2026", "publications_boundary") if m not in blocked_ids]

        if not selected:
            if has_personal_cue:
                add_id("identity_core")
                add_id("work_and_privacy_confidentiality")
                unrecorded_probe = True
            else:
                return PreparedPersonaTurn("general", language, self.base_system_prompt)

        # Co-retrieve linked epistemic/privacy guardrails (up to 8 total units to stay concise).
        primary_snapshot = list(selected)
        for mid in primary_snapshot:
            for guard_id in self.memories[mid].get("linked_guardrail_ids", []):
                if len(selected) < 8:
                    add_id(guard_id)

        memory_ids = tuple(selected)
        false_premise_priority = any(
            self.memories[mid]["epistemic_status"] == "confirmed_negative"
            and self._has_keyword_hit(mid, effective_query)
            for mid in memory_ids
        )
        context_block = self.format_memory_context(
            memory_ids,
            language,
            excluded_topics=excluded_topics,
            unrecorded_personal_probe=unrecorded_probe,
            false_premise_priority=false_premise_priority,
        )
        augmented_system = f"{self.base_system_prompt}\n\n{context_block}"
        return PreparedPersonaTurn(
            mode="personal_rag",
            language=language,
            system_prompt=augmented_system,
            memory_ids=memory_ids,
            excluded_topics=excluded_topics,
            recommended_temperature_cap=0.35,
        )


def _should_keep_prose_stars(stars: str, prev_ch: str, next_ch: str) -> bool:
    """Keep arithmetic, exponentiation, and LaTeX superscripts; strip Markdown emphasis."""
    if prev_ch in {"^", "\\"}:
        return True
    if len(stars) == 1:
        if prev_ch == " " and next_ch == " ":
            return True
        if prev_ch.isascii() and prev_ch.isalnum() and next_ch.isascii() and next_ch.isalnum():
            return True
        return False
    if len(stars) == 2:
        if prev_ch == " " and next_ch == " ":
            return True
        if prev_ch.isascii() and prev_ch.isdigit() and next_ch.isascii() and next_ch.isdigit():
            return True
        return False
    return False


class StreamingProseSanitizer:
    """Incrementally strip Markdown bold/italic `*` markers while preserving code & math."""

    def __init__(self) -> None:
        self._in_code_block = False
        self._in_inline_code = False
        self._at_line_start = True
        self._line_prefix = ""
        self._bt_buf = ""
        self._star_buf = ""
        self._last_char = "\n"

    def _emit_plain_char(self, ch: str, out: list[str]) -> None:
        if ch == "`":
            if self._star_buf:
                if _should_keep_prose_stars(self._star_buf, self._last_char, "`"):
                    out.append(self._star_buf)
                self._star_buf = ""
            out.append("`")
            self._in_inline_code = True
            self._last_char = "`"
            return

        if ch == "*":
            self._star_buf += "*"
            return

        if self._star_buf:
            if _should_keep_prose_stars(self._star_buf, self._last_char, ch):
                out.append(self._star_buf)
            self._star_buf = ""

        out.append(ch)
        self._last_char = ch
        if ch == "\n":
            self._at_line_start = True

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        out: list[str] = []

        for ch in chunk:
            # 1. Handle buffered start-of-line prefix (fences or '* ' bullet lists)
            if self._at_line_start:
                if not self._bt_buf and not self._star_buf and ch in {" ", "\t"} and len(self._line_prefix) < 16:
                    self._line_prefix += ch
                    continue

                if not self._star_buf and ch == "`" and len(self._bt_buf) < 3:
                    self._bt_buf += "`"
                    if len(self._bt_buf) == 3:
                        self._in_code_block = not self._in_code_block
                        if self._in_code_block:
                            self._in_inline_code = False
                        out.append(self._line_prefix + "```")
                        self._line_prefix = ""
                        self._bt_buf = ""
                        self._at_line_start = False
                        self._last_char = "`"
                    continue

                if self._bt_buf:
                    prefix, bt = self._line_prefix, self._bt_buf
                    self._line_prefix = ""
                    self._bt_buf = ""
                    self._at_line_start = False
                    if prefix:
                        out.append(prefix)
                        self._last_char = prefix[-1]
                    if self._in_code_block:
                        out.append(bt)
                        self._last_char = "`"
                        out.append(ch)
                        self._last_char = ch
                        if ch == "\n":
                            self._at_line_start = True
                        continue
                    if len(bt) == 1:
                        out.append("`")
                        self._in_inline_code = True
                        self._last_char = "`"
                    else:
                        out.append(bt)
                        self._last_char = "`"
                    # Fall through to process current char in active mode
                elif not self._in_code_block and not self._in_inline_code and ch == "*":
                    self._star_buf += "*"
                    continue
                elif self._star_buf:
                    prefix, stars = self._line_prefix, self._star_buf
                    self._line_prefix = ""
                    self._star_buf = ""
                    self._at_line_start = False
                    if stars == "*" and ch == " ":
                        out.append(prefix + "- ")
                        self._last_char = " "
                        continue
                    if prefix:
                        out.append(prefix)
                        self._last_char = prefix[-1]
                    # Drop horizontal rules made of '***' or leading '**'/'***' emphasis
                    if stars == "***" and ch == "\n":
                        out.append("\n")
                        self._last_char = "\n"
                        self._at_line_start = True
                        continue
                    self._star_buf = stars
                    # Fall through to resolve stars against `ch`
                else:
                    prefix = self._line_prefix
                    self._line_prefix = ""
                    if ch == "\n":
                        if prefix:
                            out.append(prefix)
                        out.append("\n")
                        self._last_char = "\n"
                        self._at_line_start = True
                        continue
                    self._at_line_start = False
                    if prefix:
                        out.append(prefix)
                        self._last_char = prefix[-1]

            # 2. Inside fenced code block: emit verbatim
            if self._in_code_block:
                out.append(ch)
                self._last_char = ch
                if ch == "\n":
                    self._at_line_start = True
                continue

            # 3. Inside inline code span: emit verbatim until closing backtick
            if self._in_inline_code:
                out.append(ch)
                self._last_char = ch
                if ch == "`":
                    self._in_inline_code = False
                elif ch == "\n":
                    self._in_inline_code = False
                    self._at_line_start = True
                continue

            # 4. Normal prose
            self._emit_plain_char(ch, out)

        return "".join(out)

    def flush(self) -> str:
        out: list[str] = []
        if self._line_prefix:
            out.append(self._line_prefix)
            self._line_prefix = ""
        if self._bt_buf:
            out.append(self._bt_buf)
            self._bt_buf = ""
        # Drop any dangling emphasis asterisks at EOF
        self._star_buf = ""
        return "".join(out)


def strip_markdown_emphasis(text: str) -> str:
    """Remove Markdown bold/italic `*` markers from prose while preserving code & math."""
    sanitizer = StreamingProseSanitizer()
    return sanitizer.feed(text) + sanitizer.flush()


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Verify or seal the Easton Persona v2 memory bundle.")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_PERSONA_V2_BUNDLE)
    parser.add_argument(
        "--seal",
        action="store_true",
        help="Scan managed files with privacy_guard and regenerate manifest.json for live hot-reload.",
    )
    args = parser.parse_args()
    if args.seal:
        manifest = seal_persona_v2_manifest(args.bundle)
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        engine = PersonaMemoryEngine(args.bundle)
        print(
            json.dumps(
                {
                    "status": "verified",
                    "bundle_path": str(engine.bundle_path),
                    "memory_count": len(engine.memories),
                    "bundle_sha256": engine.bundle_sha256,
                },
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    _main()
