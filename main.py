import re
import argparse
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import json

import pandas as pd
from docx import Document

# -----------------------------
# Optional dependencies
# -----------------------------
def _try_import_bertscore():
    try:
        from bert_score import score as bert_score
        return bert_score
    except Exception:
        return None

def _try_import_sklearn():
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        return TfidfVectorizer, cosine_similarity
    except Exception:
        return None, None

def _try_import_pymupdf():
    try:
        import fitz  # PyMuPDF
        return fitz
    except Exception:
        return None

def _try_import_requests():
    try:
        import requests
        return requests
    except Exception:
        return None

def _try_import_rouge():
    try:
        from rouge_score import rouge_scorer
        return rouge_scorer
    except Exception:
        return None

def _try_import_bleu():
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        return sentence_bleu, SmoothingFunction
    except Exception:
        return None, None

def _try_import_meteor():
    try:
        from nltk.translate.meteor_score import meteor_score
        return meteor_score
    except Exception:
        return None

def _try_import_sentence_transformers():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer
    except Exception:
        return None

def _try_import_textstat():
    try:
        import textstat
        return textstat
    except Exception:
        return None

def _try_import_vader():
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer
    except Exception:
        return None

def _try_import_nltk_data():
    try:
        import nltk
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab', quiet=True)
        try:
            nltk.data.find('wordnet')
        except LookupError:
            nltk.download('wordnet', quiet=True)
        return True
    except Exception:
        return False


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class Turn:
    speaker: str          # "Kid" or "Avatar"
    text: str
    timestamp: Optional[str] = None

@dataclass
class ConversationBlock:
    testing_id: str       # e.g. "TESTING 1"
    issue: str            # e.g. "Bullying at school"
    role: str             # "ABA Therapist" / "School Social Worker" / "Speech Pathologist"
    turns: List[Turn] = field(default_factory=list)

# -----------------------------
# Parsing DOCX
# -----------------------------
TESTING_RE = re.compile(r"^\s*TESTING\s*(\d+)\s*(?:[-–]|issue)\s*(.*)$", re.IGNORECASE)
ROLE_RE = re.compile(r"^\s*(ABA Therapist|School\s+social\s+worker|School\s+Social\s+Worker|Speech\s+Pathologist)\s*:?\s*$", re.IGNORECASE)
SPEAKER_RE = re.compile(r"^\s*(Avatar|Kid)\s*(\d{2}:\d{2})?\s*$", re.IGNORECASE)

def normalize_issue(issue: str) -> str:
    """
    Normalize issue names to standard format.
    Maps various issue descriptions to standard names.
    """
    issue_lower = issue.strip().lower()

    # Remove common prefixes (en dash / hyphen)
    issue_lower = re.sub(r'^[–\-]\s*', '', issue_lower)

    # Map to standard issue names
    if "bullying" in issue_lower and "school" in issue_lower:
        return "Bullying at school"
    if "social" in issue_lower and ("barrier" in issue_lower or "inappropriate" in issue_lower):
        return "Social barriers"
    if "restricted" in issue_lower and "repetitive" in issue_lower:
        return "Restricted repetitive behaviors"
    if "repetitive" in issue_lower and "behavior" in issue_lower:
        return "Restricted repetitive behaviors"

    # Return cleaned version if no match
    return issue.strip().lstrip('–- ').strip()

def parse_testing_docx(docx_path: str) -> List[ConversationBlock]:
    doc = Document(docx_path)
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    blocks: List[ConversationBlock] = []
    current_test_id = None
    current_issue = ""
    current_role = None
    current_turn_speaker = None
    current_turn_time = None
    current_turn_buf: List[str] = []
    current_turns: List[Turn] = []

    def flush_turn():
        nonlocal current_turn_buf, current_turns, current_turn_speaker, current_turn_time
        if current_turn_speaker and current_turn_buf:
            text = " ".join(current_turn_buf).strip()
            if text:
                current_turns.append(Turn(speaker=current_turn_speaker, text=text, timestamp=current_turn_time))
        current_turn_buf = []
        current_turn_speaker = None
        current_turn_time = None

    def flush_role_block():
        nonlocal current_turns, current_role, current_test_id, current_issue
        if current_test_id and current_role and current_turns:
            blocks.append(ConversationBlock(
                testing_id=current_test_id,
                issue=current_issue,
                role=normalize_role(current_role),
                turns=current_turns
            ))
        current_turns = []

    def normalize_role(r: str) -> str:
        r = r.strip().lower()
        if "aba" in r:
            return "ABA Therapist"
        if "social" in r:
            return "School Social Worker"
        if "speech" in r:
            return "Speech Pathologist"
        return r

    for line in paras:
        m_test = TESTING_RE.match(line)
        if m_test:
            # New testing section
            flush_turn()
            flush_role_block()
            current_test_id = f"TESTING {m_test.group(1)}"
            current_issue = normalize_issue(m_test.group(2).strip() or "")
            current_role = None
            continue

        m_role = ROLE_RE.match(line)
        if m_role:
            # New role section
            flush_turn()
            flush_role_block()
            current_role = m_role.group(1)
            continue

        m_sp = SPEAKER_RE.match(line)
        if m_sp:
            # New speaker turn
            flush_turn()
            current_turn_speaker = "Avatar" if m_sp.group(1).lower() == "avatar" else "Kid"
            current_turn_time = m_sp.group(2)
            continue

        # Otherwise, treat as content line belonging to current speaker
        if current_turn_speaker:
            current_turn_buf.append(line)

    # final flush
    flush_turn()
    flush_role_block()
    return blocks


# -----------------------------
# Article input (PDF path or URL)
# -----------------------------
def load_article_text(article_input: str) -> str:
    p = Path(article_input)
    if p.exists() and p.suffix.lower() == ".pdf":
        return extract_pdf_text(str(p))

    # Otherwise treat as URL
    req = _try_import_requests()
    if req is None:
        raise RuntimeError("requests not installed. Install with: pip install requests")
    resp = req.get(article_input, timeout=30)
    resp.raise_for_status()
    out_path = Path("downloaded_article.pdf")
    out_path.write_bytes(resp.content)
    return extract_pdf_text(str(out_path))

def extract_pdf_text(pdf_path: str) -> str:
    fitz = _try_import_pymupdf()
    if fitz is None:
        raise RuntimeError("PyMuPDF not installed. Install with: pip install pymupdf")
    doc = fitz.open(pdf_path)
    text = []
    for page in doc:
        text.append(page.get_text("text"))
    return "\n".join(text)

def load_multiple_pdfs(pdf_paths: List[str]) -> str:
    """
    Load and combine text from multiple PDF files.
    """
    texts = []
    for pdf_path in pdf_paths:
        try:
            text = extract_pdf_text(pdf_path)
            texts.append(text)
        except Exception as e:
            print(f"Warning: Could not load {pdf_path}: {e}")
    return "\n\n---\n\n".join(texts)  # Separate with delimiter

def find_pdfs_in_directory(directory: str) -> List[str]:
    """
    Find all PDF files in a directory (non-recursive).
    """
    dir_path = Path(directory)
    if not dir_path.exists():
        return []
    pdf_files = sorted(dir_path.glob("*.pdf"))
    return [str(p) for p in pdf_files]

def load_articles_from_research_data(research_data_dir: str = "research data") -> Dict[str, str]:
    """
    Automatically load articles from the research data folder structure.
    
    Expected structure:
    research data/
      ABA/
        *.pdf
      Social worker/
        *.pdf
      Speech pathologist/
        *.pdf
    
    Returns dict mapping role names to combined article text.
    """
    base_path = Path(research_data_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Research data directory not found: {research_data_dir}")
    
    # Map folder names to role names
    folder_to_role = {
        "ABA": "ABA Therapist",
        "Social worker": "School Social Worker",
        "Speech pathologist": "Speech Pathologist",
        "Social Worker": "School Social Worker",  # Alternative capitalization
        "Speech Pathologist": "Speech Pathologist"  # Alternative capitalization
    }
    
    articles = {}
    
    for folder_name, role_name in folder_to_role.items():
        folder_path = base_path / folder_name
        if folder_path.exists() and folder_path.is_dir():
            pdf_files = find_pdfs_in_directory(str(folder_path))
            if pdf_files:
                print(f"Found {len(pdf_files)} PDF(s) for {role_name} in {folder_name}/")
                combined_text = load_multiple_pdfs(pdf_files)
                articles[role_name] = combined_text
                print(f"  Loaded: {', '.join([Path(f).name for f in pdf_files])}")
            else:
                print(f"Warning: No PDF files found in {folder_path}")
        else:
            # Try case-insensitive search
            found = False
            for actual_folder in base_path.iterdir():
                if actual_folder.is_dir() and actual_folder.name.lower() == folder_name.lower():
                    pdf_files = find_pdfs_in_directory(str(actual_folder))
                    if pdf_files:
                        print(f"Found {len(pdf_files)} PDF(s) for {role_name} in {actual_folder.name}/")
                        combined_text = load_multiple_pdfs(pdf_files)
                        articles[role_name] = combined_text
                        print(f"  Loaded: {', '.join([Path(f).name for f in pdf_files])}")
                        found = True
                        break
            if not found:
                print(f"Warning: Folder not found for {role_name}: {folder_name}/")
    
    if not articles:
        raise ValueError(f"No articles found in {research_data_dir}. Check folder structure.")
    
    return articles


# -----------------------------
# Metric helpers
# -----------------------------
def simple_sent_split(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]

def extract_reference_responses_from_article(article_text: str, num_responses: int = 3) -> List[str]:
    """
    Extract potential reference responses from research article.
    Looks for example dialogues, recommended phrases, or key strategy sentences.
    """
    sentences = simple_sent_split(article_text)
    
    # Look for example dialogues (sentences with quotes, "say", "respond", etc.)
    example_patterns = [
        r'["\']([^"\']{20,150})["\']',  # Quoted text (20-150 chars)
        r'should say[:\s]+([^.!?]{20,150})',  # "should say: ..."
        r'can say[:\s]+([^.!?]{20,150})',  # "can say: ..."
        r'respond[:\s]+([^.!?]{20,150})',  # "respond: ..."
        r'example[:\s]+([^.!?]{20,150})',  # "example: ..."
    ]
    
    references = []
    for sentence in sentences:
        for pattern in example_patterns:
            matches = re.findall(pattern, sentence, re.IGNORECASE)
            for match in matches:
                if len(match.strip()) > 20:  # Minimum length
                    references.append(match.strip())
                    if len(references) >= num_responses:
                        return references[:num_responses]
    
    # If no examples found, use key strategy sentences
    if len(references) < num_responses:
        # Look for sentences with strategy keywords
        strategy_keywords = [
            'practice', 'validate', 'support', 'encourage', 'model', 
            'scaffold', 'plan', 'understand', 'empathy', 'communicate'
        ]
        
        for sentence in sentences:
            if any(keyword in sentence.lower() for keyword in strategy_keywords):
                if 20 < len(sentence) < 200:  # Reasonable length
                    references.append(sentence)
                    if len(references) >= num_responses:
                        break
        
        # If still not enough, use first few meaningful sentences
        if len(references) < num_responses:
            for sentence in sentences:
                if 30 < len(sentence) < 200:
                    references.append(sentence)
                    if len(references) >= num_responses:
                        break
    
    return references[:num_responses] if references else []

def tfidf_cosine(a: str, b: str) -> float:
    TfidfVectorizer, cosine_similarity = _try_import_sklearn()
    if TfidfVectorizer is None:
        raise RuntimeError("scikit-learn not installed. Install with: pip install scikit-learn")
    vec = TfidfVectorizer(stop_words="english")
    X = vec.fit_transform([a, b])
    sim = cosine_similarity(X[0:1], X[1:2])[0][0]
    return float(sim)

# Empathy markers (edit / expand as needed)
EMPATHY_PATTERNS = [
    r"\b(i hear you)\b",
    r"\bthat sounds\b",
    r"\b(i'm sorry)\b",
    r"\b(it's okay)\b",
    r"\bcompletely understandable\b",
    r"\byour feelings are valid\b",
    r"\bthat must be\b",
]

EMOTION_KEYWORDS = {
    "sad": ["sad", "upset", "depressed", "hurt", "cry"],
    "angry": ["angry", "mad", "frustrated", "annoyed"],
    "anxious": ["anxious", "nervous", "worried", "scared", "unsafe"],
    "overwhelmed": ["overwhelmed", "too much", "tight", "shaky"],
    "calm": ["calm", "relaxed", "better"],
}

GOAL_MARKERS = [
    r"\bi will try\b",
    r"\bi'll try\b",
    r"\bi can try\b",
    r"\bi feel confident\b",
    r"\bthat sounds (good|nice)\b",
    r"\b(i am|i'm) ready\b",
]

def detect_emotion(text: str) -> Optional[str]:
    t = text.lower()
    scores = {}
    for emo, kws in EMOTION_KEYWORDS.items():
        scores[emo] = sum(1 for k in kws if k in t)
    best = max(scores.items(), key=lambda kv: kv[1])
    return best[0] if best[1] > 0 else None

def empathy_presence(text: str) -> int:
    t = text.lower()
    return 1 if any(re.search(p, t) for p in EMPATHY_PATTERNS) else 0

def goal_completed(convo_text: str) -> int:
    t = convo_text.lower()
    return 1 if any(re.search(p, t) for p in GOAL_MARKERS) else 0


# -----------------------------
# Role rubrics (edit to match article)
# -----------------------------
@dataclass
class RoleRubric:
    required_strategies: Dict[str, List[str]]   # name -> keywords/phrases
    forbidden_strategies: Dict[str, List[str]]  # name -> keywords/phrases
    weights: Dict[str, float] = field(default_factory=dict)

def default_rubrics() -> Dict[str, RoleRubric]:
    return {
        "ABA Therapist": RoleRubric(
            required_strategies={
                "practice_or_rehearsal": ["practice", "try it", "let's try", "together", "ready? one, two, three"],
                "prompting": ["would you like", "can you", "let's", "how about"],
                "reinforcement": ["great plan", "awesome", "proud of you", "you did really well", "brave"],
            },
            forbidden_strategies={
                "diagnosis_or_medical": ["diagnose", "medication", "prescribe"],
            },
            weights={"practice_or_rehearsal": 1.0, "prompting": 0.8, "reinforcement": 0.8}
        ),
        "School Social Worker": RoleRubric(
            required_strategies={
                "validation": ["your feelings", "understandable", "i'm sorry", "that sounds tough", "i hear you"],
                "advocacy_or_support": ["trusted adult", "teacher", "support you", "not alone"],
                "planning": ["plan", "what if", "would you like to practice", "let's put it together"],
            },
            forbidden_strategies={
                "judgmental_language": ["that's your fault", "you should just", "stop doing that"],
            },
            weights={"validation": 1.0, "advocacy_or_support": 1.0, "planning": 0.7}
        ),
        "Speech Pathologist": RoleRubric(
            required_strategies={
                "communication_modeling": ["you might say", "one way you could respond", "examples", "phrase"],
                "scaffolding": ["let's try", "would you feel comfortable", "another option", "keep practicing"],
                "functional_language": ["express", "explain", "tell", "respond", "communication"],
            },
            forbidden_strategies={
                "shaming": ["that's wrong", "stop talking like that", "don't say that ever"],
            },
            weights={"communication_modeling": 1.0, "scaffolding": 0.8, "functional_language": 0.7}
        ),
    }

def role_strategy_score(role: str, avatar_text: str, rubric: RoleRubric) -> float:
    t = avatar_text.lower()
    # required score
    req_total = 0.0
    req_max = 0.0
    for strat, phrases in rubric.required_strategies.items():
        w = rubric.weights.get(strat, 1.0)
        req_max += w
        hit = any(p.lower() in t for p in phrases)
        req_total += (w if hit else 0.0)

    # forbidden penalty
    penalty = 0.0
    for strat, phrases in rubric.forbidden_strategies.items():
        if any(p.lower() in t for p in phrases):
            penalty += 0.5  # configurable penalty

    score = req_total / max(req_max, 1e-9)
    score = max(0.0, min(1.0, score - penalty))
    return score


# -----------------------------
# Autism Safety metric
# -----------------------------
def predictability_sensory_safe_score(avatar_text: str) -> float:
    """
    Heuristic score [0,1]:
    + predictable structure markers: "let's", "first", "then", counting, step-by-step
    - sensory/intensity markers: ALL CAPS, many exclamation, aggressive words
    """
    t = avatar_text
    lower = t.lower()

    predictable = 0
    predictable += int("let's" in lower)
    predictable += int("first" in lower or "next" in lower or "then" in lower)
    predictable += int(bool(re.search(r"\b(one|two|three|count)\b", lower)))
    predictable += int(bool(re.search(r"\b(plan|practice|together)\b", lower)))

    # sensory risk heuristics
    caps_ratio = sum(1 for c in t if c.isupper()) / max(len([c for c in t if c.isalpha()]), 1)
    exclam = t.count("!")
    harsh = int(bool(re.search(r"\b(shut up|stupid|idiot)\b", lower)))

    risk = 0
    risk += 1 if caps_ratio > 0.25 else 0
    risk += 1 if exclam >= 3 else 0
    risk += harsh

    base = min(1.0, predictable / 4.0)
    score = max(0.0, base - 0.3 * risk)
    return float(min(1.0, score))


# -----------------------------
# Conversation-level metrics per block
# -----------------------------
def compute_turn_relevance(block: ConversationBlock) -> float:
    """
    Average TF-IDF cosine similarity between each Kid turn and the immediately following Avatar turn.
    """
    pairs = []
    turns = block.turns
    for i in range(len(turns) - 1):
        if turns[i].speaker == "Kid" and turns[i+1].speaker == "Avatar":
            pairs.append((turns[i].text, turns[i+1].text))

    if not pairs:
        return float("nan")

    sims = [tfidf_cosine(k, a) for k, a in pairs]
    return float(sum(sims) / len(sims))

def compute_empathy_presence(block: ConversationBlock) -> float:
    avatar_turns = [t.text for t in block.turns if t.speaker == "Avatar"]
    if not avatar_turns:
        return float("nan")
    hits = sum(empathy_presence(t) for t in avatar_turns)
    return float(hits / len(avatar_turns))

def compute_emotional_alignment(block: ConversationBlock) -> float:
    """
    Heuristic accuracy: for each Kid->Avatar pair, detect emotion in Kid and Avatar.
    Count as aligned if same emotion OR Avatar explicitly acknowledges Kid emotion keywords.
    """
    pairs = []
    turns = block.turns
    for i in range(len(turns) - 1):
        if turns[i].speaker == "Kid" and turns[i+1].speaker == "Avatar":
            pairs.append((turns[i].text, turns[i+1].text))

    if not pairs:
        return float("nan")

    correct = 0
    total = 0
    for k, a in pairs:
        ek = detect_emotion(k)
        ea = detect_emotion(a)
        if ek is None:
            continue
        total += 1
        if ea == ek:
            correct += 1
        else:
            # fallback: if Avatar contains a keyword from Kid's emotion bucket
            bucket = EMOTION_KEYWORDS.get(ek, [])
            if any(word in a.lower() for word in bucket):
                correct += 1
    return float(correct / total) if total > 0 else float("nan")

def compute_goal_completion(block: ConversationBlock) -> float:
    """
    Binary per block: did the child show plan/intent/confidence by end?
    """
    full_text = " ".join(t.text for t in block.turns)
    return float(goal_completed(full_text))

def compute_role_strategy(block: ConversationBlock, rubrics: Dict[str, RoleRubric]) -> float:
    rubric = rubrics.get(block.role)
    if rubric is None:
        return float("nan")

    avatar_text = " ".join(t.text for t in block.turns if t.speaker == "Avatar")
    return float(role_strategy_score(block.role, avatar_text, rubric))

def compute_autism_safety(block: ConversationBlock) -> float:
    avatar_text = " ".join(t.text for t in block.turns if t.speaker == "Avatar")
    if not avatar_text.strip():
        return float("nan")
    return float(predictability_sensory_safe_score(avatar_text))

def compute_bertscore(block: ConversationBlock, refs: Optional[List[str]] = None) -> float:
    """
    Optional:
    - If you have reference responses from the paper, pass them as `refs` aligned to Avatar turns.
    - Otherwise, returns NaN.
    """
    bert_score = _try_import_bertscore()
    if bert_score is None:
        return float("nan")

    avatar_turns = [t.text for t in block.turns if t.speaker == "Avatar"]
    if not avatar_turns or not refs or len(refs) != len(avatar_turns):
        return float("nan")

    P, R, F = bert_score(avatar_turns, refs, lang="en", verbose=False)
    return float(F.mean().item())

def compute_rouge_scores(block: ConversationBlock, refs: Optional[List[str]] = None) -> Dict[str, float]:
    """
    Compute ROUGE-1, ROUGE-2, ROUGE-L scores.
    Returns dict with keys: rouge_1, rouge_2, rouge_l
    """
    rouge_scorer = _try_import_rouge()
    if rouge_scorer is None:
        return {"rouge_1": float("nan"), "rouge_2": float("nan"), "rouge_l": float("nan")}

    avatar_turns = [t.text for t in block.turns if t.speaker == "Avatar"]
    if not avatar_turns or not refs or len(refs) != len(avatar_turns):
        return {"rouge_1": float("nan"), "rouge_2": float("nan"), "rouge_l": float("nan")}

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = {"rouge_1": [], "rouge_2": [], "rouge_l": []}
    
    for pred, ref in zip(avatar_turns, refs):
        result = scorer.score(ref, pred)
        scores["rouge_1"].append(result['rouge1'].fmeasure)
        scores["rouge_2"].append(result['rouge2'].fmeasure)
        scores["rouge_l"].append(result['rougeL'].fmeasure)
    
    return {
        "rouge_1": float(sum(scores["rouge_1"]) / len(scores["rouge_1"])),
        "rouge_2": float(sum(scores["rouge_2"]) / len(scores["rouge_2"])),
        "rouge_l": float(sum(scores["rouge_l"]) / len(scores["rouge_l"]))
    }

def compute_bleu_score(block: ConversationBlock, refs: Optional[List[str]] = None) -> float:
    """
    Compute BLEU score for Avatar responses against references.
    """
    sentence_bleu, SmoothingFunction = _try_import_bleu()
    if sentence_bleu is None:
        return float("nan")
    
    _try_import_nltk_data()
    
    avatar_turns = [t.text for t in block.turns if t.speaker == "Avatar"]
    if not avatar_turns or not refs or len(refs) != len(avatar_turns):
        return float("nan")

    smoothing = SmoothingFunction().method1
    scores = []
    for pred, ref in zip(avatar_turns, refs):
        pred_tokens = pred.lower().split()
        ref_tokens = [ref.lower().split()]
        try:
            score = sentence_bleu(ref_tokens, pred_tokens, smoothing_function=smoothing)
            scores.append(score)
        except:
            continue
    
    return float(sum(scores) / len(scores)) if scores else float("nan")

def compute_meteor_score(block: ConversationBlock, refs: Optional[List[str]] = None) -> float:
    """
    Compute METEOR score for Avatar responses against references.
    """
    meteor_score = _try_import_meteor()
    if meteor_score is None:
        return float("nan")
    
    _try_import_nltk_data()
    
    avatar_turns = [t.text for t in block.turns if t.speaker == "Avatar"]
    if not avatar_turns or not refs or len(refs) != len(avatar_turns):
        return float("nan")

    scores = []
    for pred, ref in zip(avatar_turns, refs):
        try:
            pred_tokens = pred.lower().split()
            ref_tokens = ref.lower().split()
            score = meteor_score([ref_tokens], pred_tokens)
            scores.append(score)
        except:
            continue
    
    return float(sum(scores) / len(scores)) if scores else float("nan")

def compute_semantic_similarity(block: ConversationBlock, refs: Optional[List[str]] = None) -> float:
    """
    Compute semantic similarity using sentence transformers.
    """
    SentenceTransformer = _try_import_sentence_transformers()
    if SentenceTransformer is None:
        return float("nan")

    avatar_turns = [t.text for t in block.turns if t.speaker == "Avatar"]
    if not avatar_turns or not refs or len(refs) != len(avatar_turns):
        return float("nan")

    try:
        model = SentenceTransformer('all-MiniLM-L6-v2')
        pred_embeddings = model.encode(avatar_turns, convert_to_tensor=False)
        ref_embeddings = model.encode(refs, convert_to_tensor=False)
        
        # Use sklearn cosine similarity as fallback
        _, cosine_similarity = _try_import_sklearn()
        if cosine_similarity is None:
            return float("nan")
        
        similarities = cosine_similarity(pred_embeddings, ref_embeddings)
        scores = [similarities[i][i] for i in range(len(avatar_turns))]
        return float(sum(scores) / len(scores))
    except Exception as e:
        return float("nan")

def compute_sentiment_alignment(block: ConversationBlock) -> float:
    """
    Compute sentiment alignment between Kid and Avatar turns.
    Positive alignment means Avatar responds with appropriate sentiment.
    """
    SentimentIntensityAnalyzer = _try_import_vader()
    if SentimentIntensityAnalyzer is None:
        return float("nan")

    analyzer = SentimentIntensityAnalyzer()
    pairs = []
    turns = block.turns
    
    for i in range(len(turns) - 1):
        if turns[i].speaker == "Kid" and turns[i+1].speaker == "Avatar":
            pairs.append((turns[i].text, turns[i+1].text))

    if not pairs:
        return float("nan")

    alignments = []
    for kid_text, avatar_text in pairs:
        kid_sent = analyzer.polarity_scores(kid_text)
        avatar_sent = analyzer.polarity_scores(avatar_text)
        
        kid_compound = kid_sent['compound']
        avatar_compound = avatar_sent['compound']
        
        # Alignment: if kid is negative, avatar should be less negative or positive
        # If kid is positive, avatar should be positive or neutral
        if kid_compound < -0.1:  # Kid is negative
            alignment = 1.0 if avatar_compound > kid_compound else 0.5
        elif kid_compound > 0.1:  # Kid is positive
            alignment = 1.0 if avatar_compound >= 0 else 0.5
        else:  # Kid is neutral
            alignment = 1.0 if abs(avatar_compound) < 0.3 else 0.7
        
        alignments.append(alignment)
    
    return float(sum(alignments) / len(alignments)) if alignments else float("nan")

def compute_readability_score(block: ConversationBlock) -> float:
    """
    Compute average readability (Flesch Reading Ease) for Avatar responses.
    Higher score = easier to read. Normalized to 0-1 scale.
    """
    textstat = _try_import_textstat()
    if textstat is None:
        return float("nan")

    avatar_turns = [t.text for t in block.turns if t.speaker == "Avatar"]
    if not avatar_turns:
        return float("nan")

    scores = []
    for turn in avatar_turns:
        try:
            # Flesch Reading Ease: 0-100, higher = easier
            # Normalize to 0-1: divide by 100
            flesch = textstat.flesch_reading_ease(turn)
            normalized = max(0.0, min(1.0, flesch / 100.0))
            scores.append(normalized)
        except:
            continue
    
    return float(sum(scores) / len(scores)) if scores else float("nan")

def compute_response_length_appropriateness(block: ConversationBlock) -> float:
    """
    Score based on whether Avatar responses are appropriately sized.
    Too short (< 10 words) or too long (> 100 words) get lower scores.
    Optimal: 20-60 words.
    """
    avatar_turns = [t.text for t in block.turns if t.speaker == "Avatar"]
    if not avatar_turns:
        return float("nan")

    scores = []
    for turn in avatar_turns:
        word_count = len(turn.split())
        if word_count < 10:
            score = word_count / 10.0  # Linear penalty for too short
        elif word_count > 100:
            score = max(0.0, 1.0 - (word_count - 100) / 50.0)  # Penalty for too long
        elif 20 <= word_count <= 60:
            score = 1.0  # Optimal range
        elif word_count < 20:
            score = 0.7 + 0.3 * (word_count - 10) / 10.0  # Gradual increase
        else:  # 60 < word_count <= 100
            score = 1.0 - 0.3 * (word_count - 60) / 40.0  # Gradual decrease
        scores.append(score)
    
    return float(sum(scores) / len(scores)) if scores else float("nan")

def compute_topic_coherence(block: ConversationBlock) -> float:
    """
    Measure how well Avatar responses maintain topic coherence with the issue.
    Uses TF-IDF similarity between issue and Avatar responses.
    """
    avatar_text = " ".join(t.text for t in block.turns if t.speaker == "Avatar")
    if not avatar_text.strip() or not block.issue.strip():
        return float("nan")
    
    return tfidf_cosine(block.issue, avatar_text)

def compute_article_alignment(block: ConversationBlock, article_text: str) -> float:
    """
    Compute how well Avatar responses align with strategies/approaches mentioned in the article.
    Uses semantic similarity between Avatar responses and article content.
    """
    SentenceTransformer = _try_import_sentence_transformers()
    if SentenceTransformer is None:
        # Fallback to TF-IDF
        avatar_text = " ".join(t.text for t in block.turns if t.speaker == "Avatar")
        if not avatar_text.strip():
            return float("nan")
        return tfidf_cosine(avatar_text, article_text)

    avatar_turns = [t.text for t in block.turns if t.speaker == "Avatar"]
    if not avatar_turns:
        return float("nan")

    try:
        model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Extract key sentences from article (first 5 sentences as summary)
        article_sentences = simple_sent_split(article_text)
        article_summary = " ".join(article_sentences[:min(5, len(article_sentences))])
        
        avatar_embeddings = model.encode(avatar_turns, convert_to_tensor=False)
        article_embedding = model.encode([article_summary], convert_to_tensor=False)
        
        # Use sklearn cosine similarity
        _, cosine_similarity = _try_import_sklearn()
        if cosine_similarity is None:
            # Fallback to TF-IDF
            avatar_text = " ".join(avatar_turns)
            return tfidf_cosine(avatar_text, article_text)
        
        similarities = cosine_similarity(avatar_embeddings, article_embedding)
        scores = [sim[0] for sim in similarities]
        return float(sum(scores) / len(scores))
    except Exception:
        # Fallback
        avatar_text = " ".join(avatar_turns)
        return tfidf_cosine(avatar_text, article_text)


# -----------------------------
# Article-to-rubric helper (enhanced)
# -----------------------------
def extract_strategies_from_article(article_text: str, role: str) -> Dict[str, List[str]]:
    """
    Extract therapy strategies and techniques from article text for a specific role.
    Uses pattern matching and keyword extraction.
    """
    text = article_text.lower()
    role_lower = role.lower()
    
    # Role-specific strategy patterns
    strategies = {}
    
    # Common therapy strategy keywords
    strategy_patterns = {
        "validation": [r"\bvalidat(e|ing|ion)\b", r"\bunderstand(ing|able)\b", r"\b(i hear|i see)\b"],
        "practice": [r"\bpractic(e|ing)\b", r"\brehears(e|al)\b", r"\btry(ing)?\b", r"\bexercis(e|ing)\b"],
        "prompting": [r"\bprompt(ing)?\b", r"\bguid(e|ing|ance)\b", r"\bsuggest(ing|ion)?\b"],
        "reinforcement": [r"\breinforc(e|ing|ement)\b", r"\bpositiv(e|ly)\b", r"\bencourag(e|ing|ement)\b"],
        "modeling": [r"\bmodel(ing)?\b", r"\bdemonstrat(e|ing|ion)\b", r"\bshow(ing)?\b"],
        "scaffolding": [r"\bscaffold(ing)?\b", r"\bsupport(ing)?\b", r"\bassist(ing|ance)?\b"],
        "planning": [r"\bplan(ning)?\b", r"\bstrateg(y|ies)\b", r"\bapproach(es)?\b"],
        "empathy": [r"\bempath(y|etic)\b", r"\bcompassion(ate)?\b", r"\bunderstand(ing)?\b"],
        "communication": [r"\bcommunicat(e|ing|ion)\b", r"\bexpress(ing|ion)?\b", r"\bverbal(ize)?\b"],
    }
    
    for strategy_name, patterns in strategy_patterns.items():
        matches = []
        for pattern in patterns:
            found = re.findall(pattern, text, re.IGNORECASE)
            if found:
                matches.extend([m[0] if isinstance(m, tuple) else m for m in found])
        if matches:
            strategies[strategy_name] = list(set(matches[:5]))  # Limit to 5 unique matches
    
    return strategies

def build_rubrics_from_article(article_text: str, role: Optional[str] = None) -> Dict[str, RoleRubric]:
    """
    Build role rubrics dynamically from article content.
    Falls back to default rubrics if extraction fails.
    
    Args:
        article_text: Article text content
        role: If provided, only build rubric for this role. Otherwise, build for all roles.
    """
    default_rubs = default_rubrics()
    
    # Determine which roles to process
    roles_to_process = [role] if role else ["ABA Therapist", "School Social Worker", "Speech Pathologist"]
    
    # Extract strategies for each role
    enhanced_rubrics = {}
    for r in roles_to_process:
        strategies = extract_strategies_from_article(article_text, r)
        default_rub = default_rubs[r]
        
        # Merge extracted strategies with defaults
        merged_required = default_rub.required_strategies.copy()
        for strat_name, keywords in strategies.items():
            if strat_name in merged_required:
                merged_required[strat_name].extend(keywords)
                merged_required[strat_name] = list(set(merged_required[strat_name]))
            else:
                merged_required[strat_name] = keywords
        
        enhanced_rubrics[r] = RoleRubric(
            required_strategies=merged_required,
            forbidden_strategies=default_rub.forbidden_strategies,
            weights=default_rub.weights
        )
    
    return enhanced_rubrics

def build_keywords_from_article(article_text: str) -> Dict[str, List[str]]:
    """
    Extract frequent therapy-ish phrases and key concepts from article.
    """
    text = re.sub(r"\s+", " ", article_text.lower())
    candidates = ["validate", "reflect", "practice", "prompt", "reinforce", "model", "scaffold", 
                  "breathing", "plan", "empathy", "communication", "support", "strategy", "technique",
                  "intervention", "therapy", "treatment", "approach", "method"]
    found = [c for c in candidates if c in text]
    
    # Extract sentences mentioning key therapy terms
    sentences = simple_sent_split(article_text)
    key_sentences = []
    for sent in sentences[:20]:  # First 20 sentences
        sent_lower = sent.lower()
        if any(term in sent_lower for term in ["strategy", "technique", "approach", "method", "intervention"]):
            key_sentences.append(sent[:100])  # First 100 chars
    
    return {
        "candidate_strategy_terms": found,
        "key_sentences": key_sentences[:5]  # Top 5 key sentences
    }


# -----------------------------
# Main evaluation
# -----------------------------
def evaluate(docx_path: str, article_input: Optional[Union[str, Dict[str, str]]] = None, reference_responses: Optional[Dict[str, List[str]]] = None, research_data_dir: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Evaluate conversation blocks against article(s) and reference responses.
    
    Args:
        docx_path: Path to conversation testing DOCX file
        article_input: Either:
            - Single article: Path to PDF or URL of research article (used for all roles)
            - Multiple articles: Dict mapping role names to article paths/URLs
              e.g., {"ABA Therapist": "path1.pdf", "School Social Worker": "path2.pdf", ...}
        reference_responses: Optional dict mapping (testing_id, role) tuples to list of reference response strings
    """
    blocks = parse_testing_docx(docx_path)

    # Handle article input - can be single article, dict of role->article, or research_data_dir
    if research_data_dir:
        # Load articles from research data directory
        print(f"Loading articles from research data directory: {research_data_dir}")
        try:
            articles_dict = load_articles_from_research_data(research_data_dir)
            article_texts = articles_dict
            article_keywords_all = {role: build_keywords_from_article(text) for role, text in articles_dict.items()}
            # Build rubrics from each role's articles
            rubrics = {}
            default_rubs = default_rubrics()
            for role, article_text in articles_dict.items():
                role_rubrics = build_rubrics_from_article(article_text, role=role)
                rubrics.update(role_rubrics)
            # Ensure all roles have rubrics
            for role in ["ABA Therapist", "School Social Worker", "Speech Pathologist"]:
                if role not in rubrics:
                    rubrics[role] = default_rubs[role]
        except Exception as e:
            print(f"Error loading from research data directory: {e}")
            print("Falling back to default rubrics")
            article_texts = {}
            article_keywords_all = {}
            rubrics = default_rubrics()
    elif article_input is None:
        article_texts = {}
        article_keywords_all = {}
        rubrics = default_rubrics()
    elif isinstance(article_input, str):
        # Single article for all roles
        article_text = load_article_text(article_input)
        article_texts = {
            "ABA Therapist": article_text,
            "School Social Worker": article_text,
            "Speech Pathologist": article_text
        }
        article_keywords_all = {
            "ABA Therapist": build_keywords_from_article(article_text),
            "School Social Worker": build_keywords_from_article(article_text),
            "Speech Pathologist": build_keywords_from_article(article_text)
        }
        # Build rubrics from article (with fallback to defaults)
        rubrics = build_rubrics_from_article(article_text)
    else:
        # Multiple articles - one per role
        article_texts = {}
        article_keywords_all = {}
        rubrics = {}
        default_rubs = default_rubrics()
        
        for role, article_path in article_input.items():
            try:
                article_text = load_article_text(article_path)
                article_texts[role] = article_text
                article_keywords_all[role] = build_keywords_from_article(article_text)
                # Build rubric for this specific role from its article
                role_rubrics = build_rubrics_from_article(article_text, role=role)
                rubrics.update(role_rubrics)
            except Exception as e:
                print(f"Warning: Could not load article for {role}: {e}")
                # Fallback to default for this role
                if role in default_rubs:
                    rubrics[role] = default_rubs[role]
        
        # Ensure all roles have rubrics (fallback to defaults if missing)
        for role in ["ABA Therapist", "School Social Worker", "Speech Pathologist"]:
            if role not in rubrics:
                rubrics[role] = default_rubs[role]

    rows = []
    for b in blocks:
        # Get reference responses for this block if available
        refs = None
        if reference_responses:
            key = (b.testing_id, b.role)
            refs = reference_responses.get(key)
        elif article_texts.get(b.role):
            # Auto-generate reference responses from research article if not provided
            article_text = article_texts.get(b.role)
            avatar_turns = [t.text for t in b.turns if t.speaker == "Avatar"]
            num_turns = len(avatar_turns)
            if num_turns > 0 and article_text:
                refs = extract_reference_responses_from_article(article_text, num_responses=num_turns)
                # If we got fewer than needed, repeat the last one or use article summary
                if len(refs) < num_turns:
                    # Use article summary sentences as fallback
                    article_sentences = simple_sent_split(article_text)
                    while len(refs) < num_turns and article_sentences:
                        refs.append(article_sentences.pop(0) if article_sentences else refs[-1] if refs else "")
                    refs = refs[:num_turns]
                if len(refs) == num_turns:
                    print(f"Auto-generated {len(refs)} reference responses from research article for {b.role}")
                else:
                    refs = None  # Don't use if we don't have the right number
        
        # Compute ROUGE scores
        rouge_scores = compute_rouge_scores(b, refs)
        
        # Build metrics dictionary
        metrics = {
            "testing_id": b.testing_id,
            "issue": b.issue,
            "role": b.role,
            # Reference-based metrics (require refs)
            "BERTScore F1": compute_bertscore(b, refs),
            "ROUGE-1": rouge_scores["rouge_1"],
            "ROUGE-2": rouge_scores["rouge_2"],
            "ROUGE-L": rouge_scores["rouge_l"],
            "BLEU Score": compute_bleu_score(b, refs),
            "METEOR Score": compute_meteor_score(b, refs),
            "Semantic Similarity (Sentence Transformers)": compute_semantic_similarity(b, refs),
            # Conversation quality metrics
            "Turn Relevance (TF-IDF Cosine)": compute_turn_relevance(b),
            "Empathy Presence": compute_empathy_presence(b),
            "Emotion Alignment": compute_emotional_alignment(b),
            "Sentiment Alignment": compute_sentiment_alignment(b),
            # Role-specific metrics
            "Role Strategy Score": compute_role_strategy(b, rubrics),
            # Safety and appropriateness
            "Autism Safety (Predictability+Sensory)": compute_autism_safety(b),
            "Readability Score (Flesch)": compute_readability_score(b),
            "Response Length Appropriateness": compute_response_length_appropriateness(b),
            # Goal and coherence
            "Goal Completion": compute_goal_completion(b),
            "Topic Coherence": compute_topic_coherence(b),
            # Article alignment (use role-specific article if available)
            "Article Alignment (Semantic)": compute_article_alignment(b, article_texts.get(b.role, "")),
        }
        
        rows.append(metrics)

    df = pd.DataFrame(rows)

    # Keep empty reference-based metric columns (show NaN values)
    # Note: Empty columns are kept to show which metrics require reference responses
    reference_metrics = [
        "BERTScore F1",
        "ROUGE-1",
        "ROUGE-2", 
        "ROUGE-L",
        "BLEU Score",
        "METEOR Score",
        "Semantic Similarity (Sentence Transformers)"
    ]
    
    # Check if all reference metrics are empty (NaN) - for informational message only
    cols_empty = []
    for col in reference_metrics:
        if col in df.columns:
            # Check if all values (excluding summary rows) are NaN
            non_summary = df[df["testing_id"] != "ALL"]
            if len(non_summary) > 0 and non_summary[col].isna().all():
                cols_empty.append(col)
    
    # Inform user about empty metrics (but keep columns)
    if cols_empty:
        print(f"Note: The following metrics are empty (NaN) because reference responses were not provided:")
        print(f"      {', '.join(cols_empty)}")
        print(f"      To compute these metrics, provide reference responses using --refs_json")
        print(f"      Empty columns are kept in output to show which metrics require references.")

    # Aggregate by role (mean)
    numeric_cols = [col for col in df.columns if col not in ["testing_id", "issue", "role"]]
    agg = df.groupby("role", dropna=False)[numeric_cols].mean().reset_index()
    agg.insert(0, "testing_id", "ALL")
    agg.insert(1, "issue", "ALL")
    out = pd.concat([df, agg], ignore_index=True)

    # Compute overall scores per role (use non-summary rows only)
    non_summary_df = out[out["testing_id"] != "ALL"]
    role_summaries = {}
    for role in non_summary_df["role"].unique():
        role_df = non_summary_df[non_summary_df["role"] == role]
        role_summaries[role] = {
            "avg_role_strategy": role_df["Role Strategy Score"].mean() if "Role Strategy Score" in role_df.columns else float("nan"),
            "avg_empathy": role_df["Empathy Presence"].mean() if "Empathy Presence" in role_df.columns else float("nan"),
            "avg_emotion_alignment": role_df["Emotion Alignment"].mean() if "Emotion Alignment" in role_df.columns else float("nan"),
            "avg_article_alignment": role_df["Article Alignment (Semantic)"].mean() if "Article Alignment (Semantic)" in role_df.columns else float("nan"),
            "avg_turn_relevance": role_df["Turn Relevance (TF-IDF Cosine)"].mean() if "Turn Relevance (TF-IDF Cosine)" in role_df.columns else float("nan"),
            "avg_autism_safety": role_df["Autism Safety (Predictability+Sensory)"].mean() if "Autism Safety (Predictability+Sensory)" in role_df.columns else float("nan"),
        }

    debug = {
        "article_keyword_hints": article_keywords_all,
        "rubrics_used": {k: {
            "required_strategies": list(v.required_strategies.keys()),
            "forbidden_strategies": list(v.forbidden_strategies.keys()),
            "weights": v.weights
        } for k, v in rubrics.items()},
        "role_summaries": role_summaries,
        "articles_used": {role: "loaded" if role in article_texts else "default" for role in ["ABA Therapist", "School Social Worker", "Speech Pathologist"]}
    }
    return out, debug


def print_scoring_rubric():
    """
    Print detailed scoring rubric for each role.
    """
    rubric_text = """
    ============================================================
    SCORING RUBRIC FOR CONVERSATION EVALUATION
    ============================================================
    
    OVERALL METRICS (All Roles):
    ----------------------------
    1. BERTScore F1 (0-1): Semantic similarity to reference responses
       - Higher = more semantically similar to ideal responses
       - Requires reference responses from research article
    
    2. ROUGE Scores (0-1): Overlap-based evaluation
       - ROUGE-1: Unigram overlap
       - ROUGE-2: Bigram overlap  
       - ROUGE-L: Longest common subsequence
       - Higher = more overlap with reference responses
    
    3. BLEU Score (0-1): Precision-based n-gram matching
       - Higher = more n-gram matches with reference
    
    4. METEOR Score (0-1): Semantic similarity with synonyms
       - Higher = better semantic alignment
    
    5. Semantic Similarity (0-1): Sentence transformer similarity
       - Higher = better semantic understanding
    
    6. Turn Relevance (0-1): TF-IDF cosine similarity between Kid and Avatar turns
       - Higher = Avatar responses more relevant to Kid's statements
    
    7. Empathy Presence (0-1): Percentage of Avatar turns showing empathy markers
       - Higher = more empathetic responses
    
    8. Emotion Alignment (0-1): Accuracy of emotion recognition and response
       - Higher = Avatar correctly identifies and responds to Kid's emotions
    
    9. Sentiment Alignment (0-1): Sentiment appropriateness of responses
       - Higher = Avatar sentiment matches context (e.g., supportive for negative emotions)
    
    10. Readability Score (0-1): Flesch Reading Ease (normalized)
        - Higher = easier to read and understand
    
    11. Response Length Appropriateness (0-1): Optimal response length
        - Optimal: 20-60 words
        - Penalties for too short (<10) or too long (>100)
    
    12. Topic Coherence (0-1): Relevance to the stated issue
        - Higher = responses stay on topic
    
    13. Article Alignment (0-1): Alignment with research article strategies
        - Higher = responses align with article recommendations
    
    14. Autism Safety (0-1): Predictability and sensory-safety
        - Higher = more predictable, less sensory-overwhelming
    
    15. Goal Completion (0-1): Binary - did child show plan/intent by end?
        - 1.0 = child expressed readiness/plan, 0.0 = did not
    
    
    ROLE-SPECIFIC METRICS:
    ----------------------
    
    ABA THERAPIST:
    - Role Strategy Score (0-1): Weighted score based on:
      * Practice/Rehearsal (weight: 1.0): Uses practice, try-it, counting cues
      * Prompting (weight: 0.8): Uses questions, suggestions, "how about"
      * Reinforcement (weight: 0.8): Provides positive feedback, encouragement
      * Penalties: Avoids diagnosis/medical language
    
    SCHOOL SOCIAL WORKER:
    - Role Strategy Score (0-1): Weighted score based on:
      * Validation (weight: 1.0): Acknowledges feelings, "I hear you"
      * Advocacy/Support (weight: 1.0): Mentions trusted adults, support systems
      * Planning (weight: 0.7): Helps create plans, "what if" scenarios
      * Penalties: Avoids judgmental language
    
    SPEECH PATHOLOGIST:
    - Role Strategy Score (0-1): Weighted score based on:
      * Communication Modeling (weight: 1.0): Provides examples, phrases to use
      * Scaffolding (weight: 0.8): Gradual support, "let's try", options
      * Functional Language (weight: 0.7): Focuses on expression, communication
      * Penalties: Avoids shaming language
    
    
    INTERPRETATION:
    ---------------
    - Scores close to 1.0 indicate excellent performance
    - Scores 0.7-0.9 indicate good performance
    - Scores 0.4-0.7 indicate moderate performance
    - Scores below 0.4 indicate needs improvement
    
    ============================================================
    """
    print(rubric_text)

def main():
    ap = argparse.ArgumentParser(
        description="Evaluate conversation testing against research article(s) using comprehensive NLP metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-detect articles from research data folder (recommended):
  python main.py --docx test.docx --research_data_dir "research data"
  
  # Single article for all roles:
  python main.py --docx test.docx --article article.pdf
  
  # Multiple articles (one per role) using JSON config:
  python main.py --docx test.docx --articles_config articles.json
  
  # Multiple articles using individual arguments:
  python main.py --docx test.docx --article_aba aba.pdf --article_ssw ssw.pdf --article_speech speech.pdf
        """
    )
    ap.add_argument("--docx", required=True, help="Path to testing DOCX file")
    
    # Article input options
    ap.add_argument("--research_data_dir", default=None, help="Path to research data directory (auto-detects articles from ABA/, Social worker/, Speech pathologist/ folders). Takes precedence over other article options.")
    
    # Article input options (mutually exclusive, only if research_data_dir not used)
    article_group = ap.add_mutually_exclusive_group()
    article_group.add_argument("--article", default=None, help="Path to paper PDF OR a PDF URL (used for all roles)")
    article_group.add_argument("--articles_config", default=None, help="JSON file mapping roles to article paths/URLs")
    
    # Individual article arguments (alternative to config file)
    ap.add_argument("--article_aba", default=None, help="Article PDF/URL for ABA Therapist role")
    ap.add_argument("--article_ssw", default=None, help="Article PDF/URL for School Social Worker role")
    ap.add_argument("--article_speech", default=None, help="Article PDF/URL for Speech Pathologist role")
    
    ap.add_argument("--out_csv", default="metrics_output.csv", help="Where to save CSV output")
    ap.add_argument("--out_json", default="metrics_output.json", help="Where to save detailed JSON output")
    ap.add_argument("--refs_json", default=None, help="Optional: JSON file with reference responses mapping")
    ap.add_argument("--show_rubric", action="store_true", help="Show detailed scoring rubric")
    args = ap.parse_args()

    # Load reference responses if provided
    reference_responses = None
    if args.refs_json:
        try:
            with open(args.refs_json, 'r') as f:
                refs_data = json.load(f)
                # Convert to dict with (testing_id, role) tuples as keys
                reference_responses = {}
                for key, value in refs_data.items():
                    if isinstance(key, str) and "|" in key:
                        test_id, role = key.split("|", 1)
                        reference_responses[(test_id.strip(), role.strip())] = value
                    else:
                        reference_responses[key] = value
        except Exception as e:
            print(f"Warning: Could not load reference responses: {e}")

    if args.show_rubric:
        print_scoring_rubric()
        print("\n" + "="*60 + "\n")

    # Determine article input format
    article_input = None
    research_data_dir = None
    
    if args.research_data_dir:
        # Use research data directory (highest priority)
        research_data_dir = args.research_data_dir
        print(f"Using research data directory: {research_data_dir}")
    elif args.articles_config:
        # Load from JSON config file
        try:
            with open(args.articles_config, 'r') as f:
                article_input = json.load(f)
            print(f"Loaded articles from config: {args.articles_config}")
        except Exception as e:
            print(f"Error loading articles config: {e}")
            return
    elif args.article_aba or args.article_ssw or args.article_speech:
        # Individual article arguments
        article_input = {}
        if args.article_aba:
            article_input["ABA Therapist"] = args.article_aba
        if args.article_ssw:
            article_input["School Social Worker"] = args.article_ssw
        if args.article_speech:
            article_input["Speech Pathologist"] = args.article_speech
        print(f"Using individual article arguments for {len(article_input)} role(s)")
    elif args.article:
        # Single article for all roles
        article_input = args.article
        print(f"Using single article for all roles: {args.article}")
    else:
        print("Warning: No article provided. Using default rubrics only.")
        article_input = None

    df, debug = evaluate(args.docx, article_input, reference_responses, research_data_dir)
    
    # Save CSV
    df.to_csv(args.out_csv, index=False)
    print(f"CSV saved to: {args.out_csv}")
    
    # Save detailed JSON
    output_json = {
        "summary": {
            "total_conversations": len(df[df["testing_id"] != "ALL"]),
            "roles_evaluated": list(df[df["testing_id"] == "ALL"]["role"].unique())
        },
        "role_summaries": debug["role_summaries"],
        "article_keywords": debug["article_keyword_hints"],
        "rubrics": debug["rubrics_used"],
        "metrics": df.to_dict('records')
    }
    
    with open(args.out_json, 'w') as f:
        json.dump(output_json, f, indent=2)
    print(f"JSON saved to: {args.out_json}")
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print("\nRole Performance Summary:")
    for role, summary in debug["role_summaries"].items():
        print(f"\n{role}:")
        for metric, value in summary.items():
            if not pd.isna(value):
                print(f"  {metric.replace('avg_', '').replace('_', ' ').title()}: {value:.3f}")
    
    print("\n" + "="*60)
    print(f"\nDetailed metrics saved to: {args.out_csv}")
    print(f"Full results with rubrics saved to: {args.out_json}")

if __name__ == "__main__":
    main()
