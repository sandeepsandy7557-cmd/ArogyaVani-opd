"""ArogyaVani OPD: zero-key voice triage with consent-based translation."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import re
import uuid

import requests
from deep_translator import GoogleTranslator
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from langdetect import detect_langs, LangDetectException, DetectorFactory
from pydantic import BaseModel, Field
from gtts import gTTS

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
RECORDS_FILE = DATA_DIR / "opd_records.json"
INDEX_FILE = ROOT / "index.html"
app = FastAPI(title="ArogyaVani OPD", version="1.0.0")
DetectorFactory.seed = 0

LANGUAGE_LABELS = {
    "te-IN": "Telugu", "hi-IN": "Hindi", "en-IN": "English", "ta-IN": "Tamil",
    "kn-IN": "Kannada", "ml-IN": "Malayalam", "bn-IN": "Bengali", "mr-IN": "Marathi",
    "gu-IN": "Gujarati", "pa-IN": "Punjabi", "or-IN": "Odia", "ur-IN": "Urdu",
    "as": "Assamese", "ar": "Arabic", "es": "Spanish", "fr": "French", "pt": "Portuguese",
    "zh-cn": "Chinese", "ja": "Japanese", "ko": "Korean", "ru": "Russian", "it": "Italian",
    "de": "German", "id": "Indonesian", "th": "Thai", "vi": "Vietnamese", "fa": "Persian",
    "ne": "Nepali", "nl": "Dutch", "pl": "Polish", "tr": "Turkish", "uk": "Ukrainian",
    "sv": "Swedish", "da": "Danish", "fi": "Finnish", "el": "Greek", "he": "Hebrew",
}
LANGUAGE_CODES = {code.split("-")[0]: code for code in LANGUAGE_LABELS}
SCRIPT_RULES = [
    ("te-IN", r"[\u0C00-\u0C7F]"), ("hi-IN", r"[\u0900-\u097F]"),
    ("ta-IN", r"[\u0B80-\u0BFF]"), ("kn-IN", r"[\u0C80-\u0CFF]"),
    ("ml-IN", r"[\u0D00-\u0D7F]"), ("bn-IN", r"[\u0980-\u09FF]"),
    ("gu-IN", r"[\u0A80-\u0AFF]"), ("pa-IN", r"[\u0A00-\u0A7F]"),
    ("or-IN", r"[\u0B00-\u0B7F]"), ("ur-IN", r"[\u0600-\u06FF]"),
]
ENGLISH_MARKERS = {"i", "we", "you", "the", "a", "an", "and", "is", "am", "are", "was", "were", "have", "has", "had", "my", "your", "no", "not", "with", "from", "this", "that", "today", "yesterday", "feel", "feeling", "sick", "need", "doctor", "medicine", "pain", "fever", "cough"}
LOCALIZED = {
    "te-IN": {"morning": "ఉదయం", "afternoon": "మధ్యాహ్నం", "night": "రాత్రి", "before": "భోజనానికి ముందు", "after": "భోజనం తర్వాత", "with": "భోజనంతో", "as_directed": "వైద్యుల సూచనల ప్రకారం"},
    "hi-IN": {"morning": "सुबह", "afternoon": "दोपहर", "night": "रात", "before": "खाने से पहले", "after": "खाने के बाद", "with": "खाने के साथ", "as_directed": "डॉक्टर के निर्देशानुसार"},
    "en-IN": {"morning": "Morning", "afternoon": "Afternoon", "night": "Night", "before": "Before food", "after": "After food", "with": "With food", "as_directed": "As directed by your clinician"},
}

# The offline fallback translates clinical concepts rather than guessing at a full sentence.
TERM_RULES = [
    ("chest pain", r"chest pain|chest hurts|ఛాతి నొప్పి|सीने में दर्द|छाती में दर्द|chati dard|chhati me dard", "chest pain"),
    ("chest discomfort", r"chest discomfort|ఛాతిలో అసౌకర్యం|सीने में तकलीफ|छाती में बेचैनी|chest me discomfort", "chest discomfort"),
    ("difficulty breathing", r"difficulty breathing|shortness of breath|breathless|ఊపిరి తీసుకోవడం కష్టం|శ్వాస తీసుకోవడంలో ఇబ్బంది|सांस लेने में दिक्कत|सांस फूल|saans lene mein takleef|saans phool", "difficulty breathing"),
    ("fever", r"fever|జ్వరం|బాగు లేదు.*జ్వరం|बुखार|तेज बुखार|तेज़ बुखार|jwaram?|bukhar|joram", "fever"),
    ("cough", r"cough|దగ్గు|खांसी|khansi|daggu", "cough"),
    ("headache", r"headache|తలనొప్పి|सिरदर्द|सिर दर्द|sir dard|talano?p?p?i", "headache"),
    ("stomach pain", r"stomach pain|abdominal pain|కడుపు నొప్పి|पेट दर्द|pet dard|kadupu noppi", "stomach pain"),
    ("vomiting", r"vomit|వాంతి|उल्टी|ulti|vanti", "vomiting"),
    ("dizziness", r"dizz|తల తిరగ|चक्कर|chakkar|tal tirag", "dizziness"),
    ("sweating", r"sweat|చెమట|पसीना|paseena|chemat", "sweating"),
    ("fainting or loss of consciousness", r"unconscious|faint|बेहोश|స్పృహ తప్ప|behosh", "loss of consciousness"),
    ("seizure", r"seizure|दौरा|ఫిట్స్|fits", "seizure"),
    ("bleeding", r"heavy bleeding|bleeding|खून बह|రక్తస్రావం", "bleeding"),
    ("high blood pressure", r"high bp|blood pressure|బీపీ|రక్తపోటు|ब्लड प्रेशर|बीपी|bp|pressure|b.p.", "blood pressure"),
    ("diabetes", r"diabetes|మధుమేహం|చక్కెర వ్యాధి|मधुमेह|शुगर|sugar|diabetic|sugar disease", "diabetes"),
]
RED_FLAG_TERMS = {"chest pain", "chest discomfort", "difficulty breathing", "loss of consciousness", "seizure", "bleeding"}


class PrescriptionItem(BaseModel):
    name: str = ""
    dose: str = ""
    time: str = "as_directed"
    food: str = "as_directed"


class TriageRequest(BaseModel):
    transcript: str = Field(min_length=1, max_length=8000)
    language: str = "en-IN"
    doctor_language: str = "en-IN"
    patient_name: str = "Guest"
    age: str = ""
    gender: str = ""
    allow_online_translation: bool = False
    prescriptions: list[PrescriptionItem] = Field(default_factory=list)


class TranslationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    source_language: str = "en-IN"
    target_language: str = "te-IN"
    source_lang: str | None = None
    target_lang: str | None = None
    allow_online_translation: bool = False


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    language: str = "te-IN"
    allow_online_translation: bool = False


def language_key(value: str) -> str:
    normalized = value.strip().lower().replace("_", "-")
    if normalized in {code.lower() for code in LANGUAGE_LABELS}:
        return next(code for code in LANGUAGE_LABELS if code.lower() == normalized)
    prefix = normalized.split("-")[0]
    if prefix in LANGUAGE_CODES:
        return LANGUAGE_CODES[prefix]
    return normalized or "en-IN"


def looks_english(text: str) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    if not words:
        return False
    hits = sum(word in ENGLISH_MARKERS for word in words)
    return (hits >= 2 and hits / len(words) >= 0.45) or (len(words) <= 2 and hits == len(words))


def detect_patient_language(text: str, selected_language: str) -> str:
    """Detect common Indian scripts from Wispr Flow's inserted transcript."""
    counts = [(code, len(re.findall(pattern, text))) for code, pattern in SCRIPT_RULES]
    detected, count = max(counts, key=lambda item: item[1], default=(selected_language, 0))
    if count:
        # Devanagari is shared by Hindi and Marathi; preserve the user's Marathi choice.
        if detected == "hi-IN" and selected_language == "mr-IN":
            return selected_language
        return detected
    if looks_english(text):
        return "en-IN"
    if len(text.strip()) >= 12:
        try:
            guesses = detect_langs(text)
            if guesses and guesses[0].prob >= 0.80:
                return language_key(guesses[0].lang)
        except LangDetectException:
            pass
    return selected_language


def translate_online(text: str, source_language: str = "auto", target_language: str = "en-IN") -> str | None:
    """Google translation through deep-translator, with time for slower connections."""
    source_code = "auto" if source_language == "auto" else source_language.split("-")[0].lower()
    target_code = target_language.split("-")[0].lower()
    pool = ThreadPoolExecutor(max_workers=1)
    future = None
    try:
        # Construct the translator inside the worker too; some provider versions
        # perform network work during initialization.
        future = pool.submit(lambda: GoogleTranslator(source=source_code, target=target_code).translate(text))
        result = future.result(timeout=20)
        return result.strip() if result and result.strip() else None
    except (FutureTimeout, Exception):
        if future:
            future.cancel()
        return None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


REVERSE_PHRASES = {
    "hi-IN": [
        ("take this tablet after food", "यह गोली भोजन के बाद लें।"),
        ("drink plenty of water", "खूब पानी पिएँ।"),
        ("get a blood test done", "खून की जाँच करवा लें।"),
        ("come back after 3 days", "3 दिन बाद वापस आएँ।"),
        ("do you have fever or body pain", "क्या आपको बुखार या शरीर में दर्द है?"),
        ("when did symptoms start and are they getting worse", "लक्षण कब शुरू हुए और क्या वे बढ़ रहे हैं?"),
        ("what makes it better or worse", "किससे आराम मिलता है या तकलीफ़ बढ़ती है?"),
        ("what medical conditions or medicines should the clinician know about", "डॉक्टर को किन बीमारियों या दवाओं के बारे में पता होना चाहिए?"),
        ("please tell me where it hurts", "कृपया बताइए कि दर्द कहाँ है।"),
        ("take this medicine as directed by your doctor", "यह दवा अपने डॉक्टर के निर्देशानुसार लें।"),
        ("fever", "बुखार"), ("cough", "खांसी"), ("chest pain", "सीने में दर्द"),
        ("chest discomfort", "सीने में तकलीफ़"), ("difficulty breathing", "सांस लेने में दिक्कत"),
        ("headache", "सिरदर्द"), ("stomach pain", "पेट दर्द"), ("vomiting", "उल्टी"),
        ("dizziness", "चक्कर"), ("sweating", "पसीना"), ("diabetes", "मधुमेह"),
        ("high blood pressure", "उच्च रक्तचाप"), ("morning", "सुबह"), ("afternoon", "दोपहर"),
        ("night", "रात"), ("before food", "खाने से पहले"), ("after food", "खाने के बाद"),
        ("with food", "खाने के साथ"),
    ],
    "te-IN": [
        ("take this tablet after food", "ఈ మాత్రను భోజనం తర్వాత తీసుకోండి."),
        ("drink plenty of water", "పుష్కలంగా నీరు త్రాగండి."),
        ("get a blood test done", "రక్త పరీక్ష చేయించుకోండి."),
        ("come back after 3 days", "3 రోజుల తర్వాత మళ్లీ రండి."),
        ("do you have fever or body pain", "మీకు జ్వరం లేదా ఒళ్లునొప్పి ఉందా?"),
        ("when did symptoms start and are they getting worse", "లక్షణాలు ఎప్పుడు మొదలయ్యాయి? అవి తీవ్రమవుతున్నాయా?"),
        ("what makes it better or worse", "ఏది ఉపశమనం ఇస్తుంది లేదా సమస్యను పెంచుతుంది?"),
        ("what medical conditions or medicines should the clinician know about", "వైద్యులకు ఏ ఆరోగ్య సమస్యలు లేదా మందుల గురించి తెలియాలి?"),
        ("please tell me where it hurts", "నొప్పి ఎక్కడ ఉందో దయచేసి చెప్పండి."),
        ("take this medicine as directed by your doctor", "వైద్యుల సూచనల ప్రకారం ఈ మందు తీసుకోండి."),
        ("fever", "జ్వరం"), ("cough", "దగ్గు"), ("chest pain", "ఛాతి నొప్పి"),
        ("chest discomfort", "ఛాతిలో అసౌకర్యం"), ("difficulty breathing", "శ్వాస తీసుకోవడంలో ఇబ్బంది"),
        ("headache", "తలనొప్పి"), ("stomach pain", "కడుపు నొప్పి"), ("vomiting", "వాంతులు"),
        ("dizziness", "తల తిరగడం"), ("sweating", "చెమటలు"), ("diabetes", "మధుమేహం"),
        ("high blood pressure", "అధిక రక్తపోటు"), ("morning", "ఉదయం"), ("afternoon", "మధ్యాహ్నం"),
        ("night", "రాత్రి"), ("before food", "భోజనానికి ముందు"), ("after food", "భోజనం తర్వాత"),
        ("with food", "భోజనంతో"),
    ],
}


def offline_translate_to_language(text: str, target_language: str) -> str:
    """Translate known clinician phrases and medical terms when the network is unavailable."""
    lowered = text.lower().strip()
    rules = REVERSE_PHRASES.get(target_language, [])
    for english, translated in rules:
        if lowered.rstrip("?.! ") == english:
            return translated + " (ऑफ़लाइन वाक्यांश; कृपया पुष्टि करें।" if target_language == "hi-IN" else translated + " (ఆఫ్‌లైన్ పదబంధం; దయచేసి నిర్ధారించండి.)"
    found = []
    remainder = lowered
    for english, translated in sorted(rules, key=lambda item: len(item[0]), reverse=True):
        if re.search(rf"\b{re.escape(english)}\b", remainder):
            found.append(translated)
            remainder = re.sub(rf"\b{re.escape(english)}\b", " ", remainder)
    if found:
        joined = ", ".join(dict.fromkeys(found))
        notice = "ऑफ़लाइन शब्द-सूची; अर्थ की पुष्टि करें।" if target_language == "hi-IN" else "ఆఫ్‌లైన్ పదజాలం; అర్థాన్ని నిర్ధారించండి."
        return f"{joined} ({notice})"
    notice = "ऑफ़लाइन शब्द-सूची में इसका अनुवाद उपलब्ध नहीं है।" if target_language == "hi-IN" else "ఆఫ్‌లైన్ పదజాలంలో ఈ అనువాదం లేదు."
    return f"{notice} English: {text}"


def translate_any(text: str, source_language: str, target_language: str, online_allowed: bool) -> tuple[str, str]:
    if source_language == target_language:
        return text, "Original language"
    if online_allowed:
        translated = translate_online(text, source_language, target_language)
        if translated:
            return translated, "Google Translate"
    if target_language == "en-IN":
        translated, _ = offline_translate(text)
    elif source_language != "en-IN":
        english_pivot, _ = offline_translate(text)
        translated = offline_translate_to_language(english_pivot, target_language)
    else:
        translated = offline_translate_to_language(text, target_language)
    return translated, "Offline medical phrasebook"


DOCTOR_OFFLINE_PHRASES = {
    "hi-IN": {
        "take this tablet after food": "यह गोली भोजन के बाद लें।",
        "drink plenty of water": "खूब पानी पिएँ।",
        "get a blood test done": "खून की जाँच करवा लें।",
        "come back after 3 days": "3 दिन बाद वापस आएँ।",
        "do you have fever or body pain": "क्या आपको बुखार या शरीर में दर्द है?",
    },
    "te-IN": {
        "take this tablet after food": "ఈ మాత్రను భోజనం తర్వాత తీసుకోండి.",
        "drink plenty of water": "పుష్కలంగా నీరు త్రాగండి.",
        "get a blood test done": "రక్త పరీక్ష చేయించుకోండి.",
        "come back after 3 days": "3 రోజుల తర్వాత మళ్లీ రండి.",
        "do you have fever or body pain": "మీకు జ్వరం లేదా ఒళ్లునొప్పి ఉందా?",
    },
}


def translate_openai(text: str, source_language: str, target_language: str) -> str | None:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    source = LANGUAGE_LABELS.get(source_language, source_language)
    target = LANGUAGE_LABELS.get(target_language, target_language)
    if not key:
        return None
    prompt = (
        f"Translate the clinician's message from {source} into {target}. Preserve the exact meaning, "
        "medicine names, doses, numbers, timing, and uncertainty. Do not add medical advice. "
        "Return only the translated message.\n\n" + text
    )
    try:
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), "messages": [{"role": "user", "content": prompt}], "temperature": 0.1},
            timeout=8,
        )
        response.raise_for_status()
        result = response.json()["choices"][0]["message"]["content"].strip()
        return result or None
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
        return None


def translate_doctor_message(text: str, source_language: str, target_language: str, online_allowed: bool) -> tuple[str, str]:
    if source_language == target_language:
        return text, "Original language"
    if online_allowed:
        translated = translate_openai(text, source_language, target_language)
        if translated:
            return translated, "OpenAI translation"
        translated = translate_online(text, source_language, target_language)
        if translated:
            return translated, "Google Translate"
    phrase_key = re.sub(r"[\s?.!,;:]+$", "", text.lower().strip())
    known_phrase = DOCTOR_OFFLINE_PHRASES.get(target_language, {}).get(phrase_key)
    if known_phrase:
        return known_phrase, "Offline doctor phrasebook"
    return offline_translate_to_language(text, target_language), "Offline medical phrasebook"


def offline_translate(text: str) -> tuple[str, list[str]]:
    found: list[str] = []
    lowered = text.lower()
    for phrase, pattern, concept in TERM_RULES:
        match = re.search(pattern, lowered, flags=re.IGNORECASE)
        if match and concept not in found:
            before = lowered[max(0, match.start() - 28):match.start()]
            if not re.search(r"(?:\bno\b|\bnot\b|\bdenies\b|\bwithout\b|नहीं|नही|नहीं है|లేదు|లేదని|కాదు)\s*$", before):
                found.append(concept)
    details = []
    if re.search(r"this morning|ఈ ఉదయం|आज सुबह|सुबह से|ఈరోజు|ఈ రోజు|today", lowered):
        details.append("symptoms started this morning/today")
    elif re.search(r"yesterday|నిన్న|कल से|कल", lowered):
        details.append("symptoms started yesterday")
    duration = re.search(r"(\d+)\s*(hours?|hrs?|గంటలు?|రోజులు?|రోజు|दिन|घंटे|घंटों)", lowered)
    if duration:
        unit = duration.group(2)
        normalized = "hours" if re.search(r"hour|hr|గంట|घंट", unit) else "days"
        details.append(f"duration reported: {duration.group(1)} {normalized}")
    score = re.search(r"(?:severity|pain|నొప్పి|दर्द|तीव्रता)?\s*(10|[1-9])\s*(?:/\s*10|out of 10|లో 10|में से 10)", lowered)
    if score:
        details.append(f"reported severity: {score.group(1)}/10")
    temperature = re.search(r"(?:temperature|తాపमान|तापमान|జ్వరం|बुखार)[^0-9]{0,16}(\d{2,3}(?:\.\d)?)", lowered)
    if temperature:
        details.append(f"reported temperature: {temperature.group(1)} (unit not confirmed)")
    if found:
        sentence = "Patient reports " + ", ".join(found)
        if details:
            sentence += "; " + "; ".join(details)
        return sentence + ". (Offline medical phrasebook; verify with the patient.)", found
    if details:
        return "Patient-reported details: " + "; ".join(details) + ". Original-language wording needs clinician review.", found
    return "Offline phrasebook could not translate this sentence. Confirm the original words with the patient before clinical use.", found


def refine_with_openai(text: str) -> str | None:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        return None
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip()
    prompt = (
        "Polish this translated patient statement into clear English for a clinician. "
        "Preserve only stated symptoms, negation, time, numbers, and uncertainty. Do not diagnose, "
        "add advice, or infer facts. Return only the translation.\n\n" + text
    )
    try:
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.1},
            timeout=3,
        )
        response.raise_for_status()
        result = response.json()["choices"][0]["message"]["content"].strip()
        return result or None
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
        return None


def translate_for_doctor(text: str, language: str, online_allowed: bool) -> tuple[str, str, list[str]]:
    if language == "en-IN" and looks_english(text):
        return text, "Original English", []
    if online_allowed:
        # Let the provider auto-detect source language so a wrong dropdown choice
        # cannot leave a non-English transcript untranslated.
        translated = translate_online(text, "auto", "en-IN")
        if translated:
            refined = refine_with_openai(translated)
            found = [concept for _, pattern, concept in TERM_RULES if re.search(pattern, translated, re.I)]
            return (refined or translated), ("OpenAI-refined Google translation" if refined else "Google Translate"), list(dict.fromkeys(found))
    fallback, found = offline_translate(text)
    return fallback, "Offline medical phrasebook", found


def build_pill_schedule(items: list[PrescriptionItem], language: str) -> list[dict[str, str]]:
    labels = LOCALIZED.get(language, LOCALIZED["en-IN"])
    result = []
    for item in items:
        if not item.name.strip():
            continue
        time_label = labels.get(item.time, labels["as_directed"])
        food_label = labels.get(item.food, labels["as_directed"])
        result.append({"name": item.name.strip(), "dose": item.dose.strip(), "time": item.time, "time_label": time_label, "food": item.food, "food_label": food_label})
    return result


def analyze_english(english: str, concepts: list[str]) -> dict:
    lowered = english.lower()
    matched = list(concepts)
    for _, pattern, concept in TERM_RULES:
        if re.search(pattern, lowered, re.I) and concept not in matched:
            matched.append(concept)
    red_flags = [item for item in matched if item in RED_FLAG_TERMS and not re.search(rf"\b(no|not|denies|without)\b.{{0,35}}\b{re.escape(flag)}\b", lowered)]
    if red_flags:
        urgency = "CRITICAL RED"
        action = "Immediate clinician review; follow the clinic's emergency escalation process."
    elif "fever" in matched and ("severe" in lowered or re.search(r"\b(102|103|104|105)\b", lowered)):
        urgency = "URGENT YELLOW"
        action = "Prompt clinician assessment; confirm temperature, hydration, and associated symptoms."
    elif any(word in lowered for word in ("severe", "persistent", "worsening", "very high")) or any(x in matched for x in ("vomiting", "dizziness")):
        urgency = "URGENT YELLOW"
        action = "Timely clinician assessment; confirm severity and relevant vital signs."
    else:
        urgency = "ROUTINE GREEN"
        action = "Routine clinician review; verify the history and vital signs."
    complaint = ", ".join(matched) if matched else "Not confidently detected; clarify with patient"
    duration = "Reported duration needs confirmation"
    duration_match = re.search(r"(today|this morning|yesterday|\d+\s*(?:hours?|days?|weeks?))", lowered)
    if duration_match:
        duration = duration_match.group(0)
    severity = "Not stated"
    severity_match = re.search(r"(?:severity|pain|reported severity)[^\d]{0,20}(\d{1,2}\s*/\s*10|severe|mild|moderate)", lowered)
    if severity_match:
        severity = severity_match.group(1)
    summary = {
        "chief_complaint": complaint,
        "duration": duration,
        "severity": severity,
        "triage_action": action,
        "clinician_review_required": True,
    }
    return {"urgency": urgency, "red_flags": red_flags, "clinical_summary": summary}


def clean_record_store() -> list[dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        value = json.loads(RECORDS_FILE.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else []
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


def write_records(records: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = RECORDS_FILE.with_suffix(".tmp")
    temp_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_file.replace(RECORDS_FILE)


def handoff_markdown(record: dict) -> str:
    patient = record.get("patient_name") or "Guest"
    summary = record.get("clinical_summary", {})
    prescriptions = record.get("prescription_english", [])
    meds = "\n".join(f"- {m.get('name', '')}: {m.get('dose', '')}; {m.get('time', '')}; {m.get('food', '')}" for m in prescriptions) or "- No prescription entered; clinician to complete if appropriate."
    vitals = "\n".join(f"- {item.get('name')}: {item.get('value')}" for item in record.get("vitals_checklist", [])) or "- Not recorded"
    followups = "\n".join(f"- {item}" for item in record.get("follow_up_questions", [])) or "- Confirm history with the patient."
    sections = [
        f"# OPD Clinical Handoff — {patient}",
        f"- Encounter: {record.get('created_at', '')}\n- Age: {record.get('age') or 'Not provided'}\n- Gender: {record.get('gender') or 'Not provided'}\n- Patient language: {record.get('detected_language', 'Unknown')}\n- Urgency: {record.get('urgency', 'Not assessed')}",
        f"## Patient's original words\n{record.get('original_transcript', '')}",
        f"## English translation for clinician\n{record.get('english_translation', '')}",
        f"## Patient-facing doctor translation ({record.get('language_code', 'patient language')})\n{record.get('doctor_translation', '')}",
        f"## Doctor's spoken words\n{record.get('doctor_spoken_text', 'Not recorded')}",
        f"## Doctor-to-patient translation\n{record.get('doctor_spoken_translation', 'Not recorded')}",
        f"## Clinical summary\n- Chief complaint: {summary.get('chief_complaint', '')}\n- Duration: {summary.get('duration', '')}\n- Severity: {summary.get('severity', '')}\n- Triage action: {summary.get('triage_action', '')}",
        f"## Red flags\n{', '.join(record.get('red_flags', [])) or 'None detected by phrase rules; clinician review required.'}",
        f"## Vitals checklist\n{vitals}",
        f"## Follow-up questions\n{followups}",
        f"## Clinician-entered prescription\n{meds}",
        "_Prototype decision support only. Confirm all details with the patient and clinician._",
    ]
    return "\n\n".join(sections)


def notion_push(markdown: str, title: str) -> str | None:
    token = os.getenv("NOTION_API_KEY", "").strip()
    database_id = os.getenv("NOTION_DATABASE_ID", "").strip()
    if not token or not database_id:
        return None
    headers = {"Authorization": f"Bearer {token}", "Notion-Version": "2026-03-11", "Content-Type": "application/json"}
    try:
        database = requests.get(f"https://api.notion.com/v1/databases/{database_id}", headers=headers, timeout=6)
        database.raise_for_status()
        data_sources = database.json().get("data_sources", [])
        if not data_sources:
            return None
        source_id = data_sources[0]["id"]
        source = requests.get(f"https://api.notion.com/v1/data_sources/{source_id}", headers=headers, timeout=6)
        source.raise_for_status()
        properties = source.json().get("properties", {})
        title_property = next((name for name, value in properties.items() if value.get("type") == "title"), None)
        if not title_property:
            return None
        children = []
        for line in markdown.splitlines():
            clean = re.sub(r"^#{1,3}\s*|^[-*]\s*|^_+|_+$", "", line).strip()
            if not clean:
                continue
            children.append({"object": "block", "type": "paragraph", "paragraph": {"rich_text": [{"type": "text", "text": {"content": clean[:2000]}}]}})
        body = {
            "parent": {"type": "data_source_id", "data_source_id": source_id},
            "properties": {title_property: {"title": [{"type": "text", "text": {"content": title[:200]}}]}},
            "children": children[:100],
        }
        response = requests.post("https://api.notion.com/v1/pages", headers=headers, json=body, timeout=8)
        response.raise_for_status()
        return response.json().get("url")
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
        return None


@app.get("/")
def index():
    return FileResponse(INDEX_FILE)


@app.get("/health")
def health():
    return {"ok": True, "translation": "consent-based online + offline fallback", "records": len(clean_record_store())}


@app.post("/api/triage")
def triage(payload: TriageRequest):
    selected_language = language_key(payload.language)
    doctor_language = language_key(payload.doctor_language)
    original = payload.transcript.strip()
    if not original:
        raise HTTPException(status_code=400, detail="Transcript is required.")
    language = detect_patient_language(original, selected_language)
    english, translation_method, concepts = translate_for_doctor(original, language, payload.allow_online_translation)
    doctor_translation, doctor_translation_method = translate_any(english, "en-IN", doctor_language, payload.allow_online_translation)
    if doctor_language == "en-IN":
        doctor_translation_method = translation_method
    analysis = analyze_english(english, concepts)
    prescription_english = [item.model_dump() for item in payload.prescriptions if item.name.strip()]
    schedule_language = selected_language if selected_language in LOCALIZED else "en-IN"
    schedule = build_pill_schedule(payload.prescriptions, schedule_language)
    return {
        "original_transcript": original,
        "detected_language": LANGUAGE_LABELS.get(language, language.upper()),
        "language_code": language,
        "schedule_language_code": schedule_language,
        "english_translation": english,
        "doctor_translation": doctor_translation,
        "doctor_language": doctor_language,
        "doctor_translation_method": doctor_translation_method,
        "translation_method": translation_method,
        "urgency": analysis["urgency"],
        "red_flags": analysis["red_flags"],
        "clinical_summary": analysis["clinical_summary"],
        "vitals_checklist": [{"name": name, "value": "Not recorded"} for name in ("Blood pressure", "Temperature", "Pulse", "Respiratory rate", "SpO₂")],
        "follow_up_questions": ["When did this start, and is it getting worse?", "What makes it better or worse?", "What medical conditions or medicines should the clinician know about?"],
        "prescription_english": prescription_english,
        "patient_pill_schedule": schedule,
        "patient_name": payload.patient_name.strip() or "Guest",
        "age": payload.age,
        "gender": payload.gender,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "id": str(uuid.uuid4()),
    }


@app.post("/api/translate")
def translate_turn(payload: TranslationRequest):
    source = language_key(payload.source_lang or payload.source_language)
    target = language_key(payload.target_lang or payload.target_language)
    translated, method = translate_doctor_message(payload.text.strip(), source, target, payload.allow_online_translation)
    return {"translated_text": translated, "source_language": source, "target_language": target, "translation_method": method}


@app.post("/api/speech")
def synthesize_speech(payload: SpeechRequest):
    """Provide a Telugu/Hindi voice when the user's browser has no local voice installed."""
    if not payload.allow_online_translation:
        raise HTTPException(status_code=403, detail="Online voice playback requires patient consent.")
    language = language_key(payload.language)
    language_code = {"te-IN": "te", "hi-IN": "hi", "en-IN": "en"}[language]
    try:
        audio = BytesIO()
        gTTS(text=payload.text.strip(), lang=language_code, timeout=10).write_to_fp(audio)
        audio.seek(0)
        return StreamingResponse(audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Online voice playback is temporarily unavailable. Check the connection or install the language voice in the browser.") from exc


@app.post("/api/export-notion")
def export_notion(payload: dict):
    record = payload.get("encounter") or payload
    if not isinstance(record, dict) or not record.get("original_transcript"):
        raise HTTPException(status_code=400, detail="Analyze an encounter before exporting it.")
    record = dict(record)
    record.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    record.setdefault("id", str(uuid.uuid4()))
    records = clean_record_store()
    if not any(item.get("id") == record["id"] for item in records):
        records.insert(0, record)
    write_records(records[:500])
    markdown = handoff_markdown(record)
    notion_url = notion_push(markdown, f"OPD Handoff — {record.get('patient_name') or 'Guest'}")
    return {"saved": True, "markdown": markdown, "download_name": f"opd-handoff-{record['id'][:8]}.md", "notion_url": notion_url, "message": "Saved to the local OPD log and formatted for Notion." if not notion_url else "Saved to the local OPD log and sent to Notion."}


@app.get("/api/records")
def get_records():
    return {"records": clean_record_store()}
