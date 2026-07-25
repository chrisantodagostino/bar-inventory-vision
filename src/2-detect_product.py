"""Standalone product-identification pipeline with OCR, DB matching, and Gemini fallback."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
import cv2
from pathlib import Path
from typing import Any

import cv2
from dotenv import find_dotenv, load_dotenv
import google.generativeai as genai
from paddleocr import PaddleOCR
from PIL import Image
from rapidfuzz import fuzz, process

from src.database.db_manager import init_db, save_llm_discovered_product, search_master_products


_cwd = Path.cwd()
PROJECT_ROOT = _cwd if (_cwd / "src").exists() else _cwd.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

load_dotenv(find_dotenv())

DB_PATH = PROJECT_ROOT / "data" / "processed" / "product_lookup.sqlite"
MATCH_ENABLED = True
MATCH_LIMIT = 20
MATCH_MIN_SCORE = 50.0
MATCH_INVENTORY_THRESHOLD = 70

OCR_TEXT_REC_SCORE_THRESH = 0.20
OCR_TEXT_DET_BOX_THRESH = 0.50
OCR_TEXT_DET_UNCLIP_RATIO = 1.7
OCR_TEXT_RECOGNITION_BATCH_SIZE = 6

GEMINI_MODEL = "gemini-3.1-flash-lite"

GENERIC_TOKENS = {
    "the", "and", "for", "with", "of", "a", "an",
    "old", "years", "year", "bottle", "drink", "liquor",
    "zero", "calorie", "calories", "fl", "oz", "ml", "pt",
    "hecho", "en", "amatitan", "jalisco", "mexico", "vol", "cont", "ne", "l",
    "com", "mx", "ac", "agave", "azul", "h", "c", "n", "go", "no",
}

SPIRIT_HINTS = {
    "whiskey", "whisky", "bourbon", "scotch", "rye", "irish",
    "tequila", "mezcal", "raicilla", "sotol",
    "rum", "rhum", "cachaca",
    "vodka", "gin",
    "brandy", "cognac", "armagnac", "calvados",
    "liqueur", "amaro", "aperitivo", "cordial",
    "vermouth", "sake", "soju",
}

LIQUOR_TYPE_HINTS = {
    "bourbon": "whiskey", "scotch": "whisky", "singlemalt": "whisky",
    "singlebarrel": "whiskey", "straight": "whiskey", "rye": "whiskey",
    "irish": "whiskey", "tennessee": "whiskey", "mezcal": "mezcal",
    "tequila": "tequila", "reposado": "reposado", "anejo": "anejo",
    "joven": "joven", "blanco": "blanco", "plata": "blanco", "silver": "blanco",
    "rosa": "rosa", "rose": "rosa", "rhum": "rum", "agricole": "rum",
    "cachaca": "rum", "cognac": "brandy", "armagnac": "brandy", "calvados": "brandy",
}

DESCRIPTOR_HINTS = {
    "blanco", "reposado", "anejo", "joven", "rosa",
    "silver", "gold", "extra", "ultra", "reserve", "reserva",
    "single", "double", "barrel", "smallbatch",
}

QUERY_NOISE_TOKENS = {
    "hecho", "en", "amatitan", "jalisco", "mexico", "cont", "ne", "vol", "ac",
    "barcode", "proof", "bottle", "liquor", "drink", "ml", "oz",
}

HINT_FUZZY_MATCH_THRESHOLD = 83
HINT_VOCAB = (
    set(SPIRIT_HINTS) | set(DESCRIPTOR_HINTS) |
    set(LIQUOR_TYPE_HINTS.keys()) | set(LIQUOR_TYPE_HINTS.values())
)

_OCR_INSTANCE: PaddleOCR | None = None
_GEMINI_CONFIGURED = False


def get_ocr() -> PaddleOCR:
    """Lazily initialize and return OCR model instance."""
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        _OCR_INSTANCE = PaddleOCR(
            text_rec_score_thresh=OCR_TEXT_REC_SCORE_THRESH,
            text_det_box_thresh=OCR_TEXT_DET_BOX_THRESH,
            text_det_unclip_ratio=OCR_TEXT_DET_UNCLIP_RATIO,
            text_recognition_batch_size=OCR_TEXT_RECOGNITION_BATCH_SIZE,
        )
    return _OCR_INSTANCE


def configure_gemini() -> None:
    """Configure Gemini SDK once using GEMINI_API_KEY from environment."""
    global _GEMINI_CONFIGURED
    if _GEMINI_CONFIGURED:
        return
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in environment")
    genai.configure(api_key=api_key)
    _GEMINI_CONFIGURED = True


def normalize_text(text: str) -> str:
    """Normalize free-form text into lowercase alphanumeric words separated by spaces."""
    normalized = unicodedata.normalize("NFKC", str(text).lower())
    return re.sub(r"[\W_]+", " ", normalized, flags=re.UNICODE).strip()


def normalize_token(token: str) -> str:
    """Normalize one token by lowercasing and removing non-alphanumeric separators."""
    normalized = unicodedata.normalize("NFKC", str(token).lower())
    return re.sub(r"[\W_]+", "", normalized, flags=re.UNICODE)


def unique_preserve_order(items):
    """Return unique non-empty values while preserving the original order."""
    seen = set()
    result = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


def preprocess_image_for_ocr(image_path: str):
    """Create a contrast-enhanced image variant to improve OCR label extraction."""
    image = cv2.imread(image_path)
    if image is None:
        return None
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    denoised = cv2.fastNlMeansDenoisingColored(enhanced, None, 5, 5, 7, 21)
    sharpen_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    sharpened = cv2.addWeighted(
        denoised, 1.25, cv2.GaussianBlur(denoised, (0, 0), 1.0), -0.25, 0
    )
    return cv2.morphologyEx(sharpened, cv2.MORPH_CLOSE, sharpen_kernel)


def collect_ocr_items(result, min_confidence=0.3):
    """Extract OCR text, confidence, and polygon area metadata from PaddleOCR output."""
    items = []
    if not result or len(result) == 0:
        return items
    prediction_data = result[0]
    if not isinstance(prediction_data, dict):
        return items
    rec_texts = prediction_data.get("rec_texts", [])
    rec_scores = prediction_data.get("rec_scores", [])
    rec_polys = prediction_data.get("rec_polys", [])
    for idx, (text, confidence) in enumerate(zip(rec_texts, rec_scores)):
        if not text or confidence is None or confidence < min_confidence:
            continue
        area = 0.0
        if idx < len(rec_polys):
            poly = rec_polys[idx]
            try:
                xs = [float(point[0]) for point in poly]
                ys = [float(point[1]) for point in poly]
                area = max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))
            except Exception:
                pass
        items.append({"text": str(text).lower().strip(), "score": float(confidence), "area": area})
    return items


def extract_valid_token_parts(text: str):
    """Split text into token parts and keep only plausible OCR words and numeric chunks."""
    cleaned = normalize_text(text)
    if not cleaned:
        return []
    parts = []
    for part in cleaned.split():
        if len(part) <= 1 and not part.isdigit():
            continue
        if len(part) > 24:
            continue
        if not any(ch.isalpha() for ch in part) and not part.isdigit():
            continue
        parts.append(part)
    return parts


def resolve_hint_token(token: str):
    """Map a token to a canonical spirit hint using exact and fuzzy vocabulary matching."""
    token_norm = normalize_token(token)
    if not token_norm:
        return "", {"strategy": "dropped"}
    if len(token_norm) < 4 or not token_norm.isalpha() or token_norm in GENERIC_TOKENS:
        return token_norm, {"strategy": "none"}
    if token_norm in LIQUOR_TYPE_HINTS:
        canonical = LIQUOR_TYPE_HINTS[token_norm]
        return canonical, {"strategy": "alias", "from": token_norm, "to": canonical}
    if token_norm in SPIRIT_HINTS or token_norm in DESCRIPTOR_HINTS:
        canonical = LIQUOR_TYPE_HINTS.get(token_norm, token_norm)
        return canonical, {"strategy": "exact_hint", "from": token_norm, "to": canonical}
    best_match = process.extractOne(token_norm, list(HINT_VOCAB), scorer=fuzz.ratio)
    if best_match and best_match[1] >= HINT_FUZZY_MATCH_THRESHOLD:
        matched_token = best_match[0]
        canonical = LIQUOR_TYPE_HINTS.get(matched_token, matched_token)
        return canonical, {"strategy": "fuzzy_hint", "from": token_norm, "to": canonical}
    return token_norm, {"strategy": "none"}


def apply_liquor_type_hints(tokens):
    """Resolve a list of tokens into canonical liquor-type hints for downstream matching."""
    normalized_tokens = []
    for token in tokens:
        resolved, _ = resolve_hint_token(token)
        if resolved:
            normalized_tokens.append(resolved)
    return normalized_tokens, {}


def filter_ocr_tokens(tokens, confidences, spatial_meta=None):
    """Filter OCR tokens by confidence and area, with a relaxed fallback when strict filtering is empty."""
    if not tokens:
        return []
    areas = [meta.get("area", 0.0) for meta in (spatial_meta or []) if isinstance(meta, dict)]
    median_area = float(sorted(areas)[len(areas) // 2]) if areas else 0.0
    filtered = []
    seen = set()
    for index, (token, confidence) in enumerate(zip(tokens, confidences)):
        if not token or confidence is None or confidence < 0.35:
            continue
        area = 0.0
        if spatial_meta and index < len(spatial_meta) and isinstance(spatial_meta[index], dict):
            area = float(spatial_meta[index].get("area", 0.0))
        if median_area > 0 and area < (0.12 * median_area) and confidence < 0.70:
            continue
        for part in extract_valid_token_parts(token):
            if part in seen:
                continue
            filtered.append(part)
            seen.add(part)
    if filtered:
        return filtered
    relaxed = []
    relaxed_seen = set()
    for token in tokens:
        for part in extract_valid_token_parts(token):
            if part in relaxed_seen:
                continue
            relaxed.append(part)
            relaxed_seen.add(part)
    return relaxed


def sanitize_label(text: str) -> str:
    """Lowercase and strip labels down to alphanumeric words with normalized whitespace."""
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", str(text).lower()).strip()
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_output_label(text: str, max_words: int = 8) -> str:
    """Normalize output labels by removing generic tokens, duplicates, and extra words."""
    cleaned = sanitize_label(text)
    words = []
    seen = set()
    for word in cleaned.split():
        if not word or word in GENERIC_TOKENS or word in seen:
            continue
        seen.add(word)
        words.append(word)
        if len(words) >= max_words:
            break
    return " ".join(words).strip()


def _build_registry_query_tokens(tokens):
    """Build clean, deduplicated tokens suitable for searching the product registry."""
    query_tokens = []
    for token in tokens:
        normalized = normalize_token(token)
        if not normalized or len(normalized) < 3:
            continue
        if normalized in GENERIC_TOKENS or normalized in QUERY_NOISE_TOKENS:
            continue
        if normalized.isdigit() and len(normalized) < 4:
            continue
        query_tokens.append(normalized)
    return unique_preserve_order(query_tokens)


def query_registry(tokens, limit=20):
    """Query the product registry and return normalized candidate records for scoring."""
    if not MATCH_ENABLED:
        return []
    query_tokens = _build_registry_query_tokens(tokens)
    if not query_tokens:
        return []
    query_text = " ".join(query_tokens[:12])
    rows = search_master_products(
        query_text=query_text,
        limit=min(int(limit), int(MATCH_LIMIT)),
        db_path=DB_PATH,
    )
    normalized = []
    for row in rows:
        product_name = normalize_output_label(row.get("item_description", ""), max_words=12)
        brand_name = normalize_output_label(row.get("brand_name", ""), max_words=6)
        fanciful_name = normalize_output_label(row.get("fanciful_name", ""), max_words=8)
        class_type = normalize_output_label(row.get("class_type", ""), max_words=4)
        token_blob = normalize_text(" ".join([product_name, brand_name, fanciful_name, class_type]))
        normalized.append({
            "product_name": product_name,
            "brand_name": brand_name,
            "fanciful_name": fanciful_name,
            "class_type": class_type,
            "token_blob": token_blob,
        })
    return normalized


def score_registry_candidate(candidate, hinted_tokens):
    """Score a registry candidate against OCR hints using weighted fuzzy matching signals."""
    candidate_name = normalize_output_label(candidate.get("product_name", ""), max_words=12)
    candidate_brand = normalize_output_label(candidate.get("brand_name", ""), max_words=6)
    candidate_class = normalize_output_label(candidate.get("class_type", ""), max_words=4)
    candidate_blob = normalize_text(candidate.get("token_blob", ""))
    hinted_text = normalize_text(" ".join(hinted_tokens))
    hinted_tokens_set = set(hinted_tokens)

    if not candidate_name:
        return 0.0

    name_token_set = fuzz.token_set_ratio(hinted_text, candidate_name) / 100.0
    name_partial = fuzz.partial_ratio(hinted_text, candidate_name) / 100.0
    name_similarity = max(name_token_set, name_partial * 0.9)

    brand_score = 0.0
    if candidate_brand:
        brand_token_set = fuzz.token_set_ratio(hinted_text, candidate_brand) / 100.0
        brand_partial = fuzz.partial_ratio(hinted_text, candidate_brand) / 100.0
        brand_score = max(brand_token_set, brand_partial * 0.85)

    class_score = 0.0
    if candidate_class and hinted_tokens_set:
        class_tokens = set(candidate_class.split())
        class_match = len(class_tokens & hinted_tokens_set) / len(class_tokens) if class_tokens else 0.0
        class_score = class_match

    blob_similarity = fuzz.token_set_ratio(hinted_text, candidate_blob) / 100.0

    candidate_tokens = set(candidate_blob.split())
    exact_overlap = 0.0
    if candidate_tokens:
        exact_overlap = len(candidate_tokens & hinted_tokens_set) / len(candidate_tokens)

    partial_token_overlap = 0.0
    if candidate_tokens and hinted_tokens_set:
        partial_matches = 0
        for cand_token in candidate_tokens:
            for hint_token in hinted_tokens_set:
                if len(cand_token) > 3 and len(hint_token) > 3:
                    if fuzz.ratio(cand_token, hint_token) >= 80:
                        partial_matches += 1
                        break
        partial_token_overlap = partial_matches / len(candidate_tokens) if candidate_tokens else 0.0

    token_overlap = max(exact_overlap, partial_token_overlap * 0.95)

    final_score = (
        0.50 * name_similarity +
        0.15 * brand_score +
        0.20 * blob_similarity +
        0.10 * token_overlap +
        0.05 * class_score
    )

    return final_score


def match_product(hinted_tokens, raw_tokens=None):
    """Match OCR tokens to a registry product and return the best candidate plus top alternatives."""
    candidates = query_registry(hinted_tokens, limit=MATCH_LIMIT)

    if not candidates and raw_tokens:
        candidates = query_registry(raw_tokens, limit=MATCH_LIMIT)

    if not candidates:
        return None, []

    scored = []
    for candidate in candidates:
        score_hinted = score_registry_candidate(candidate, hinted_tokens)
        score_raw = score_registry_candidate(candidate, raw_tokens) if raw_tokens else 0.0
        final_score = max(score_hinted, score_raw)
        enriched = dict(candidate)
        enriched["score"] = round(final_score * 100.0, 2)
        enriched["score_hinted"] = round(score_hinted * 100.0, 2)
        enriched["score_raw"] = round(score_raw * 100.0, 2)
        scored.append(enriched)

    scored.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    best = scored[0] if scored else None

    if best and best.get("score", 0.0) >= MATCH_MIN_SCORE:
        return best, scored[:10]
    return None, scored[:10]


def find_existing_match(text: str, inventory_items, threshold=70):
    """Find the best fuzzy inventory match for a text string above a score threshold."""
    if not inventory_items:
        return None
    normalized_text = normalize_text(text)
    if not normalized_text:
        return None
    catalog_pairs = [(item, normalize_text(item)) for item in inventory_items]
    matches = process.extract(
        normalized_text,
        [normalized for _, normalized in catalog_pairs],
        scorer=fuzz.token_set_ratio,
        limit=1,
    )
    if not matches:
        return None
    _, score, index = matches[0]
    if score >= threshold:
        return catalog_pairs[index][0]
    return None


def try_match_inventory_from_tokens(raw_tokens, hinted_tokens, inventory_items, threshold=None):
    """Attempt inventory matching with hinted tokens first, then fallback to raw OCR tokens."""
    if not inventory_items:
        return None, 0.0
    if threshold is None:
        threshold = MATCH_INVENTORY_THRESHOLD

    hinted_text = normalize_text(" ".join(hinted_tokens))
    if hinted_text:
        best_match = find_existing_match(hinted_text, inventory_items, threshold=threshold)
        if best_match:
            match_score = fuzz.token_set_ratio(hinted_text, normalize_text(best_match)) / 100.0
            return best_match, match_score

    raw_text = normalize_text(" ".join(raw_tokens))
    if raw_text and raw_text != hinted_text:
        best_match = find_existing_match(raw_text, inventory_items, threshold=threshold - 5)
        if best_match:
            match_score = fuzz.token_set_ratio(raw_text, normalize_text(best_match)) / 100.0
            return best_match, match_score

    return None, 0.0


def identify_with_gemini(pil_image: Image.Image) -> dict[str, Any]:
    """Call Gemini to identify bottle details and parse a strict JSON response payload."""
    configure_gemini()

    reduced_image = pil_image.copy()
    reduced_image.thumbnail((768, 768), Image.Resampling.LANCZOS)

    model = genai.GenerativeModel(GEMINI_MODEL)
    prompt = """Analyze this bottle image and extract the official product name.

Look for:
1. The brand/producer name
2. The product/spirit/wine name
3. Any vintage year if applicable
4. Product type (e.g., tequila, whiskey, wine, vodka, etc.)

Return ONLY a JSON object with the following format:
{
    "product_name": "Official product name",
    "brand": "Brand name",
    "product_type": "Type of product",
    "vintage": "Year if applicable, or null",
    "confidence": "high/medium/low"
}"""
    response = model.generate_content([prompt, reduced_image])
    try:
        response_text = response.text
        start_idx = response_text.find("{")
        end_idx = response_text.rfind("}") + 1
        return json.loads(response_text[start_idx:end_idx])
    except (json.JSONDecodeError, ValueError) as exc:
        return {"product_name": response.text, "error": f"Could not parse JSON: {exc}"}


def extract_tokens_from_image(image_path: str, min_confidence: float = 0.3):
    """Run image preprocessing + OCR + token cleanup and return structured token state."""
    pil_image = Image.open(image_path)
    preprocessed = preprocess_image_for_ocr(image_path)
    if preprocessed is None:
        raise ValueError(f"Could not read image at: {image_path}")

    ocr_result = get_ocr().predict(preprocessed)
    ocr_items = collect_ocr_items(ocr_result, min_confidence=min_confidence)
    raw_tokens = [item["text"] for item in ocr_items]
    confidences = [item["score"] for item in ocr_items]
    filtered_tokens = filter_ocr_tokens(raw_tokens, confidences, ocr_items)
    hinted_tokens, _ = apply_liquor_type_hints(
        [normalize_token(token) for token in filtered_tokens if normalize_token(token)]
    )

    return {
        "pil_image": pil_image,
        "raw_tokens": raw_tokens,
        "filtered_tokens": filtered_tokens,
        "hinted_tokens": hinted_tokens,
        "ocr_items": ocr_items,
    }


def resolve_product_info(raw_tokens, hinted_tokens, pil_image, inventory_items):
    """Resolve product metadata via inventory match, DB match, then Gemini fallback."""
    diagnostics = {
        "path": None,
        "inventory_score": 0.0,
        "db_top_score": 0.0,
        "db_scores": None,
        "gemini_error": None,
        "db_saved": None,
    }

    inventory_match, inventory_score = try_match_inventory_from_tokens(
        raw_tokens,
        hinted_tokens,
        inventory_items,
    )
    if inventory_match:
        diagnostics["path"] = "inventory"
        diagnostics["inventory_score"] = inventory_score * 100.0
        return {
            "product_name": inventory_match,
            "brand": "",
            "product_type": "",
            "vintage": None,
            "confidence": "high",
            "source": "inventory",
        }, diagnostics

    db_match, candidates = match_product(hinted_tokens, raw_tokens=raw_tokens)
    if db_match:
        diagnostics["path"] = "database"
        diagnostics["db_top_score"] = db_match.get("score", 0.0)
        diagnostics["db_scores"] = {
            "score": db_match.get("score", 0.0),
            "score_hinted": db_match.get("score_hinted", 0.0),
            "score_raw": db_match.get("score_raw", 0.0),
        }
        return {
            "product_name": db_match.get("product_name") or db_match.get("item_description", ""),
            "brand": db_match.get("brand_name", ""),
            "product_type": db_match.get("class_type", ""),
            "vintage": None,
            "confidence": "high",
            "source": "database",
        }, diagnostics

    diagnostics["db_top_score"] = candidates[0].get("score", 0.0) if candidates else 0.0

    try:
        gemini_result = identify_with_gemini(pil_image)
        if "error" in gemini_result:
            diagnostics["path"] = "gemini_error"
            diagnostics["gemini_error"] = gemini_result.get("error")
            return None, diagnostics

        saved = save_llm_discovered_product(
            canonical_name=gemini_result.get("product_name", ""),
            brand_name=gemini_result.get("brand", ""),
            class_type=gemini_result.get("product_type", ""),
            db_path=DB_PATH,
        )
        diagnostics["path"] = "gemini"
        diagnostics["db_saved"] = bool(saved)
        return {**gemini_result, "source": "gemini"}, diagnostics
    except Exception as exc:
        diagnostics["path"] = "gemini_exception"
        diagnostics["gemini_error"] = str(exc)
        return None, diagnostics


def run_identification_pipeline(image_path: str, inventory_items: list[str] | None = None):
    """Execute the full identify pipeline and return product output plus diagnostics."""
    if inventory_items is None:
        inventory_items = []

    init_db(db_path=DB_PATH)

    token_state = extract_tokens_from_image(image_path=image_path, min_confidence=0.3)
    product_info, diagnostics = resolve_product_info(
        raw_tokens=token_state["raw_tokens"],
        hinted_tokens=token_state["hinted_tokens"],
        pil_image=token_state["pil_image"],
        inventory_items=inventory_items,
    )

    inventory_event = None
    if product_info:
        name = product_info.get("product_name", "").strip()
        if name:
            existing = find_existing_match(name, inventory_items, threshold=MATCH_INVENTORY_THRESHOLD)
            if not existing:
                inventory_items.append(name)
                inventory_event = {"action": "added", "name": name}
            else:
                inventory_event = {"action": "exists", "name": existing}

    return {
        "product_info": product_info,
        "inventory_event": inventory_event,
        "diagnostics": diagnostics,
        **token_state,
    }


def summarize_result(result: dict[str, Any]) -> dict[str, Any]:
    """Create a compact response suitable for app/API output."""
    product_info = result.get("product_info") or {}
    diagnostics = result.get("diagnostics") or {}

    source = product_info.get("source")
    path = diagnostics.get("path")
    added_to_db = source == "gemini" and diagnostics.get("db_saved") is True
    matched_db = source == "database"

    if product_info.get("product_name"):
        if matched_db:
            status = "matched_database"
            message = f"Matched product in database: {product_info.get('product_name')}"
        elif added_to_db:
            status = "added_via_gemini"
            message = f"Not matched in database. Added new product: {product_info.get('product_name')}"
        elif source == "gemini":
            status = "gemini_identified_existing"
            message = f"Not matched in database. Gemini identified existing product: {product_info.get('product_name')}"
        else:
            status = "matched_inventory"
            message = f"Matched product: {product_info.get('product_name')}"
    else:
        status = "unresolved"
        if path in {"gemini_error", "gemini_exception"}:
            message = f"Could not identify product. Gemini error: {diagnostics.get('gemini_error')}"
        else:
            message = "Could not identify product."

    return {
        "status": status,
        "message": message,
        "product_name": product_info.get("product_name"),
        "source": source,
        "matched_from_database": matched_db,
        "added_to_database": added_to_db,
        "diagnostics": diagnostics,
    }


def build_argument_parser() -> argparse.ArgumentParser:
    """Build CLI parser for one-image product identification."""
    parser = argparse.ArgumentParser(description="Identify a product from a bottle image")
    parser.add_argument("image_path", help="Path to cropped bottle image")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_argument_parser()
    args = parser.parse_args()

    result = run_identification_pipeline(image_path=args.image_path)
    summary = summarize_result(result)

    indent = 2 if args.pretty else None
    print(json.dumps(summary, indent=indent, ensure_ascii=True))


if __name__ == "__main__":
    main()
