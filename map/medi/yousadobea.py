# -*- coding: utf-8 -*-
"""
yousadobea_contextual.py
- medi_posts.db 게시글 로드
- TF-IDF로 후보군 축소
- 주제(내용) 필터로 오탐 제거
- Sentence-BERT 임베딩으로 최종 유사도 계산
- 도배글 / 유사글 판정
"""

import sqlite3
import re
import unicodedata
import os
import tempfile
from typing import List, Dict, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ======================
# 설정
# ======================
MODEL_NAME = "all-MiniLM-L6-v2"
MODEL = SentenceTransformer(MODEL_NAME, device="cuda")

OUTPUT_HTML = "yousado_results_contextual.html"

SIMILAR_THRESHOLD = 0.80 # 유사도
SPAM_THRESHOLD = 1.0   # 도배글

MAX_LEN = 200
TOP_K = 200

# joblib 임시 경로 (한글 경로 문제 방지)
tmp_dir = tempfile.gettempdir()
os.environ["JOBLIB_TEMP_FOLDER"] = tmp_dir

# ======================
# 텍스트 정규화
# ======================
def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()

    # 감정/기호 제거
    text = re.sub(r"[ㅋㅎㅠㅜ]+", " ", text)
    text = re.sub(r"[^\w가-힣\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text[:MAX_LEN]

# ======================
# 핵심 키워드(주제 앵커) 추출
# ======================
def extract_keywords(text: str) -> set:
    text = normalize_text(text)
    tokens = re.findall(r"[가-힣a-zA-Z]{2,}", text)

    stopwords = {
        "오늘","다들","진짜","너무","완전","최고",
        "합니다","있어요","있는","하고","이다",
        "같은","이런","저런","그냥","정말"
    }
    return set(t for t in tokens if t not in stopwords)

def topic_overlap(p1: Dict, p2: Dict, min_common: int = 1) -> bool:
    k1 = extract_keywords(p1["content"])
    k2 = extract_keywords(p2["content"])
    return len(k1 & k2) >= min_common

# ======================
# DB 로드
# ======================
def load_posts(db_path: str = "medi_posts.db") -> List[Dict]:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT sample_id, author, content FROM posts")
    rows = cur.fetchall()
    conn.close()

    posts = []
    for sid, author, content in rows:
        if content:
            posts.append({
                "id": sid,
                "author": author or "",
                "category": "",
                "content": str(content)
            })
    return posts

# ======================
# TF-IDF 후보군 추출
# ======================
def get_candidates(posts: List[Dict]) -> List[Tuple[int, int]]:
    texts = [normalize_text(p["content"]) for p in posts]

    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b",
        min_df=1
    )
    tfidf = vectorizer.fit_transform(texts)
    sim = cosine_similarity(tfidf)

    pairs = []
    for i in range(len(posts)):
        for j in range(i + 1, len(posts)):
            if sim[i, j] >= 0.1:
                pairs.append((i, j))

    return pairs[:TOP_K]

# ======================
# 유사도 계산 (내용 중심)
# ======================
def contextual_similarity(p1, p2, emb1, emb2) -> float:
    # 🔴 주제 다르면 비교 금지
    if not topic_overlap(p1, p2):
        return 0.0

    content_score = util.cos_sim(emb1, emb2).item()

    author_bonus = 0.05 if p1["author"] == p2["author"] else 0.0    # 같은 작성자면 +5%
    category_bonus = 0.05 if p1["category"] == p2["category"] else 0.0

    len_ratio = min(len(p1["content"]), len(p2["content"])) / max(len(p1["content"]), len(p2["content"]))
    length_bonus = 0.05 if len_ratio > 0.8 else 0.0

    return content_score + author_bonus + category_bonus + length_bonus

def check_pair(i, j, posts, embeddings):
    score = contextual_similarity(posts[i], posts[j], embeddings[i], embeddings[j])
    if score >= SIMILAR_THRESHOLD:
        label = "도배글" if score >= SPAM_THRESHOLD else "유사글"
        return posts[i], posts[j], score, label
    return None

# ======================
# 전체 탐지
# ======================
def detect(posts: List[Dict]):
    texts = [normalize_text(p["content"]) for p in posts]
    embeddings = MODEL.encode(texts, batch_size=64, convert_to_tensor=True)

    candidates = get_candidates(posts)
    results = []

    for i, j in candidates:
        r = check_pair(i, j, posts, embeddings)
        if r:
            results.append(r)

    return results

# ======================
# HTML 출력
# ======================
def save_html(results, output_file=OUTPUT_HTML):
    html = [
        "<html><head><meta charset='utf-8'>",
        "<title>유사글/도배글 탐지 결과</title>",
        "<style>",
        "body{font-family:Arial;background:#f5f7fa}",
        ".card{background:white;padding:15px;margin:15px;border-radius:8px}",
        "</style></head><body>",
        "<h2>유사글 / 도배글 탐지 결과</h2>"
    ]

    if not results:
        html.append("<div class='card'>결과 없음</div>")
    else:
        for p1, p2, score, label in results:
            html.append(f"<div class='card'><b>[{label}] (점수 {score:.2f})</b><br>")
            html.append(f"{p1['id']} ↔ {p2['id']}<br>")
            html.append(f"작성자: {p1['author']} / {p2['author']}<br>")
            html.append(f"글1: {p1['content'][:120]}...<br>")
            html.append(f"글2: {p2['content'][:120]}...</div>")

    html.append("</body></html>")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(html))

    print(f"✅ 결과 파일 생성 완료: {output_file}")

# ======================
# 실행
# ======================
if __name__ == "__main__":
    posts = load_posts()
    results = detect(posts)
    save_html(results)
