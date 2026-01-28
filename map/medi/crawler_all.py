import requests
import sqlite3
import time
from bs4 import BeautifulSoup
import os

print("현재 DB 경로:", os.path.abspath("medi_posts.db"))

LIST_URL = "https://medi-map.co.kr/community"

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}

# ----------------------
# SQLite DB 초기화
# ----------------------
def init_db():
    conn = sqlite3.connect("medi_posts.db", timeout=30)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS posts (
        sample_id TEXT PRIMARY KEY,
        category TEXT,
        content TEXT,
        author TEXT,
        post_date TEXT
    )
    """)
    conn.commit()
    return conn, cur

# ----------------------
# sample_id 존재 여부 확인
# ----------------------
def is_exists(cur, sample_id):
    cur.execute(
        "SELECT 1 FROM posts WHERE sample_id = ? LIMIT 1",
        (sample_id,)
    )
    return cur.fetchone() is not None

# ----------------------
# 크롤링 (새 글만)
# ----------------------
def crawl_all():
    conn, cur = init_db()

    page = 1
    stop_flag = False

    while not stop_flag:
        print(f"\n[PAGE {page}] 요청 중...")

        res = requests.get(
            LIST_URL,
            headers=HEADERS,
            params={"page": page},
            timeout=10
        )

        soup = BeautifulSoup(res.text, "html.parser")
        posts = soup.select(".post-item")

        if not posts:
            print("게시글 없음 → 종료")
            break

        for post in posts:
            content_div = post.select_one(".post-content")
            if not content_div:
                continue

            link = content_div.get("onclick", "")
            if "/community/view/" not in link:
                continue

            sample_id = (
                link.split("/community/view/")[-1]
                .replace("'", "")
                .replace(")", "")
            )

            # 이미 DB에 있으면 즉시 중단
            if is_exists(cur, sample_id):
                print("기존 글 발견 → 크롤링 중단:", sample_id)
                stop_flag = True
                break

            category = post.select_one(".post-category")
            content  = post.select_one(".post-contents")
            author   = post.select_one(".user_name")
            date     = post.select_one(".post-date")

            cur.execute("""
            INSERT INTO posts
            (sample_id, category, content, author, post_date)
            VALUES (?, ?, ?, ?, ?)
            """, (
                sample_id,
                category.get_text(strip=True) if category else "",
                content.get_text(strip=True) if content else "",
                author.get_text(strip=True) if author else "",
                date.get_text(strip=True) if date else ""
            ))

            print("  └─ 새 글 저장:", sample_id)

        conn.commit()
        page += 1
        time.sleep(0.8)

    conn.close()
    print("\n 크롤링 완료 (신규 게시글만 저장됨)")

if __name__ == "__main__":
    crawl_all()
