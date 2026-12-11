"""
Connect to LeetCode and turn your submission history into a practice log.

Two modes
---------
1. Username only (public):   only your last ~20 accepted solutions. Good for a quick look,
                             too little for the model.
2. Username + session cookie: your FULL submission history, including wrong attempts.
                             This is what the model needs.

LeetCode has no official API. This uses the same endpoints the leetcode.com website
calls (GraphQL at /graphql/ and /api/submissions/), so it can break if LeetCode
changes them.

Your session cookie is like a password. It is only kept in memory while syncing and
is never written to disk. Source code of your submissions is never stored either.

CLI:
    python -m src.leetcode --username your_name                       # public mode
    LEETCODE_SESSION=... python -m src.leetcode --username your_name  # full history
"""
import argparse
import datetime as dt
import json
import os
import time

import pandas as pd
import requests

from .common import DATA, LC_LOG, LOG_COLUMNS, load_topics

BASE = "https://leetcode.com"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
RAW_SUBMISSIONS = DATA / "leetcode_submissions.json"   # your submissions, without code
QUESTION_CACHE = DATA / "leetcode_questions.json"       # slug -> difficulty + tags

# ---------------------------------------------------------------- tag -> topic mapping
# LeetCode tags a problem with several tags (Two Sum = Array + Hash Table). We assign
# each problem to its MOST SPECIFIC tracked topic, checked in this order.
TAG_PRIORITY = [
    ("trie", "tries"),
    ("shortest-path", "shortest_path"),
    ("backtracking", "backtracking"),
    ("binary-search-tree", "bst"),
    ("heap-priority-queue", "heap"),
    ("sliding-window", "sliding_window"),
    ("dynamic-programming", "dp"),            # resolved to dp_1d / dp_2d below
    ("graph", "graphs"),
    ("topological-sort", "graphs"),
    ("union-find", "graphs"),
    ("binary-tree", "trees"),
    ("tree", "trees"),
    ("linked-list", "linked_list"),
    ("monotonic-stack", "stack"),
    ("stack", "stack"),
    ("binary-search", "binary_search"),
    ("prefix-sum", "prefix_sum"),
    ("two-pointers", "two_pointers"),
    ("greedy", "greedy"),
    ("recursion", "recursion"),
    ("breadth-first-search", "graphs"),
    ("depth-first-search", "graphs"),
    ("sorting", "sorting"),
    ("hash-table", "hashing"),
    ("string", "strings"),
    ("array", "arrays"),
]
# 2-D DP usually shows up with a grid or two sequences
DP_2D_HINTS = {"matrix", "string"}


def primary_topic(tag_slugs):
    tags = set(tag_slugs)
    for tag, topic in TAG_PRIORITY:
        if tag in tags:
            if topic == "dp":
                return "dp_2d" if tags & DP_2D_HINTS else "dp_1d"
            if topic == "trees" and "depth-first-search" in tags and "graph" in tags:
                return "graphs"
            return topic
    return None


# ---------------------------------------------------------------- client
class LeetCodeError(Exception):
    pass


class LeetCodeClient:
    def __init__(self, session_cookie: str | None = None, pause: float = 0.8):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": UA, "Referer": BASE + "/", "Origin": BASE})
        self.pause = pause
        self.has_cookie = bool(session_cookie)
        if session_cookie:
            self.s.cookies.set("LEETCODE_SESSION", session_cookie.strip(), domain=".leetcode.com")
        self._csrf_ready = False

    def _csrf(self):
        if self._csrf_ready:
            return
        self.s.get(BASE + "/", timeout=20)    # LeetCode sets a csrftoken cookie here
        token = next((c.value for c in self.s.cookies if c.name == "csrftoken"), None)
        if token:
            self.s.headers["x-csrftoken"] = token
        self._csrf_ready = True

    def _request(self, method, url, **kw):
        for attempt in range(4):
            try:
                r = self.s.request(method, url, timeout=30, **kw)
            except requests.RequestException as e:
                raise LeetCodeError(f"Could not reach LeetCode: {e}") from e
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code in (401, 403):
                raise LeetCodeError("LeetCode refused the request. Your session cookie is probably "
                                    "expired or wrong. Copy a fresh LEETCODE_SESSION and retry.")
            if r.status_code != 200:
                raise LeetCodeError(f"LeetCode returned HTTP {r.status_code}")
            return r
        raise LeetCodeError("LeetCode is rate-limiting us. Wait a minute and sync again.")

    def graphql(self, query, variables=None):
        self._csrf()
        r = self._request("POST", BASE + "/graphql/", json={"query": query, "variables": variables or {}})
        data = r.json()
        if data.get("errors"):
            raise LeetCodeError(data["errors"][0].get("message", "GraphQL error"))
        return data["data"]

    # -- public -----------------------------------------------------------
    def profile(self, username):
        q = """query($u: String!) { matchedUser(username: $u) {
                 username
                 submitStatsGlobal { acSubmissionNum { difficulty count } } } }"""
        user = self.graphql(q, {"u": username})["matchedUser"]
        if user is None:
            raise LeetCodeError(f"No LeetCode user called '{username}'.")
        solved = {d["difficulty"]: d["count"] for d in user["submitStatsGlobal"]["acSubmissionNum"]}
        return {"username": user["username"], "solved": solved}

    def recent_accepted(self, username, limit=20):
        q = """query($u: String!, $n: Int!) {
                 recentAcSubmissionList(username: $u, limit: $n) { id title titleSlug timestamp } }"""
        rows = self.graphql(q, {"u": username, "n": limit})["recentAcSubmissionList"] or []
        return [{"id": int(r["id"]), "title": r["title"], "title_slug": r["titleSlug"],
                 "timestamp": int(r["timestamp"]), "status_display": "Accepted"} for r in rows]

    def question(self, slug):
        q = """query($s: String!) { question(titleSlug: $s) {
                 title titleSlug difficulty topicTags { slug } } }"""
        d = self.graphql(q, {"s": slug})["question"]
        if d is None:
            return None
        return {"title": d["title"], "difficulty": d["difficulty"],
                "tags": [t["slug"] for t in d["topicTags"]]}

    # -- needs cookie --------------------------------------------------------
    def signed_in_user(self):
        d = self.graphql("query { userStatus { isSignedIn username } }")["userStatus"]
        return d["username"] if d["isSignedIn"] else None

    def all_submissions(self, stop_at_id=None, progress=None, max_pages=500):
        """Every submission, newest first. Tries the REST endpoint, then GraphQL if that returns nothing."""
        out = self._submissions_rest(stop_at_id, progress, max_pages)
        if not out:
            try:
                out = self._submissions_graphql(stop_at_id, progress, max_pages)
            except LeetCodeError as e:
                if progress:
                    progress(f"GraphQL fallback failed: {e}")
        return out

    def _submissions_graphql(self, stop_at_id, progress, max_pages):
        q = """query($offset: Int!, $limit: Int!, $lastKey: String, $questionSlug: String!) {
                 questionSubmissionList(offset: $offset, limit: $limit, lastKey: $lastKey,
                                        questionSlug: $questionSlug) {
                   lastKey hasNext
                   submissions { id title titleSlug statusDisplay lang timestamp } } }"""
        out, offset, last_key = [], 0, None
        for _ in range(max_pages):
            d = self.graphql(q, {"offset": offset, "limit": 20, "lastKey": last_key, "questionSlug": ""})
            d = d["questionSubmissionList"]
            for s in d["submissions"]:
                if stop_at_id is not None and int(s["id"]) <= stop_at_id:
                    return out
                out.append({"id": int(s["id"]), "title": s["title"], "title_slug": s["titleSlug"],
                            "timestamp": int(s["timestamp"]), "status_display": s["statusDisplay"],
                            "lang": s.get("lang")})
            if progress:
                progress(len(out))
            if not d["hasNext"] or not d["submissions"]:
                break
            offset += 20
            last_key = d["lastKey"]
            time.sleep(self.pause)
        return out

    def _submissions_rest(self, stop_at_id=None, progress=None, max_pages=500):
        out, offset, last_key = [], 0, ""
        for page in range(max_pages):
            r = self._request("GET", f"{BASE}/api/submissions/",
                              params={"offset": offset, "limit": 20, "lastkey": last_key})
            data = r.json()
            batch = data.get("submissions_dump", [])
            for s in batch:
                if stop_at_id is not None and int(s["id"]) <= stop_at_id:
                    return out
                out.append({"id": int(s["id"]), "title": s["title"], "title_slug": s["title_slug"],
                            "timestamp": int(s["timestamp"]), "status_display": s["status_display"],
                            "lang": s.get("lang")})   # NOTE: code is deliberately not kept
            if progress:
                progress(len(out))
            if not data.get("has_next") or not batch:
                break
            offset += 20
            last_key = data.get("last_key", "")
            time.sleep(self.pause)
        return out


# ---------------------------------------------------------------- conversion
def submissions_to_log(subs, questions, topics):
    """
    Collapse raw submissions into practice attempts: one row per (problem, day).

      solved   = 1 if any submission that day was Accepted
      hints    = 1 if it took 3+ wrong submissions before Accepted (a struggle; LeetCode
                 doesn't know about hints, so struggling is the closest signal)
      time_min = minutes from first submission to first Accepted (rough)
    """
    empty = pd.DataFrame(columns=LOG_COLUMNS + ["slug", "wrong_submissions"])
    if not subs:
        return empty, []
    df = pd.DataFrame(subs).drop_duplicates("id")
    df["date"] = pd.to_datetime(df["timestamp"], unit="s", utc=True).dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    df["day"] = df["date"].dt.date
    df = df.sort_values("date")
    rows, unmapped = [], set()
    for (slug, _), g in df.groupby(["title_slug", "day"], sort=False):
        q = questions.get(slug)
        topic = primary_topic(q["tags"]) if q else None
        if topic not in topics:
            unmapped.add(g["title"].iloc[0])
            continue
        acc = g["status_display"].eq("Accepted")
        if acc.any():
            first_ac = acc.values.argmax()
            wrong_before = int(first_ac)
            minutes = (g["date"].iloc[first_ac] - g["date"].iloc[0]).total_seconds() / 60
        else:
            wrong_before, minutes = len(g), None
        rows.append({
            "date": g["date"].iloc[0].strftime("%Y-%m-%d %H:%M"),
            "topic": topic,
            "problem": g["title"].iloc[0],
            "difficulty": q["difficulty"],
            "solved": int(acc.any()),
            "time_min": round(minutes) if minutes else None,
            "hints": int(acc.any() and wrong_before >= 3),
            "slug": slug,
            "wrong_submissions": wrong_before,
        })
    log = pd.DataFrame(rows).sort_values("date").reset_index(drop=True) if rows else empty
    return log, sorted(unmapped)


LOCAL_TZ = os.environ.get("TZ_NAME", "Asia/Kolkata")


# ---------------------------------------------------------------- sync
def _load_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def sync(username, session_cookie=None, progress=print):
    """
    Fetch submissions, fetch tags for any new problems, write data/leetcode_log.csv.
    Returns a summary dict.
    """
    topics = load_topics()
    client = LeetCodeClient(session_cookie)
    prof = client.profile(username)
    progress(f"Found {prof['username']}: {sum(v for k, v in prof['solved'].items() if k != 'All')} problems solved")

    raw = _load_json(RAW_SUBMISSIONS, {"username": None, "submissions": []})
    if raw.get("username") != prof["username"]:
        raw = {"username": prof["username"], "submissions": []}
    known = {s["id"] for s in raw["submissions"]}

    full = False
    if session_cookie:
        who = client.signed_in_user()
        if who is None:
            raise LeetCodeError("The session cookie isn't signed in. Copy a fresh LEETCODE_SESSION.")
        if who.lower() != prof["username"].lower():
            raise LeetCodeError(f"The cookie belongs to '{who}', not '{prof['username']}'.")
        newest = max(known) if known else None
        new = client.all_submissions(stop_at_id=newest, progress=lambda n: progress(
            n if isinstance(n, str) else f"Downloaded {n} submissions…"))
        full = True
    else:
        new = client.recent_accepted(prof["username"])
    new = [s for s in new if s["id"] not in known]
    raw["submissions"] += new
    raw["full_history"] = full or raw.get("full_history", False)
    RAW_SUBMISSIONS.write_text(json.dumps(raw))
    progress(f"{len(new)} new submissions ({len(raw['submissions'])} total stored)")

    questions = _load_json(QUESTION_CACHE, {})
    missing = sorted({s["title_slug"] for s in raw["submissions"]} - set(questions))
    for i, slug in enumerate(missing, 1):
        info = client.question(slug)
        if info:
            questions[slug] = info
        if i % 10 == 0 or i == len(missing):
            progress(f"Fetched topic tags for {i}/{len(missing)} problems")
            QUESTION_CACHE.write_text(json.dumps(questions))
        time.sleep(0.25)

    if not raw["submissions"]:
        raise LeetCodeError(
            "LeetCode returned no submissions for this account. If you have solved problems, the cookie "
            "may not have been accepted: copy LEETCODE_SESSION again (the whole value) and retry."
            if session_cookie else
            "LeetCode returned no recent accepted solutions. Check that your profile is public, "
            "or add your session cookie.")
    tagged = sum(1 for s_ in {s["title_slug"] for s in raw["submissions"]} if s_ in questions)
    progress(f"Topic tags available for {tagged} problems")
    if tagged == 0:
        raise LeetCodeError("Got your submissions but couldn't fetch any problem tags from LeetCode. "
                            "Wait a minute and sync again.")

    log, unmapped = submissions_to_log(raw["submissions"], questions, topics)
    if log.empty:
        raise LeetCodeError(f"None of your {len(unmapped)} problems matched a tracked topic "
                            f"(e.g. {', '.join(unmapped[:3])}).")
    log.to_csv(LC_LOG, index=False)
    progress(f"Built practice log: {len(log)} attempts")
    return {"username": prof["username"], "solved": prof["solved"], "attempts": len(log),
            "submissions": len(raw["submissions"]), "full_history": raw["full_history"],
            "unmapped": unmapped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--username", required=True)
    args = ap.parse_args()
    summary = sync(args.username, os.environ.get("LEETCODE_SESSION"))
    print(json.dumps({k: v for k, v in summary.items() if k != "unmapped"}, indent=2))
    if summary["unmapped"]:
        print(f"{len(summary['unmapped'])} problems had no tracked topic (e.g. math, bit manipulation).")


if __name__ == "__main__":
    main()
