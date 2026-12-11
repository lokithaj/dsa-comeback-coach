"""
Offline test of the LeetCode sync: fakes leetcode.com's HTTP responses (same JSON shape
as the real site) using the simulated learner, then checks the whole pipeline.

Run:  python -m pytest tests -q      (or: python tests/test_leetcode.py)
"""
import json
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import leetcode as lc  # noqa: E402
from src.generate_data import simulate  # noqa: E402

TAGS = {  # realistic LeetCode tags for a few problems; others get their topic's main tag
    "two-sum": ["array", "hash-table"],
    "3sum": ["array", "two-pointers", "sorting"],
    "longest-substring-without-repeating-characters": ["hash-table", "string", "sliding-window"],
    "number-of-islands": ["array", "depth-first-search", "breadth-first-search", "union-find", "matrix"],
    "coin-change": ["array", "dynamic-programming", "breadth-first-search"],
    "edit-distance": ["string", "dynamic-programming"],
    "kth-largest-element-in-an-array": ["array", "divide-and-conquer", "sorting", "heap-priority-queue"],
    "validate-binary-search-tree": ["tree", "depth-first-search", "binary-search-tree", "binary-tree"],
}
TOPIC_TAG = {"arrays": "array", "strings": "string", "hashing": "hash-table", "two_pointers": "two-pointers",
             "prefix_sum": "prefix-sum", "sorting": "sorting", "binary_search": "binary-search",
             "sliding_window": "sliding-window", "stack": "stack", "linked_list": "linked-list",
             "recursion": "recursion", "backtracking": "backtracking", "trees": "binary-tree",
             "bst": "binary-search-tree", "heap": "heap-priority-queue", "greedy": "greedy", "graphs": "graph",
             "shortest_path": "shortest-path", "dp_1d": "dynamic-programming", "dp_2d": "dynamic-programming",
             "tries": "trie"}


def fake_submissions():
    probs = pd.read_csv(lc.DATA / "problems.csv")
    slug_of = {r.title: r.url.rstrip("/").split("/")[-1] for r in probs.itertuples()}
    log = simulate(seed=3)
    subs, sid, questions = [], 1000, {}
    for r in log.itertuples():
        slug = slug_of[r.problem]
        tags = TAGS.get(slug, [TOPIC_TAG[r.topic]] + (["matrix"] if r.topic == "dp_2d" else []))
        questions[slug] = {"title": r.problem, "difficulty": r.difficulty, "tags": tags}
        t = int(pd.Timestamp(r.date).tz_localize("Asia/Kolkata").timestamp())
        n_wrong = 3 if r.hints else (2 if not r.solved else 0)
        for k in range(n_wrong):
            sid += 1
            subs.append(dict(id=sid, title=r.problem, title_slug=slug, timestamp=t + 60 * k,
                             status_display="Wrong Answer", lang="python3", code="SECRET"))
        if r.solved:
            sid += 1
            subs.append(dict(id=sid, title=r.problem, title_slug=slug, timestamp=t + 60 * n_wrong + 300,
                             status_display="Accepted", lang="python3", code="SECRET"))
    return subs[::-1], questions   # LeetCode returns newest first


class FakeLeetCode:
    def __init__(self, subs, questions, user="lokitha", rest_works=True):
        self.subs, self.questions, self.user, self.rest_works = subs, questions, user, rest_works
        self.calls = []

    def __call__(self, session, method, url, **kw):
        self.calls.append(url)
        r = requests.Response()
        r.status_code = 200
        if url.endswith("/api/submissions/"):
            off = int(kw["params"]["offset"])
            page = self.subs[off:off + 20]
            body = {"submissions_dump": page, "has_next": off + 20 < len(self.subs), "last_key": f"k{off}"}
            if not self.rest_works:
                body = {"submissions_dump": [], "has_next": False, "last_key": ""}
        elif url.endswith("/graphql/"):
            q, v = kw["json"]["query"], kw["json"]["variables"]
            if "matchedUser" in q:
                body = {"data": {"matchedUser": {"username": self.user, "submitStatsGlobal": {"acSubmissionNum": [
                    {"difficulty": "All", "count": 60}, {"difficulty": "Easy", "count": 30}]}}}}
            elif "userStatus" in q:
                body = {"data": {"userStatus": {"isSignedIn": True, "username": self.user}}}
            elif "recentAcSubmissionList" in q:
                acc = [s for s in self.subs if s["status_display"] == "Accepted"][:20]
                body = {"data": {"recentAcSubmissionList": [
                    {"id": str(s["id"]), "title": s["title"], "titleSlug": s["title_slug"],
                     "timestamp": str(s["timestamp"])} for s in acc]}}
            elif "questionSubmissionList" in q:
                off = v["offset"]
                page = self.subs[off:off + 20]
                body = {"data": {"questionSubmissionList": {
                    "lastKey": f"k{off}", "hasNext": off + 20 < len(self.subs),
                    "submissions": [{"id": str(s["id"]), "title": s["title"], "titleSlug": s["title_slug"],
                                     "statusDisplay": s["status_display"], "lang": "python3",
                                     "timestamp": str(s["timestamp"])} for s in page]}}}
            elif "question(" in q:
                d = self.questions[v["s"]]
                body = {"data": {"question": {"title": d["title"], "titleSlug": v["s"], "difficulty": d["difficulty"],
                                              "topicTags": [{"slug": t} for t in d["tags"]]}}}
        else:
            body = {}
        r._content = json.dumps(body).encode()
        return r


def run(tmp: Path):
    lc.RAW_SUBMISSIONS = tmp / "subs.json"
    lc.QUESTION_CACHE = tmp / "q.json"
    lc.LC_LOG = tmp / "log.csv"
    lc.time.sleep = lambda s: None
    subs, questions = fake_submissions()
    fake = FakeLeetCode(subs, questions)
    requests.Session.request = lambda self, m, u, **kw: fake(self, m, u, **kw)
    return subs, fake


def test_primary_topic():
    assert lc.primary_topic(TAGS["two-sum"]) == "hashing"
    assert lc.primary_topic(TAGS["3sum"]) == "two_pointers"
    assert lc.primary_topic(TAGS["longest-substring-without-repeating-characters"]) == "sliding_window"
    assert lc.primary_topic(TAGS["number-of-islands"]) == "graphs"
    assert lc.primary_topic(TAGS["coin-change"]) == "dp_1d"
    assert lc.primary_topic(TAGS["edit-distance"]) == "dp_2d"
    assert lc.primary_topic(TAGS["validate-binary-search-tree"]) == "bst"
    assert lc.primary_topic(["math", "bit-manipulation"]) is None


def test_full_sync_and_incremental(tmp_path=Path("/tmp/lc_test")):
    tmp_path.mkdir(exist_ok=True)
    for f in tmp_path.iterdir():
        f.unlink()
    subs, fake = run(tmp_path)
    out = lc.sync("lokitha", "fake-cookie", progress=lambda m: None)
    assert out["full_history"] and out["submissions"] == len(subs)
    log = pd.read_csv(lc.LC_LOG)
    assert "SECRET" not in lc.RAW_SUBMISSIONS.read_text(), "source code must never be stored"
    assert len(log) > 200 and set(log.solved) == {0, 1}
    assert (log.hints == 1).sum() > 0 and log.slug.notna().all()
    # second sync should stop at the first known submission (1 page only)
    n = len(fake.calls)
    lc.sync("lokitha", "fake-cookie", progress=lambda m: None)
    assert sum(u.endswith("/api/submissions/") for u in fake.calls[n:]) == 1


def test_public_mode(tmp_path=Path("/tmp/lc_test_pub")):
    tmp_path.mkdir(exist_ok=True)
    for f in tmp_path.iterdir():
        f.unlink()
    run(tmp_path)
    out = lc.sync("lokitha", None, progress=lambda m: None)
    assert not out["full_history"] and out["submissions"] == 20


def test_graphql_fallback(tmp_path=Path("/tmp/lc_test_gql")):
    tmp_path.mkdir(exist_ok=True)
    for f in tmp_path.iterdir():
        f.unlink()
    subs, fake = run(tmp_path)
    fake.rest_works = False
    out = lc.sync("lokitha", "fake-cookie", progress=lambda m: None)
    assert out["submissions"] == len(subs) and out["attempts"] > 200


def test_empty_account_gives_clear_error(tmp_path=Path("/tmp/lc_test_empty")):
    tmp_path.mkdir(exist_ok=True)
    for f in tmp_path.iterdir():
        f.unlink()
    _, fake = run(tmp_path)
    fake.subs, fake.rest_works = [], True
    try:
        lc.sync("lokitha", "fake-cookie", progress=lambda m: None)
        raise AssertionError("expected an error")
    except lc.LeetCodeError as e:
        assert "no submissions" in str(e)
    lc.LC_LOG.write_text("")                       # an empty file must not crash the app
    from src.common import load_log
    assert load_log(lc.LC_LOG).empty


if __name__ == "__main__":
    test_primary_topic(); test_full_sync_and_incremental(); test_public_mode()
    test_graphql_fallback(); test_empty_account_gives_clear_error()
    print("all LeetCode tests passed")
