from pairs_trading.wikipedia import RevisionStore


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload = payload
        self.status_code = status
        self.headers = {}

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        return self.responses.pop(0)


def revisions_page(revid, stamp, more=None):
    payload = {"query": {"pages": [{"revisions": [{"revid": revid, "timestamp": stamp, "size": 10}]}]}}
    if more:
        payload["continue"] = {"rvcontinue": more, "continue": "||"}
    return FakeResponse(payload)


def content_page(revid, text):
    return FakeResponse({"query": {"pages": [{"revisions": [{"revid": revid, "slots": {"main": {"content": text}}}]}]}})


def test_revisions_paginates_and_caches(tmp_path):
    session = FakeSession([revisions_page(1, "2005-09-14T05:33:38Z", more="next"), revisions_page(2, "2006-01-01T12:00:00Z")])
    frame = RevisionStore(tmp_path, session=session, pause=0).revisions()
    assert list(frame["revid"]) == [1, 2]
    assert str(frame["timestamp"].iloc[1]) == "2006-01-01 12:00:00"
    assert session.calls[1]["rvcontinue"] == "next"
    cached = RevisionStore(tmp_path, session=FakeSession([]), pause=0).revisions()
    assert list(cached["revid"]) == [1, 2]


def test_content_retries_after_rate_limit_and_caches(tmp_path):
    session = FakeSession([FakeResponse({}, status=429), content_page(7, "hello")])
    assert RevisionStore(tmp_path, session=session, pause=0).content(7) == "hello"
    assert len(session.calls) == 2
    assert RevisionStore(tmp_path, session=FakeSession([]), pause=0).content(7) == "hello"


def test_prefetch_batches_uncached_revisions(tmp_path):
    payload = {"query": {"pages": [{"revisions": [
        {"revid": 1, "slots": {"main": {"content": "a"}}},
        {"revid": 2, "slots": {"main": {"content": "b"}}},
    ]}]}}
    session = FakeSession([FakeResponse(payload)])
    store = RevisionStore(tmp_path, session=session, pause=0)
    store.prefetch([1, 2, 1])
    assert session.calls[0]["revids"] == "1|2"
    assert store.content(1) == "a" and store.content(2) == "b"
    assert len(session.calls) == 1
