from groomdet.data.dedup import cross_dataset_overlap, deduplicate
from groomdet.data.preprocess import (anonymize, normalize_text, order_messages,
                                      preprocess_conversation)
from groomdet.data.schema import Conversation, Message
from groomdet.prefix import prefix_length, prefix_messages


def conv(cid, texts, label=0, authors=None, times=None):
    authors = authors or ["alice", "bob"] * len(texts)
    times = times or [f"10:{i:02d}" for i in range(len(texts))]
    msgs = [Message(author=authors[i], time=times[i], text=t, line=i + 1) for i, t in enumerate(texts)]
    return Conversation(conv_id=cid, dataset="pjzc", source="x", label=label, messages=msgs)


def test_normalize_text():
    out = normalize_text("Hiiiiii Check http://a.com OR mail me@x.org, I am 13 <3 :)")
    assert "hiii " in out
    assert "<url>" in out and "<email>" in out and "<num>" in out
    assert "<3" in out and ":)" in out


def test_order_messages_handles_midnight():
    msgs = [Message("a", "23:58", "x", 1), Message("b", "23:59", "y", 2), Message("a", "00:01", "z", 3)]
    assert [m.text for m in order_messages(msgs)] == ["x", "y", "z"]
    shuffled = [Message("a", "10:05", "late", 1), Message("b", "10:01", "early", 2)]
    assert [m.text for m in order_messages(shuffled)] == ["early", "late"]


def test_anonymize_replaces_authors_and_names_in_text():
    c = conv("c1", ["hey bob", "hi Alice"], authors=["alice", "bob"])
    a = anonymize(c)
    assert [m.author for m in a.messages] == ["[A]", "[B]"]
    assert a.messages[0].text == "hey [B]" and a.messages[1].text == "hi [A]"


def test_preprocess_keeps_role_tokens_uppercase():
    c = conv("c1", ["Hello DECOY", "hey"], authors=["decoy", "Groomer1"])
    p = preprocess_conversation(c, {"preprocessing": {}})
    assert p.messages[0].text == "hello [A]"
    assert "decoy" not in " ".join(m.text for m in p.messages)


def test_prefix_length():
    assert prefix_length(10, 0.3) == 3      # not 4 because of float noise
    assert prefix_length(5, 0.1) == 1
    assert prefix_length(1, 0.1) == 1
    assert prefix_length(7, 0.5) == 4
    assert prefix_length(7, 1.0) == 7
    c = conv("c", [str(i) for i in range(10)])
    assert len(prefix_messages(c, 0.5)) == 5


def test_deduplicate_and_conflicts():
    a = conv("a", ["hello there", "hi"])
    b = conv("b", ["hello there", "hi"])           # exact duplicate
    c = conv("c", ["Hello, there!", "hi"])          # near duplicate
    d = conv("d", ["something else"], label=0)
    e = conv("e", ["something else"], label=1)      # label conflict with d
    kept, rep = deduplicate([a, b, c, d, e])
    assert [k.conv_id for k in kept] == ["a"]
    assert rep["label_conflicts_removed"] == 2


def test_cross_dataset_overlap():
    ref = [conv("r", ["one two three four five", "six seven eight nine ten"])]
    cand = [conv("x", ["one two three four five", "six seven eight nine ten", "hi"]),
            conv("y", ["totally different words here now", "and more of them too"])]
    assert cross_dataset_overlap(ref, cand, threshold=0.5, min_tokens=4) == {"x"}


def test_unescape_html_only_for_listed_datasets():
    from groomdet.data.preprocess import preprocess_conversation
    from groomdet.data.schema import Conversation, Message

    def run(dataset, datasets):
        conv = Conversation("c", dataset, "s", 0, [
            Message("u1", "10:00", "I don&apos;t know &lt;3 &amp;quot;ok&amp;quot;", 1),
            Message("u2", "10:01", "see http://a.com/?x=1&copy=2 R&B; 5 &gt; 3", 2)])
        return [m.text for m in preprocess_conversation(conv, {"preprocessing": {"unescape_html": datasets}}).messages]

    assert run("pan12", ["pan12"]) == ["i don't know <3 \"ok\"", "see <url> r&b; <num> > <num>"]
    assert "&apos;" in run("pan12", [])[0]
    assert "&apos;" in run("pjzc", ["pan12"])[0]
