import learn


def z(kind="pro", tags=(), dist=1.0):
    return {"kind": kind, "tags": list(tags), "dist": dist, "group": "fx"}


def test_ranker_learns_chain_above_plain():
    orders = [{"day": f"2027-01-0{i}", "order": [z(tags=["chain"], dist=2), z(dist=0.5), z("counter", dist=0.2)]} for i in range(1, 7)]
    m = learn.Model([], orders)
    assert m.ranker.active
    assert m.rank(z(tags=["chain"], dist=3)) > m.rank(z(dist=0.5)) > m.rank(z("counter", dist=0.5))
    assert m.summary()["order"]["agree"] >= 0.9


def test_ranker_off_until_enough_days():
    m = learn.Model([], [{"day": "2027-01-01", "order": [z(), z("counter")]}])
    assert not m.ranker.active and m.rank(z()) is None
