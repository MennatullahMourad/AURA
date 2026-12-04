import importlib

import pytest


@pytest.fixture()
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_DB_PATH", str(tmp_path / "test.db"))
    import database
    importlib.reload(database)
    database.init_db()
    return database


def test_partial_saves_keep_earlier_results(db):
    uid = db.register_user("a@b.com", "password1", "A", "B")
    cid = db.add_child(uid, "Kid", "2021-01-01", "male")
    sid = db.create_session(cid, uid)
    db.save_result(sid, model1_prob=40.0, q_answers=[1] * 10)
    db.save_result(sid, model3_prob=60.0, model3_seqs=5)
    r = db.get_result(sid)
    assert r["model1_prob"] == 40.0 and r["model3_prob"] == 60.0
    assert len(db.get_all_results(uid)) == 1
    db.save_result(sid, final_prob=50.0, risk_level="Moderate")
    assert db.get_sessions(uid)[0]["status"] == "completed"


def test_duplicate_email_and_login(db):
    assert db.register_user("x@y.com", "password1", "A", "B")
    assert db.register_user("X@y.com ", "password1", "A", "B") is None
    assert db.login_user("x@y.com", "password1")
    assert db.login_user("x@y.com", "wrong") is None
