from ai_interviewer.checkpointer import make_checkpointer
from ai_interviewer.config import InterviewConfig
from langgraph.checkpoint.sqlite import SqliteSaver

def test_uses_sqlite_when_database_url_unset(tmp_path):
    config = InterviewConfig(database_url=None, db_path=str(tmp_path / "test.db"))
    with make_checkpointer(config) as checkpointer:
        assert isinstance(checkpointer, SqliteSaver)

def test_uses_postgres_when_database_url_set(monkeypatch):
    calls = {}

    class FakePostgresSaver:
        def setup(self):
            calls["setup_called"] = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(
        "ai_interviewer.checkpointer.PostgresSaver.from_conn_string",
        lambda conn_string: FakePostgresSaver(),
    )

    config = InterviewConfig(database_url="postgresql://fake/db")
    with make_checkpointer(config) as checkpointer:
        pass

    assert calls["setup_called"] is True
