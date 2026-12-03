"""Checkpointer factory - SQLite for local dev, Postgres when DATABASE_URL is set."""

from contextlib import contextmanager
from typing import Iterator
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from .config import InterviewConfig

@contextmanager
def make_checkpointer(config: InterviewConfig) -> Iterator[BaseCheckpointSaver]:
    if config.database_url:
        with PostgresSaver.from_conn_string(config.database_url) as checkpointer:
            checkpointer.setup()
            yield checkpointer
    else:
        with SqliteSaver.from_conn_string(config.db_path) as checkpointer:
            yield checkpointer
