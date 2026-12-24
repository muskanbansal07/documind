import os

import psycopg
from pgvector.psycopg import register_vector

DEFAULT_DATABASE_URL = "postgresql://documind:documind@localhost:5433/documind"

DATABASE_URL = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def get_connection(autocommit: bool = False):
    """Open a connection to DocuMind database with pgvector types registered. autocommit=True makes each statement commit on its own."""
    conn = psycopg.connect(DATABASE_URL, connect_timeout=5, autocommit=autocommit)
    register_vector(conn)
    return conn

