"""LangGraph checkpointer (short-term memory).

The checkpointer saves the full graph state after every step, keyed by thread_id.
That is what lets an interview pause at interrupt(), survive an API restart, and
resume later with the same thread_id.

We use the synchronous PostgresSaver: the async version needs a different event
loop on Windows, and sync code is simpler to read. FastAPI runs our plain `def`
endpoints in a thread pool, so sync calls do not block the server.
"""

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool


def create_checkpointer(pool: ConnectionPool) -> PostgresSaver:
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()  # creates LangGraph's checkpoint tables if missing (safe to repeat)
    return checkpointer
