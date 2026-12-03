"""Conversation memory and the list of chats, stored in Redis (session step 2).

Two kinds of memory live here:

1. Chat history: each chat's messages, kept as a Redis list with the newest
   message first. Only the latest ``WINDOW`` messages are sent to the model.
   Key: ``hopscotch:chat:{user_id}:{thread_id}:messages`` (list).
2. Chat list: each user's chats, kept as a Redis sorted set scored by the time
   of the last message, so the most recent chat comes first.
   Key: ``hopscotch:user:{user_id}:threads`` (sorted set).

Both keys expire after ``CHAT_TTL_SECONDS`` without activity.
"""

import json
import time

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    message_to_dict,
    messages_from_dict,
)

from assistant.config import CHAT_TTL_SECONDS, WINDOW, redis_client


# ---------------------------------------------------------------------------
# Chat history (Redis list)
# ---------------------------------------------------------------------------
def history_key(user_id: str, thread_id: str) -> str:
    """Build the Redis key that holds one chat's messages.

    Args:
        user_id: The signed-in user's ID, taken from the token.
        thread_id: The chat's ID.

    Returns:
        The key ``hopscotch:chat:{user_id}:{thread_id}:messages``.
    """
    # user_id comes from the token, never from the request, so nobody can read another user's chat.
    return f"hopscotch:chat:{user_id}:{thread_id}:messages"


def save_messages(user_id: str, thread_id: str, messages: list) -> None:
    """Append one turn (the question and the answer) to a chat's history.

    Args:
        user_id: The signed-in user's ID.
        thread_id: The chat's ID.
        messages: The messages of this turn, oldest first, as LangChain messages.
    """
    key = history_key(user_id, thread_id)
    # Serialise each message to JSON so its type (human or ai) survives the round trip.
    as_json = [json.dumps(message_to_dict(m)) for m in messages]
    redis_client.lpush(key, *as_json)  # One round trip; the newest message ends up at position 0.
    redis_client.expire(key, CHAT_TTL_SECONDS)  # Every new turn resets the 7-day clock.


def load_history(user_id: str, thread_id: str, window: int = WINDOW) -> list:
    """Load the latest messages of a chat, ready to send to the model.

    Args:
        user_id: The signed-in user's ID.
        thread_id: The chat's ID.
        window: The maximum number of messages to return.

    Returns:
        Up to ``window`` LangChain messages, oldest first. An unknown chat
        returns an empty list.
    """
    key = history_key(user_id, thread_id)
    stored = redis_client.lrange(key, 0, window - 1)  # The latest `window` messages, newest first.
    stored.reverse()  # The model must read the conversation in order, oldest first.
    return messages_from_dict([json.loads(s) for s in stored])


# ---------------------------------------------------------------------------
# Chat list (Redis sorted set)
# ---------------------------------------------------------------------------
def threads_key(user_id: str) -> str:
    """Build the Redis key that holds a user's list of chats.

    Args:
        user_id: The signed-in user's ID.

    Returns:
        The key ``hopscotch:user:{user_id}:threads``.
    """
    return f"hopscotch:user:{user_id}:threads"


def touch_thread(user_id: str, thread_id: str) -> None:
    """Record activity on a chat so that it sorts as the most recent.

    Adds the chat if it is new, or updates its score if it already exists.

    Args:
        user_id: The signed-in user's ID.
        thread_id: The chat's ID.
    """
    # The score is the current time, so a higher score means a more recent chat.
    redis_client.zadd(threads_key(user_id), {thread_id: time.time()})
    redis_client.expire(threads_key(user_id), CHAT_TTL_SECONDS)


def list_threads(user_id: str) -> list[str]:
    """List a user's chats, most recent first.

    A new sign-in opens the first chat in this list.

    Args:
        user_id: The signed-in user's ID.

    Returns:
        The user's chat IDs ordered from the most to the least recent.
    """
    # ZREVRANGE 0 -1 returns every member, highest score (most recent) first.
    return redis_client.zrevrange(threads_key(user_id), 0, -1)


# ---------------------------------------------------------------------------
# Self-test: python -m assistant.memory
# Expected: four messages in order, a window of two, an empty list for another
# user with the same thread ID, and two chats that swap places.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Save two turns to one chat.
    save_messages("user_42", "thread_test", [HumanMessage("My son wears 5-6Y."), AIMessage("Noted: size 5-6Y.")])
    save_messages("user_42", "thread_test", [HumanMessage("Show me jackets."), AIMessage("1. JK-102 ...")])

    # Read them back in order, then only the latest two, then as a different user.
    for message in load_history("user_42", "thread_test"):
        print(f"{message.type}: {message.content}")

    print("window of 2:", [m.content for m in load_history("user_42", "thread_test", window=2)])
    print("other user, same thread id:", load_history("user_57", "thread_test"))

    # Two chats: the one touched last comes first.
    touch_thread("user_42", "thread_test")
    touch_thread("user_42", "thread_new")
    print("chats, most recent first:", list_threads("user_42"))
    touch_thread("user_42", "thread_test")  # A new message in the older chat moves it to the top.
    print("after a message in thread_test:", list_threads("user_42"))

    # Remove the test data so the next run starts clean.
    redis_client.delete(history_key("user_42", "thread_test"), threads_key("user_42"))
