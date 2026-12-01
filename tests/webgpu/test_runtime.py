"""Compatibility engine tests with synthetic tokens, no model or sockets."""

import io
import queue
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

from ygaraty.backends.webgpu._legacy.conversations import Conversations
from ygaraty.backends.webgpu._legacy.prepared import PreparedSession
from ygaraty.backends.webgpu._legacy.qwen_protocol import BoundedMailbox, SessionProtocol


def engine():
    value = SimpleNamespace(
        state="running",
        capacity=20,
        epoch=0,
        stop_ids={99},
        args=SimpleNamespace(turn_timeout=1),
        turns=[],
        chat_style=None,
        tokenizer=SimpleNamespace(
            encode=lambda text: SimpleNamespace(ids=[1, 2]),
            decode=lambda ids: "".join(chr(65 + n) for n in ids),
        ),
        inbox=[queue.Queue(), queue.Queue()],
        deliver=Mock(),
    )
    value.tokenizer.encode_batch = lambda texts: [
        value.tokenizer.encode(t) for t in texts
    ]
    value.concurrent_chat = Conversations(value)
    return value


def prompt(value):
    while True:
        kind, meta, _ = value.inbox[0].get(timeout=1)
        if kind == "prompt":
            return meta


class RuntimeTests(unittest.TestCase):
    def test_eight_slots_advance_before_any_finishes(self):
        value = engine()
        chats = value.concurrent_chat
        with ThreadPoolExecutor(8) as pool:
            jobs = [
                pool.submit(
                    lambda i=i: list(
                        chats.chat(
                            "",
                            prompt_tokens=[i],
                            conversation_id=f"user{i}",
                            max_tokens=2,
                        )
                    )
                )
                for i in range(8)
            ]
            packets = [prompt(value) for _ in range(8)]
            self.assertEqual(len({p["conv"] for p in packets}), 8)
            self.assertIn("busy", list(chats.chat("extra"))[0]["error"])
            for packet in packets:
                chats.token(packet, packet["conv"], True)
            self.assertTrue(
                all(len(t["tokens"]) == 1 for t in chats.active.values())
            )
            for packet in packets:
                chats.token(packet, 99, True)
            results = [job.result(timeout=1) for job in jobs]
        self.assertTrue(all(r[-1]["generated"] == 2 for r in results))
        self.assertFalse(chats.active)

    def test_cancelled_slot_fences_old_packets_without_resetting_other(self):
        value = engine()
        chats = value.concurrent_chat
        cancelled = threading.Event()
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(
                lambda: list(
                    chats.chat(
                        "a", cancel_event=cancelled, conversation_id="a"
                    )
                )
            )
            old = prompt(value)
            second = pool.submit(
                lambda: list(
                    chats.chat("b", conversation_id="b", max_tokens=1)
                )
            )
            other = prompt(value)
            cancelled.set()
            first.result(timeout=1)
            replacement = pool.submit(
                lambda: list(
                    chats.chat("c", conversation_id="c", max_tokens=1)
                )
            )
            current = prompt(value)
            self.assertEqual(current["conv"], old["conv"])
            chats.token(old, 7, True)
            self.assertFalse(chats.active[current["conv"]]["tokens"])
            chats.token(current, 2, True)
            chats.token(other, 1, True)
            self.assertEqual(second.result(timeout=1)[-1]["full_text"], "B")
            self.assertEqual(
                replacement.result(timeout=1)[-1]["full_text"], "C"
            )

    def test_worker_loss_during_decode_then_replacement_serves_next_request(self):
        # Exercise leave, restart, replacement readiness, numbered sends, and the
        # same Conversations instance the session uses to stream both requests.
        e = SessionProtocol.__new__(SessionProtocol)
        e.__dict__.update(vars(engine()))
        e.concurrent_chat = chats = Conversations(e, slots=1)
        e.throughput = None
        e.args.chat, e.args.route, e.args.generate = True, "relay", 4
        e.lock, e.started, e.say = threading.RLock(), 0, Mock()
        e.history, e.restarts, e.turn, e.prompt = [], 0, None, []
        e.owner, e.handed, e.inbox = ["old"], [None], [BoundedMailbox()]
        e.stages = [dict(layers=[0, 24], fixture=dict(plan_route=dict(output="token", next=0)))]
        e.contributors = {"old": dict(stage=0, ready={}, started=True)}
        roster = e.contributor_roster()
        roster.clock = Mock(return_value=0)
        roster.reserve("old")
        roster.activate("old")
        def request():
            return list(chats.chat("", prompt_tokens=[0], conversation_id="same", max_tokens=2))
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(request)
            old = prompt(e)
            e.send("old", "token", dict(old, token=1, direct=True), b"", 0)
            roster.clock.return_value = roster.timeout + 1
            e.expire_contributors()
            failed = first.result(timeout=2)
            self.assertIn("disconnected", failed[-1]["error"])
            self.assertFalse(any(event.get("done") for event in failed))
            self.assertFalse(chats.active)
            self.assertEqual(e.state, "waiting")
            reservation = roster.reserve("replacement")
            e.owner[0] = "replacement"
            e.contributors["replacement"] = dict(stage=reservation["slot"])
            e.ready("replacement", dict(loadMs=0, downloadedBytes=0, cachedBytes=0, allocated=0))
            second = pool.submit(request)
            new = prompt(e)
            self.assertEqual(new["conv"], old["conv"])
            self.assertGreater(new["epoch"], old["epoch"])
            e.send("old", "token", dict(old, token=9, direct=True), b"", 1)
            for n, token in enumerate([2, 3]):
                e.send("replacement", "token", dict(new, token=token, direct=True), b"", n)
            answer = second.result(timeout=2)[-1]
            self.assertEqual((answer["full_text"], answer["generated"]), ("CD", 2))
        self.assertFalse(chats.active)

    def test_shutdown_drains_full_mailbox_and_closes_resources(self):
        value = PreparedSession.__new__(PreparedSession)
        box = BoundedMailbox(max_items=1)
        box.put(("token", {}, b""))
        value.inbox, value.turn = [box], None
        value.throughput = Mock()
        value.concurrent_chat = Mock()
        value.log_lock, value.log = threading.Lock(), io.StringIO()
        roster = Mock()
        roster.snapshot.return_value = {"contributors": [{"id": "test"}]}
        value.contributor_roster = lambda: roster
        value.close()
        self.assertTrue(value.log.closed)
        self.assertEqual(box.get_nowait()[0], "stop")
        roster.retire.assert_called_once()
