"""WS-51: the relay holds a sender while the next stage's mailbox is full, instead of dropping the stage."""

import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ygaraty.backends.webgpu._legacy.qwen_protocol import (
    BoundedMailbox,
    SendBusy,
    SessionProtocol,
    SignalRejected,
    mailbox_bytes,
)


def session(bound):
    value = SessionProtocol.__new__(SessionProtocol)
    value.lock = threading.RLock()
    value.epoch = 0
    value.contributors = {"a": {"stage": 0}}
    value.stages = [{"fixture": {"plan_route": {"output": "hidden", "next": 1}}}, {}]
    value.inbox = [BoundedMailbox(), BoundedMailbox(max_bytes=bound)]
    value.hop_bytes = [0, 0]
    value.delayer = None
    value.contributor_roster = lambda: SimpleNamespace(touch=lambda cid: None)
    return value


class RelayBackpressureTest(unittest.TestCase):
    def test_replacement_gets_fresh_delivery_state(self):
        value = session(bound=300)
        value.state = "waiting"
        value.epoch = 1
        value.owner = [None, None]
        value.stages[0].update(manifest={}, names=[])
        old = value.inbox[0]
        reset = ("reset", {"epoch": 1}, b"")
        old.put(reset)
        value.handed = [(7, [reset]), None]
        value.signal_boxes = {}
        value.say = mock.Mock()
        value.expire_contributors = mock.Mock()
        roster = mock.Mock(lock=threading.RLock())
        roster.reserve.return_value = dict(state="preparing", slot=0, assignment={})
        value.contributor_roster = lambda: roster
        value.expected = [np.ones(1, dtype=np.float32)]
        value.f16_want = np.zeros(1, dtype=np.float16)
        value.contributors["new"] = {"blobs": {
            "y0": value.expected[0].tobytes(),
            "bits": bytes(2), "wire": bytes(2), "back": bytes(4), "unwire": bytes(4),
        }}

        self.assertTrue(value.check("new")["ok"])
        self.assertEqual(value.owner[0], "new")
        self.assertIsNone(value.handed[0])
        self.assertTrue(value.inbox[0].empty())
        self.assertIsNot(old, value.inbox[0])

    def test_empty_mailbox_takes_one_oversized_call(self):
        box = BoundedMailbox(max_bytes=10)
        box.put(("hidden", {}, b"x" * 100))
        with self.assertRaises(SignalRejected):
            box.put(("hidden", {}, b"x"))

    def test_wait_room_returns_once_the_receiver_reads(self):
        box = BoundedMailbox(max_bytes=200)
        box.put(("hidden", {}, b"x" * 100))
        threading.Timer(0.1, box.get).start()
        started = time.monotonic()
        self.assertTrue(box.wait_room(150, timeout=2))
        self.assertGreater(time.monotonic() - started, 0.05)
        self.assertEqual(box.waits, 1)

    def test_wait_room_times_out_while_full(self):
        box = BoundedMailbox(max_bytes=200)
        box.put(("hidden", {}, b"x" * 100))
        self.assertFalse(box.wait_room(150, timeout=0.05))

    def test_busy_send_can_be_retried_with_its_number(self):
        value = session(bound=300)
        with mock.patch.object(BoundedMailbox, "wait_room", return_value=False):
            with self.assertRaises(SendBusy):
                value.send("a", "hidden", {"epoch": 0}, b"x" * 100, n=0)
        self.assertEqual(value.inbox[1].qsize(), 0)
        value.send("a", "hidden", {"epoch": 0}, b"x" * 100, n=0)
        self.assertEqual(value.inbox[1].qsize(), 1)
        value.send("a", "hidden", {"epoch": 0}, b"x" * 100, n=0)  # a duplicate is still dropped
        self.assertEqual(value.inbox[1].qsize(), 1)

    def test_epoch_changes_while_numbered_activation_waits_for_room(self):
        value = session(bound=300)
        def reset_before_delivery(size, items):
            value.epoch += 1
            return True
        with mock.patch.object(value.inbox[1], "wait_room", side_effect=reset_before_delivery):
            value.send("a", "hidden", {"epoch": 0}, b"old", n=0)
        self.assertTrue(value.inbox[1].empty())
        self.assertNotIn("sent", value.contributors["a"])

    def test_sender_waits_for_room_instead_of_failing(self):
        value = session(bound=300)
        value.send("a", "hidden", {"epoch": 0}, b"x" * 200, n=0)
        threading.Timer(0.1, value.inbox[1].get).start()
        value.send("a", "hidden", {"epoch": 0}, b"x" * 200, n=1)
        self.assertEqual(value.inbox[1].qsize(), 1)
        self.assertLessEqual(value.inbox[1].peak_bytes, 300)

    def test_mailbox_size_is_a_few_calls_or_whole_context(self):
        stage = {
            "fixture": {"max_positions": 8192, "max_tokens": 64, "wire": "f32"},
            "manifest": {"config": {"hidden": 2304}, "plan": {"input_vectors": 4}},
        }
        call = 64 * 2304 * 4 * 4
        with mock.patch.dict(os.environ, {"YGARATY_MAILBOX_CALLS": "4"}):
            self.assertEqual(mailbox_bytes(stage), 4 * call)
        with mock.patch.dict(os.environ, {"YGARATY_MAILBOX_CALLS": "0"}):
            self.assertEqual(mailbox_bytes(stage), (128 + 8) * call)


if __name__ == "__main__":
    unittest.main()
