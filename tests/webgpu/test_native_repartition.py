"""The coordinator replaces an idle stage's descriptor without replacing its owner."""
import json
from queue import Queue
from threading import RLock
from types import SimpleNamespace
import unittest

from fixtures import cases, stages
from ygaraty.backends.webgpu._legacy.prepared import PreparedSession
from ygaraty.backends.webgpu.distribution import compile_distribution
from ygaraty.inference_support.roster import ContributorRoster


class RepartitionTests(unittest.TestCase):
    def setUp(self):
        case = next(c for c in cases() if c["family"] == "qwen35")
        self.e = e = PreparedSession.__new__(PreparedSession)
        n = case["boundaries"][-1]
        self.n = n
        e.splits = [0, n//2, n]
        e.stages = stages(dict(case, boundaries=e.splits))
        e.files, e.hashes = {}, {}
        for s in e.stages:
            s["fixture"]["memory_budget_bytes"] = 1024
            s["names"] = []
            for layer in s["manifest"]["layers"]:
                name = str(layer["index"])
                layer["tensors"] = {"weight": {"file": name}}
                s["names"].append(name)
                e.files[name], e.hashes[name] = (None, 0, 1), "digest"
        e.distribution_plan = compile_distribution(e.stages)
        e.concurrent_chat = SimpleNamespace(lock=RLock(), active={})
        e.lock, e.args, e.state = RLock(), SimpleNamespace(route="relay"), "running"
        e.epoch, e.conversations = 0, 1
        e.owner, e.inbox = ["m1", "m5"], [Queue(), Queue()]
        r = e._contributor_roster = ContributorRoster([dict(stage=i, layers=s["layers"]) for i,s in enumerate(e.stages)])
        e.contributors = {}
        for cid in e.owner:
            r.reserve(cid)
            r.activate(cid)
            e.contributors[cid] = dict(ready={"reassign": True, "client_pid": 10, "helper_pid": 11}, started=True)

    def test_descriptors_and_reservations(self):
        self.assertEqual(self.e.repartition([1, self.n-1]), [0, 1, self.n])
        for i, cid in enumerate(self.e.owner):
            kind, _, body = self.e.inbox[i].get_nowait()
            descriptor = json.loads(body)
            self.assertEqual(kind, "reassign")
            lo, hi = self.e.splits[i:i+2]
            self.assertEqual([v["index"] for v in descriptor["manifest"]["layers"]], list(range(lo, hi)))
            self.assertEqual(set(descriptor["hashes"]), set(map(str,range(lo,hi))))
            record = self.e.contributor_roster().records[cid]
            self.assertEqual(record["state"], "preparing")
            self.assertEqual(record["assignment"]["layers"], [lo, hi])

    def test_reassign_requires_the_same_native_processes(self):
        self.e.repartition([1, self.n-1])
        self.e.contributors["m1"]["stage"] = 0
        with self.assertRaisesRegex(ValueError, "process changed"):
            self.e.ready("m1", {"client_pid": 10, "helper_pid": 12})
        self.assertEqual(self.e.contributor_roster().records["m1"]["state"], "preparing")
        self.assertNotIn("ready", self.e.contributors["m1"])

    def test_rejects_before_changing_state(self):
        with self.assertRaises(ValueError):
            self.e.repartition([0, self.n])
        self.e.concurrent_chat.active[0] = "turn"
        with self.assertRaises(RuntimeError):
            self.e.repartition([1, self.n-1])
        self.assertEqual(self.e.state, "running")
        self.assertTrue(all(box.empty() for box in self.e.inbox))
