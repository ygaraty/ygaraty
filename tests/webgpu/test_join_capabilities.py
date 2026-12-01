"""Join must select and reserve one eligible stage without consuming an incompatible slot."""
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from types import SimpleNamespace

import pytest

from ygaraty.backends.webgpu._legacy.qwen_protocol import SessionProtocol, SignalRejected


@pytest.fixture
def session():
    s = SessionProtocol.__new__(SessionProtocol)
    s.lock, s.args, s.contributors = RLock(), SimpleNamespace(), {}
    s.started, s.state, s.selftest = 0, "waiting", {"cases": []}
    s.say = lambda line: None
    s.files, s.hashes = {}, {}
    s.stages = [
        dict(layers=[i, i+1], names=[], manifest={"layers": [], "plan": {"family": family, "version": 3,
             "contract_version": 1, "required_ops": ["normalize"]}},
             fixture=dict(route="relay", wire="f32", kv="f16", conversations=1, max_tokens=8, max_positions=256))
        for i, family in enumerate(["inkling2", "qwen35"])
    ]
    return s


def browser():
    return dict(version=1, profile="webgpu", families={"qwen35": 16}, plans=[3], contracts=[1],
                ops=["normalize"], routes=["relay"], delivery=["local"], wire=["f32"], kv=["f16"], buffer_bytes=4096)


def test_compatible_preference_strict_slots_and_racing_join(session):
    body = dict(prefer=0, capabilities=browser())
    assert not session.join(body, "local", slot=0)["accepted"]
    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(lambda _: session.join(body, "local"), range(2)))
    winner, = [r for r in replies if r["accepted"]]
    assert winner["assignment"]["layers"] == [1, 2]
    # A legacy client can still take the free first slot.
    assert session.join({}, "local")["assignment"]["layers"] == [0, 1]


@pytest.mark.parametrize("override", [dict(plans=[2]), dict(contracts=[2]), dict(ops=[]), dict(routes=["webrtc"]),
                                      dict(kv=["f32"]), dict(wire=["f16"]), dict(delivery=["spaces"])])
def test_unsupported_requirements_leave_no_reservation(session, override):
    assert not session.join({"capabilities": dict(browser(), **override)}, "local")["accepted"]
    assert not session.contributor_roster().records


def test_invalid_profile_does_not_downgrade(session):
    with pytest.raises(SignalRejected) as err:
        session.join({"capabilities": {"version": True}}, "local")
    assert err.value.status == 400
    assert not session.contributors


def test_image_offer_is_unreserved_and_confirmation_pins_weights(session):
    body = dict(capabilities=dict(version=1, profile="image", layers=[1, 2], stages=2, capacity=256, chunk=8))
    session.stages[1]["names"] = ["weight"]
    session.files["weight"] = (None, 0, 4)
    session.hashes["weight"] = "original"
    offer = session.join(body, "local")
    assert offer["offer"]["stage"] == 1 and not session.contributor_roster().records
    session.hashes["weight"] = "changed"
    assert not session.join(dict(body, confirm=offer["confirm"]), "local")["accepted"]
    current = session.join(body, "local")
    assert session.join(dict(body, confirm=current["confirm"]), "local")["accepted"]
    assert not session.join(dict(body, confirm=current["confirm"]), "local")["accepted"]


def test_capacity_refusal_reports_the_matching_layer_range_without_reserving(session):
    caps = dict(version=1, profile="image", layers=[1, 2], stages=2, capacity=256, chunk=8)
    session.stages[1]["fixture"]["max_positions"] = 512
    reply = session.join(dict(capabilities=caps), "local")
    assert not reply["accepted"] and not session.contributor_roster().records
    assert reply["reason"] == session.last_refusal == "This image supports 256 positions; the session requires 512"
