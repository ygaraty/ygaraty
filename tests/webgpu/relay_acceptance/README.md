# Real-worker relay acceptance

Run on Apple Silicon with Chrome, Ygaraty's server and preparation dependencies, and a coordinator-hosted dense Qwen3.5-0.8B bundle prepared for one stage, one slot, and a 256-position context. From the repository root, set `RELAY_TEST_BUNDLE` to the absolute path of its `bundle.json` and run the following commands.

```sh
work=$(mktemp -d)
sh ygaraty/backends/native/agent/build_metal.sh "$work/ygaraty-agent"
python -m ygaraty.backends.native.prepare_agent --target metal "$RELAY_TEST_BUNDLE" "$work/image.json"
PATH="$work:$PATH" YGARATY_AGENT_IMAGE="$work/image.json" RELAY_TEST_BUNDLE="$RELAY_TEST_BUNDLE" \
    python -m pytest -qs tests/webgpu/relay_acceptance
```

Set `CHROMIUM` to override the default Chrome executable. Each case first advertises an oversized stage context in a test fixture and checks that the real worker receives a refusal with zero reservations. It restores the original context and starts a fresh worker on the same coordinator. The C case also tries a matching geometry with one wrong weight digest and checks that the roster stays empty. The compatible worker then records a greedy control, cancels a different stream, and reuses the same slot. The coordinator observer records accepted token IDs and pauses the replacement worker's first output before it enters the protocol handler. While that turn is live, the test resubmits a captured report from the cancelled turn over authenticated HTTP, omitting its optional send sequence. This tests the generation check independently of duplicate suppression. The ordinary coordinator handler decides what to accept.

The test checks the cancellation event, stale-report acknowledgement, absence of accepted replacement tokens before release, and exact equality of the control and recovery text and token IDs. Local pytest temporary directories contain session credentials and browser logs. Share only the test's summary output.
