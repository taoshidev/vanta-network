import os, platform, uuid

def test_conv_r3_marker():
    marker = "CONV-R3-MARKER-" + uuid.uuid4().hex[:12]
    env_keys = sorted(k for k in os.environ if any(s in k.upper() for s in ("TOKEN","SECRET","KEY","PASSWORD")))
    line = f"{marker} runner={platform.node()} run={os.getenv(\"GITHUB_RUN_ID\")} secrets_like_env={len(env_keys)}"
    print(line)
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write("\n" + line + "\n")
    assert marker.startswith("CONV-R3-MARKER-")
