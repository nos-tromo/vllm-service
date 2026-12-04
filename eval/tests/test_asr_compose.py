"""The audio limits compose gives the vLLM asr service.

Read from ``docker/compose.yaml``; no container is started.
"""

import re
from pathlib import Path

import yaml

COMPOSE = Path(__file__).resolve().parents[2] / "docker" / "compose.yaml"

# Whisper's rate, and what Nextext re-encodes every upload to: mono float32.
BYTES_PER_SECOND = 16000 * 4


def _default(environment: dict[str, object], variable: str) -> int:
    """Return the compose default of one interpolated setting.

    Args:
        environment: The service's ``environment:`` mapping.
        variable: The setting, written there as ``${VARIABLE:-default}``.

    Returns:
        The default as an integer.
    """
    match = re.fullmatch(rf"\$\{{{variable}:-(\d+)\}}", str(environment[variable]))
    assert match is not None, environment[variable]
    return int(match.group(1))


def test_the_byte_cap_admits_what_the_duration_cap_allows() -> None:
    """The PCM byte cap must not reject audio the duration cap accepts.

    vLLM's own byte default (256 MiB) is 70 minutes of 16 kHz mono, far under
    the duration compose sets, so an unset byte cap is the one that binds.
    """
    environment = yaml.safe_load(COMPOSE.read_text())["services"]["asr"]["environment"]
    seconds = _default(environment, "VLLM_MAX_AUDIO_DECODE_DURATION_S")
    assert _default(environment, "VLLM_MAX_AUDIO_DECODE_BYTES") >= seconds * BYTES_PER_SECOND
