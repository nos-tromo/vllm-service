"""Static checks that every CPU image pins torch to the torch of the CUDA base images.

The CPU images used to install ``torch`` unpinned from the PyTorch CPU index, so a rebuild picked up torch 2.16,
which removed ``torch.jit.script`` and ``torch.jit.load``: the GLiNER image no longer built (transformers' DeBERTa-v2
module scripts functions at import) and the VAD image built but could not load Silero's JIT model. These tests read
the Dockerfiles as text, so they need neither Docker nor torch; the build itself is the real check.
"""

import re
from pathlib import Path

import pytest

from eval.tests.test_diarize_image import _installs

DOCKER = Path(__file__).resolve().parents[2] / "docker"
CPU_INDEX = "--index-url https://download.pytorch.org/whl/cpu"
CUDA_BASE = re.compile(r"^FROM docker\.io/pytorch/pytorch:(\d+\.\d+\.\d+)-", re.MULTILINE)
PINNED_TO_THE_BASE = ("torch", "torchaudio")
TORCH_IMAGES = {"asr", "clip", "diarize", "embed", "gliner", "rerank", "vad"}

CPU_DOCKERFILES = sorted(path for path in DOCKER.glob("Dockerfile.*.cpu") if CPU_INDEX in path.read_text())


def _cuda_torch() -> str:
    """Return the torch version of the PyTorch base image the CUDA Dockerfiles build on.

    Returns:
        The one version all of them name in their ``FROM`` line.
    """
    versions = {version for path in DOCKER.glob("Dockerfile.*.cuda") for version in CUDA_BASE.findall(path.read_text())}
    (version,) = versions
    return version


def _requirements(command: str) -> dict[str, str]:
    """Return what an install command says about the packages pinned to the base's torch.

    Args:
        command: One whitespace-normalised install command.

    Returns:
        Each of those packages the command names, with its requirement as written, quotes dropped.
    """
    found: dict[str, str] = {}
    for token in command.split():
        requirement = token.strip("'\"")
        name = re.split(r"[=<>!~\[;@]", requirement, maxsplit=1)[0]
        if name in PINNED_TO_THE_BASE:
            found[name] = requirement
    return found


def test_the_images_that_install_torch_are_the_known_ones() -> None:
    """A new CPU image that installs torch from the CPU index is listed here, and so pinned below."""
    assert {path.name.split(".")[1] for path in CPU_DOCKERFILES} == TORCH_IMAGES


@pytest.mark.parametrize("dockerfile", CPU_DOCKERFILES, ids=lambda path: path.name)
def test_the_cpu_image_pins_torch_to_the_cuda_base(dockerfile: Path) -> None:
    """Every install from the CPU index names torch, and torch and torchaudio at the CUDA base's version."""
    torch = _cuda_torch()
    for install in _installs(dockerfile, CPU_INDEX):
        requirements = _requirements(install)
        assert "torch" in requirements
        assert requirements == {name: f"{name}=={torch}" for name in requirements}
