"""Locate the encoder in both system and isolated simulation environments."""

import shutil


def ffmpeg_executable() -> str:
    executable = shutil.which("ffmpeg")
    if executable:
        return executable

    # DexSim installs imageio-ffmpeg, which ships an executable on Linux.
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()
