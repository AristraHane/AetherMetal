# Copyright (c) 2026 @hane.fly
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Run the production tile scratch decision on a Mac without submitting GPU work."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def extract(source, start, stop):
    if source.count(start) != 1:
        raise ValueError("expected one allocation or publication site")
    first = source.index(start)
    return source[first:source.index(stop, first)]


def main():
    source = (HERE.parents[1] / "userland/metal/driver/RenderEncoder.mm").read_text()
    fixture = (HERE / "tile_scratch.mm").read_text()
    for placeholder, start, stop in (
        ("ALLOCATION", "        const uint8_t common = _tileWrites", "        block.sampleBase = scratch->_address;"),
        ("PUBLICATION", "        self->_tileScratch = self->_owner", "    }];"),
    ):
        marker = "    // " + placeholder
        if fixture.count(marker) != 1:
            raise ValueError("incomplete fixture")
        fixture = fixture.replace(marker, extract(source, start, stop))

    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        path = tmp / "tile_scratch.mm"
        path.write_text(fixture)
        env = dict(os.environ, TMPDIR=directory + os.sep, CLANG_MODULE_CACHE_PATH=str(tmp / "modules"))
        program = tmp / "check"
        subprocess.run(["xcrun", "--sdk", "macosx", "clang++", "-std=c++20", "-fno-modules", "-fobjc-arc",
                        "-O1", "-Wall", "-Wextra", "-Werror", "-fsanitize=address,undefined",
                        "-fno-sanitize-recover=all", "-framework", "Foundation", path, "-o", program],
                       env=env, cwd=tmp, check=True)
        subprocess.run([program], env=env, cwd=tmp, check=True)


if __name__ == "__main__":
    main()
