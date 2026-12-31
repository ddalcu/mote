"""Test the real NVRTC kernel sources with nvcc on the local CUDA device."""

import argparse
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def compile_and_test(case, memcheck):
    included = set()

    def inline(name):
        # The engine de-duplicates in-tree includes. nvcc already has
        # stdint definitions that the NVRTC preamble normally supplies.
        if name in included:
            return ""
        included.add(name)
        lines = []
        for line in (HERE.parent / "kernels" / name).read_text().splitlines():
            if line.startswith('#include "'):
                line = inline(line.split('"')[1])
            if not line.startswith(("typedef unsigned long long uint64_t;", "typedef long long int64_t;")):
                lines.append(line)
        return "\n".join(lines)

    names = ["attn_mma"] if case == "attn" else ["gdn_scan", "gdn_packet", "gdn_apply"]
    kernels = "\n".join(inline(f"cuda/{name}.cu") for name in names)
    wrapper = (HERE / f"{case}_cuda.cpp").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / case
        source = binary.with_suffix(".cu")
        source.write_text(wrapper.replace("// CUDA_SOURCES", kernels))
        subprocess.run(["nvcc", "-arch=native", "-O3", "--use_fast_math", "-std=c++17",
                        str(source), "-o", str(binary)], check=True)
        prefix = ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1"] if memcheck else []
        subprocess.run([*prefix, str(binary)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memcheck", action="store_true")
    options = parser.parse_args()
    for case in ("gdn", "attn"):
        compile_and_test(case, options.memcheck)
