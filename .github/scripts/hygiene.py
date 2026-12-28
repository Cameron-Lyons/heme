#!/usr/bin/env python3
"""Repository consistency, ABI parity, and documentation link checks."""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def check_versions() -> str:
    ws = read("workspace.blood")
    m = re.search(r'toolchain:\s*"(\d+\.\d+\.\d+)"', ws)
    assert m, "workspace.blood must pin an exact semver toolchain"
    ver = m.group(1)

    lock = read("package.lock")
    expected_ref = f'ref: "refs/tags/v{ver}"'
    assert expected_ref in lock, (
        f"package.lock must pin Blood deps to {expected_ref} "
        f"(run `blood pkg update`)"
    )

    heme_ver = re.search(r'version:\s*"(\d+\.\d+\.\d+)"', read("heme/package.blood"))
    cuda_ver = re.search(r'version:\s*"(\d+\.\d+\.\d+)"', read("cuda/package.blood"))
    assert heme_ver and cuda_ver, "heme and cuda packages must declare semver versions"
    assert heme_ver.group(1) == cuda_ver.group(1), (
        f"package version mismatch: heme={heme_ver.group(1)} vs cuda={cuda_ver.group(1)}"
    )

    readme = read("README.md")
    assert f"Install Blood **{ver}**" in readme, (
        f"README.md setup instructions must reference Blood **{ver}**"
    )

    guide = read("docs/guide.md")
    assert f"Use [Blood {ver}](https://github.com/anomalyco/blood/releases/tag/v{ver})" in guide, (
        f"docs/guide.md setup link must reference Blood {ver}"
    )
    assert f"blood toolchain use {ver}" in guide, (
        f"docs/guide.md must run `blood toolchain use {ver}`"
    )
    return ver


def check_abi_parity() -> None:
    api_h = read("cuda/native/api.h")
    abi_b = read("cuda/abi.blood")
    pkg_b = read("cuda/package.blood")
    bridge_c = read("cuda/bridge.c")

    c_enums = dict(re.findall(r"\b(HEME_ABI|HEME_RANK|HE_[A-Z0-9_]+)\s*=\s*(-?\d+)", api_h))
    b_consts = dict(re.findall(r"priv const ([A-Z0-9_]+):\s*(?:u64|i32)\s*=\s*(-?\d+)", abi_b))
    assert c_enums and b_consts, "failed to parse C or Blood ABI constants"

    mirrored: set[str] = set()
    for bname, bval in b_consts.items():
        if bname == "MAX_RANK":
            cname = "HEME_RANK"
        elif bname.startswith("STATUS_"):
            cname = "HE_" + bname[len("STATUS_"):]
        elif bname.startswith("OP_"):
            cname = "HE_" + bname[len("OP_"):]
        else:
            raise AssertionError(f"unexpected Blood ABI constant: {bname}")
        assert cname in c_enums, f"missing {cname} in cuda/native/api.h"
        assert c_enums[cname] == bval, (
            f"ABI value mismatch: {bname}={bval} vs {cname}={c_enums[cname]}"
        )
        mirrored.add(cname)

    c_only = {"HEME_ABI", "HE_LEAF", "HE_COPY"}
    extra_c = set(c_enums) - mirrored - c_only
    assert not extra_c, f"C enums not mirrored in cuda/abi.blood: {sorted(extra_c)}"

    c_spec = re.search(r"typedef struct \{(.*?)\} HemeSpec;", api_h, re.S)
    b_spec = re.search(r"priv struct Spec \{(.*?)\}", abi_b, re.S)
    assert c_spec and b_spec, "failed to parse HemeSpec or Spec struct"
    c_fields = re.findall(r"uint64_t\s+(\w+)(?:\[HEME_RANK\])?;", c_spec.group(1))
    b_fields = re.findall(r"priv\s+(\w+):", b_spec.group(1))
    assert c_fields == b_fields, f"HemeSpec field mismatch: C={c_fields} vs Blood={b_fields}"

    rank = int(c_enums["HEME_RANK"])
    for arr_field in ("dims", "left", "right"):
        expected = f"priv {arr_field}: [u64; {rank}]"
        assert expected in b_spec.group(1), (
            f"cuda/abi.blood Spec.{arr_field} must have length {rank}"
        )

    pkg_syms = set(re.findall(r'"(heme_\w+)"', pkg_b))
    abi_syms = set(re.findall(r'=\s*"(heme_\w+)";', abi_b))
    c_syms = set(re.findall(r"\b(?:int|void)\s+(heme_\w+)\s*\(", bridge_c))
    assert pkg_syms == abi_syms == c_syms, (
        f"FFI symbol mismatch: package={sorted(pkg_syms)} "
        f"abi={sorted(abi_syms)} bridge.c={sorted(c_syms)}"
    )


def check_markdown_links() -> None:
    md_files = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    broken: list[str] = []
    for md in md_files:
        text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.S)
        for match in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "#", "mailto:")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            resolved = (md.parent / path_part).resolve()
            if not resolved.is_relative_to(ROOT) or not resolved.exists():
                broken.append(f"{md.relative_to(ROOT)}: {target}")
    assert not broken, f"broken relative links: {broken}"


def check_workflows() -> None:
    yml_files = sorted((ROOT / ".github").rglob("*.yml"))
    assert yml_files, "expected workflow/action YAML files under .github/"
    unpinned: list[str] = []
    for yml in yml_files:
        text = yml.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            m = re.match(r"^\s*(?:-\s*)?uses:\s*([^\s#]+)", line)
            if not m:
                continue
            ref = m.group(1).strip("'\"")
            if ref.startswith("./"):
                local_action = ROOT / ref.removeprefix("./")
                assert local_action.exists(), f"{yml.relative_to(ROOT)}:{lineno}: missing local action {ref}"
                continue
            if not re.match(r"^[^@]+@[0-9a-f]{40}$", ref):
                unpinned.append(f"{yml.relative_to(ROOT)}:{lineno}: {ref}")
    assert not unpinned, f"GitHub Actions must be pinned to full commit SHAs: {unpinned}"

    ci = read(".github/workflows/ci.yml")
    assert re.search(r"^permissions:\n  contents: read$", ci, re.M), (
        "ci.yml must declare minimal top-level `permissions: contents: read`"
    )
    assert re.search(r"^concurrency:$", ci, re.M), "ci.yml must declare top-level `concurrency:`"
    jobs_idx = ci.find("\njobs:\n")
    assert jobs_idx != -1, "ci.yml must declare a `jobs:` section"
    jobs_block = ci[jobs_idx + len("\njobs:\n"):]
    job_names = re.findall(r"^  ([a-z][a-z0-9-]*):$", jobs_block, re.M)
    timeouts = re.findall(r"^    timeout-minutes:\s*\d+$", jobs_block, re.M)
    assert job_names and len(timeouts) == len(job_names), (
        f"every job in ci.yml must declare timeout-minutes ({len(timeouts)}/{len(job_names)})"
    )
    assert "ci" in job_names, "ci.yml must declare an aggregator `ci` gate job"
    upstream = [j for j in job_names if j != "ci"]
    needs_match = re.search(r"^  ci:\n(?:    .*\n)*?    needs:\s*\[([^\]]+)\]", jobs_block, re.M)
    assert needs_match, "ci gate job must declare `needs: [...]`"
    needs_jobs = [x.strip() for x in needs_match.group(1).split(",") if x.strip()]
    assert set(needs_jobs) == set(upstream), (
        f"ci gate job needs {needs_jobs} must cover all jobs {upstream}"
    )


def main() -> int:
    ver = check_versions()
    check_abi_parity()
    check_markdown_links()
    check_workflows()
    print(f"Hygiene OK: Blood {ver}, ABI parity, package versions, docs links, and workflows verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
