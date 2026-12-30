#!/usr/bin/env python3
# Purpose: Verifies toolchain pins, SHA-256 sums, ABI parity, Blood style, docs links, and CI workflow hardening.
# Needs: Python 3.
# Run: python3 scripts/hygiene.py
"""Repository consistency, ABI parity, and documentation link checks."""

from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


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
    cli_ver = re.search(r'version:\s*"(\d+\.\d+\.\d+)"', read("apps/heme/package.blood"))
    assert heme_ver and cuda_ver and cli_ver, (
        "heme, cuda, and apps/heme packages must declare semver versions"
    )
    assert heme_ver.group(1) == cuda_ver.group(1) == cli_ver.group(1), (
        f"package version mismatch: heme={heme_ver.group(1)} vs cuda={cuda_ver.group(1)} "
        f"vs cli={cli_ver.group(1)}"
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

    sums_path = ROOT / ".github/actions/setup/blood-toolchain.sha256"
    assert sums_path.is_file(), f"missing pinned Blood toolchain checksums file: {sums_path.relative_to(ROOT)}"
    sums_entries: dict[str, str] = {}
    for lineno, raw_line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        assert len(parts) == 2 and re.fullmatch(r"[0-9a-f]{64}", parts[0]), (
            f"malformed checksum line {lineno} in {sums_path.relative_to(ROOT)}: {raw_line!r}"
        )
        assert parts[1] not in sums_entries, (
            f"duplicate checksum entry for {parts[1]} in {sums_path.relative_to(ROOT)}"
        )
        sums_entries[parts[1]] = parts[0]
    expected_assets = (
        f"blood-{ver}-linux-x86_64.tar.gz",
        f"blood-{ver}-linux-arm64.tar.gz",
        f"blood-{ver}-macos-arm64.tar.gz",
        f"blood-{ver}-windows-x86_64.zip",
        f"blood-{ver}-install.sh",
        f"blood-{ver}-install.ps1",
    )
    missing_assets = [a for a in expected_assets if a not in sums_entries]
    assert not missing_assets, (
        f"{sums_path.relative_to(ROOT)} missing digests for Blood {ver}: {missing_assets}"
    )
    return ver


def check_abi_parity() -> None:
    api_h = read("cuda/api.h")
    abi_b = read("cuda/abi.blood")
    pkg_b = read("cuda/package.blood")
    bridge_c = read("cuda/bridge.c")

    c_enums = dict(
        re.findall(
            r"\b(HEME_ABI|HEME_RANK|HEME_DEVICE_NAME_LEN|HEME_COMM_ID_MAX|HEME_IPC_HANDLE_SIZE|HE_[A-Z0-9_]+)\s*=\s*(-?\d+)",
            api_h,
        )
    )
    b_consts = dict(re.findall(r"priv const ([A-Z0-9_]+):\s*(?:u64|i32|u32)\s*=\s*(-?\d+)", abi_b))
    assert c_enums and b_consts, "failed to parse C or Blood ABI constants"

    mirrored: set[str] = set()
    for bname, bval in b_consts.items():
        if bname == "MAX_RANK":
            cname = "HEME_RANK"
        elif bname == "DEVICE_NAME_LEN":
            cname = "HEME_DEVICE_NAME_LEN"
        elif bname == "COMM_ID_MAX":
            cname = "HEME_COMM_ID_MAX"
        elif bname == "IPC_HANDLE_SIZE":
            cname = "HEME_IPC_HANDLE_SIZE"
        elif bname.startswith("STATUS_"):
            cname = "HE_" + bname[len("STATUS_"):]
        elif bname.startswith("OP_"):
            cand = "HE_" + bname[len("OP_"):]
            cname = cand if cand in c_enums else ("HE_" + bname)
        elif bname.startswith(("DTYPE_", "MATH_", "KIND_", "PAD_", "REDUCE_OP_", "QUANT_")):
            cname = "HE_" + bname
        else:
            raise AssertionError(f"unexpected Blood ABI constant: {bname}")
        assert cname in c_enums, f"missing {cname} in cuda/api.h"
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
    abi_syms = set(re.findall(r'=\s*"(heme_\w+)"', abi_b))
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

    for wf in sorted((ROOT / ".github/workflows").glob("*.yml")):
        wf_text = wf.read_text(encoding="utf-8")
        assert re.search(r"^permissions:", wf_text, re.M), (
            f"{wf.relative_to(ROOT)} must declare top-level `permissions:`"
        )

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


def strip_blood_noncode(text: str) -> str:
    """Replace Blood comments and string/char literal bodies with spaces, preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # Line comment: // ...
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        # Raw string literal: r#"..."# (with 1+ hashes)
        if ch == "r" and i + 1 < n and text[i + 1] == "#":
            j = i + 1
            while j < n and text[j] == "#":
                j += 1
            if j < n and text[j] == '"':
                hashes = j - (i + 1)
                closing = '"' + "#" * hashes
                end = text.find(closing, j + 1)
                end = n if end == -1 else end + len(closing)
                for k in range(i, end):
                    out.append("\n" if text[k] == "\n" else " ")
                i = end
                continue
        # Regular string literal: "..."
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                c = text[i]
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == "\\" and i < n:
                    out.append("\n" if text[i] == "\n" else " ")
                    i += 1
                elif c == '"':
                    break
            continue
        # Character literal: '...'
        if ch == "'":
            out.append(" ")
            i += 1
            while i < n:
                c = text[i]
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == "\\" and i < n:
                    out.append("\n" if text[i] == "\n" else " ")
                    i += 1
                elif c == "'":
                    break
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def check_blood_style() -> None:
    lint_cfg = json.loads(read("blood-lint.json"))
    assert lint_cfg.get("lexicon") is True, (
        "blood-lint.json must enable Blood lexicon checks (`\"lexicon\": true`)"
    )

    blood_files = sorted(
        p for p in ROOT.rglob("*.blood")
        if not any(part in {".git", ".blood", "build"} for part in p.relative_to(ROOT).parts)
    )
    assert blood_files, "expected .blood source files in repository"

    problems: list[str] = []
    for path in blood_files:
        rel = path.relative_to(ROOT)
        raw = path.read_text(encoding="utf-8")
        if "\r" in raw:
            problems.append(f"{rel}: contains CR/CRLF line endings")
        lines = raw.splitlines()
        for lineno, line in enumerate(lines, 1):
            if line != line.rstrip(" \t"):
                problems.append(f"{rel}:{lineno}: trailing whitespace")

        # Validate tuned-kernel 3-line headers (`blood guide style`).
        if lines and lines[0].startswith("// Kernel:"):
            if len(lines) < 4:
                problems.append(f"{rel}: incomplete tuned-kernel header")
            else:
                ref_m = re.match(r"^// Reference: ([^#\s]+)#(.+)$", lines[1])
                test_m = re.match(r"^// Test: ([^#\s]+)#(.+)$", lines[2])
                if not ref_m:
                    problems.append(f"{rel}:2: malformed tuned-kernel Reference line")
                else:
                    ref_path, ref_sym = ref_m.group(1), ref_m.group(2)
                    ref_file = ROOT / ref_path
                    if not ref_file.is_file():
                        problems.append(f"{rel}:2: missing Reference file {ref_path}")
                    else:
                        ref_text = ref_file.read_text(encoding="utf-8")
                        sym_pat = rf"\b(?:fn|struct|enum|layer)\s+{re.escape(ref_sym)}\b"
                        if not re.search(sym_pat, ref_text):
                            problems.append(
                                f"{rel}:2: Reference symbol `{ref_sym}` not found in {ref_path}"
                            )
                if not test_m:
                    problems.append(f"{rel}:3: malformed tuned-kernel Test line")
                else:
                    test_path, test_title = test_m.group(1), test_m.group(2)
                    test_file = ROOT / test_path
                    if not test_file.is_file():
                        problems.append(f"{rel}:3: missing Test file {test_path}")
                    else:
                        test_text = test_file.read_text(encoding="utf-8")
                        if f'test "{test_title}"' not in test_text:
                            problems.append(
                                f"{rel}:3: Test title `{test_title}` not found in {test_path}"
                            )
                if not lines[3].startswith("namespace "):
                    problems.append(
                        f"{rel}:4: expected `namespace` immediately after 3-line kernel header"
                    )

        stripped = strip_blood_noncode(raw)
        for lineno, code_line in enumerate(stripped.splitlines(), 1):
            if code_line.rstrip().endswith(";"):
                problems.append(f"{rel}:{lineno}: trailing semicolon in Blood source")
            if re.search(r"\bunsafe\b", code_line):
                problems.append(f"{rel}:{lineno}: forbidden `unsafe` token in Blood source")
            if re.search(r"\.copy\(\s*\)", code_line):
                problems.append(f"{rel}:{lineno}: use `.clone()` instead of zero-arg `.copy()`")

    assert not problems, "Blood style hygiene failures:\n  " + "\n  ".join(problems)


def main() -> int:
    ver = check_versions()
    check_abi_parity()
    check_blood_style()
    check_markdown_links()
    check_workflows()
    print(
        f"Hygiene OK: Blood {ver}, ABI parity, Blood style, package versions, "
        "docs links, and workflows verified."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
