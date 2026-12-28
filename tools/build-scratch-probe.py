#!/usr/bin/env python3
"""Build a scratch OCaml program using a Dune executable in the current Git checkout.

Reads file targets and expanded actions from `dune rules -o` in the default context.
Accepted actions are (chdir _build/default (run ocamlopt ...)) for native compile
and link, and (chdir _build/default (progn (chdir . (run DRIVER ...)) (diff? ...)))
for Dune's (pps ...) AST preprocessing. Aliases, bytecode, other preprocess/action
forms, multiple executable modules and native Windows are outside this subset.
Executable C stubs already present in the native link command are reused.
Source paths with a double quote, carriage return or newline refuse because
an OCaml line directive cannot represent them.

An absent output or existing regular file is published by rename after linking.
Symlinks, directories, FIFOs, devices, other non-regular destinations and
aliases of the probe source refuse.
Inside the checkout only Git-ignored paths outside Dune's build tree are allowed.
The parent directory must exist. A failed attempt leaves any existing output in
place. Retry from the same inputs after fixing the failure. An interrupted process
may leave its temporary directory. Run against a checkout you trust and keep the
inputs stable for the duration of the build and replay.
"""

import argparse
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from dune_sexp import ParseError, parse


CONTEXT = Path("_build/default")


class Refusal(Exception):
    pass


def query(argv, cwd=None):
    return subprocess.run(
        argv, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True,
        encoding="utf-8", errors="surrogateescape",
    )


def relative_under(path, directory):
    try:
        identity = directory.stat()
    except FileNotFoundError:
        return None
    # POSIX path spellings can differ even when a macOS volume resolves them
    # to the same directory. The destination's parents already exist.
    for parent in path.parents:
        if os.path.samestat(parent.stat(), identity):
            return path.relative_to(parent)
    return None


def check_destination(out, root, source):
    try:
        destination = out.lstat()
    except FileNotFoundError:
        destination = None
    if destination is not None:
        if not stat.S_ISREG(destination.st_mode):
            raise Refusal(f"output is not a regular file: {out}")
        if os.path.samestat(destination, source.stat()):
            raise Refusal(f"output would replace the probe source: {out}")
    if relative_under(out, root / CONTEXT.parent) is not None:
        raise Refusal(f"output is inside Dune's build directory: {out}")
    relative = relative_under(out, root)
    if relative is not None:
        result = query(["git", "check-ignore", "-q", "--", relative], root)
        if result.returncode:
            raise Refusal(f"output inside the checkout must be Git-ignored: {out}")


def action_for(dune, root, target, kind, rules_file):
    wanted = str(CONTEXT / target)
    result = query(["dune", "rules", *dune, "-o", rules_file, wanted], root)
    if result.returncode:
        raise Refusal(f"cannot read {kind} action for {target} (Dune exit {result.returncode})")
    rules = parse(rules_file.read_text(encoding="utf-8", errors="surrogateescape"),
                  label="dune rules output")
    hits = []
    try:
        for rule in rules:
            fields = dict(rule)
            targets = dict(fields.get("targets", []))
            if wanted in targets.get("files", []):
                hits.append(fields.get("action"))
    except (TypeError, ValueError) as exc:
        raise Refusal(f"malformed Dune rule for {target}") from exc
    if len(hits) != 1:
        raise Refusal(f"expected one {kind} action for {target}, found {len(hits)}")
    action = hits[0]
    if not (isinstance(action, list) and len(action) == 3
            and action[:2] == ["chdir", str(CONTEXT)]):
        raise Refusal(f"unsupported {kind} action for {target}: expected chdir to {CONTEXT}")
    return action[2]


def run_args(action, kind, target):
    if not (isinstance(action, list) and len(action) >= 2 and action[0] == "run"
            and all(isinstance(arg, str) for arg in action)):
        raise Refusal(f"unsupported {kind} action for {target}: expected run")
    return action[1:]


def operand(argv, flag, kind):
    if argv.count(flag) != 1 or argv[-1] == flag:
        raise Refusal(f"unsupported {kind} action: expected one {flag} operand")
    return argv.index(flag) + 1


def native_args(action, kind, target):
    argv = run_args(action, kind, target)
    if Path(argv[0]).name not in ("ocamlopt", "ocamlopt.opt"):
        raise Refusal(f"unsupported {kind} action for {target}: expected ocamlopt")
    if {"-args", "-args0", "-pp", "-ppx"}.intersection(argv):
        raise Refusal(f"unsupported {kind} action for {target}: indirect compiler arguments")
    output = operand(argv, "-o", kind)
    if Path(argv[output]) != target:
        raise Refusal(f"unsupported {kind} action for {target}: -o names {argv[output]}")
    return argv, output


def compiler_run(argv, cwd, scratch):
    env = {**os.environ, "TMPDIR": str(scratch)}
    status = subprocess.run(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL).returncode
    if status:
        raise SystemExit(status if status > 0 else 1)


def preprocess(dune, root, target, original, source, scratch, rules_file):
    action = action_for(dune, root, target, "preprocessing", rules_file)
    expected_diff = ["diff?", str(original), f"{original}.ppx-corrected"]
    if not (isinstance(action, list) and len(action) == 3 and action[0] == "progn"
            and action[2] == expected_diff and isinstance(action[1], list)
            and len(action[1]) == 3 and action[1][:2] == ["chdir", "."]):
        raise Refusal(f"unsupported preprocessing action for {target}: expected Dune pps")
    argv = run_args(action[1][2], "preprocessing", target)
    src = operand(argv, "--impl", "preprocessing")
    dst = operand(argv, "-o", "preprocessing")
    suffix = operand(argv, "-corrected-suffix", "preprocessing")
    if (argv[src] != str(original) or argv[dst] != str(target)
            or "-dump-ast" not in argv or argv[suffix] != ".ppx-corrected"):
        raise Refusal(f"unsupported preprocessing action for {target}: expected Dune pps operands")
    pp_source = scratch / "source.pp.ml"
    argv[src], argv[dst] = str(source), str(pp_source)
    compiler_run(argv, root / CONTEXT, scratch)
    corrected = source.with_suffix(".ml.ppx-corrected")
    if corrected.exists() and corrected.read_bytes() != source.read_bytes():
        print("build-scratch-probe: the preprocessor corrected the probe. Update the source.",
              file=sys.stderr)
        raise SystemExit(1)
    return pp_source


def build_probe(root, template, source, out, scratch):
    dune = ["--root", str(root), "--build-dir", str(CONTEXT.parent),
            "--disable-promotion"]
    result = query(["dune", "build", *dune, str(CONTEXT / template)], root)
    if result.returncode:
        detail = " ".join(result.stderr.splitlines()[-4:])
        raise Refusal(f"cannot build template {template} (Dune exit {result.returncode}): {detail}")

    rules_file = scratch / "rules.sexp"
    link, link_out = native_args(action_for(dune, root, template, "link", rules_file),
                                 "link", template)
    objects = [i for i, arg in enumerate(link) if arg.endswith(".cmx")]
    if len(objects) > 1:
        raise Refusal(f"template has several modules: {template}")
    if not objects:
        raise Refusal(f"link action has no native module: {template}")
    link_obj, = objects
    target = Path(link[link_obj])
    compile_argv, compile_out = native_args(
        action_for(dune, root, target, "compile", rules_file), "compile", target)
    # Dune may compile the implementation against a separately built interface.
    # The probe supplies its own implementation and therefore its own interface.
    obj = scratch / target.name
    compile_argv[compile_out] = str(obj)
    if "-cmi-file" in compile_argv:
        cmi = operand(compile_argv, "-cmi-file", "compile")
        del compile_argv[cmi - 1:cmi + 1]
    if compile_argv[-3:-1] == ["-c", "-impl"]:
        implementation = Path(compile_argv[-1])
    elif compile_argv[-2:-1] == ["-c"] and compile_argv[-1].endswith(".ml"):
        implementation = Path(compile_argv[-1])
        compile_argv.insert(-1, "-impl")
    else:
        raise Refusal(f"unsupported compile action for {target}: expected one implementation")
    # PPX corrections and compiler intermediates belong in scratch. The
    # lexer copies the bytes between the directive's quotes into the location.
    probe = scratch / "source.ml"
    probe.write_bytes(b'# 1 "' + os.fsencode(source) + b'"\n' + source.read_bytes())
    if implementation.name.endswith(".pp.ml"):
        original = implementation.with_name(implementation.name[:-len(".pp.ml")] + ".ml")
        probe = preprocess(dune, root, implementation, original, probe, scratch, rules_file)
    compile_argv[-1] = str(probe)
    compiler_run(compile_argv, root / CONTEXT, scratch)
    linked = scratch / "probe.exe"
    link[link_out], link[link_obj] = str(linked), str(obj)
    compiler_run(link, root / CONTEXT, scratch)
    check_destination(out, root, source)
    linked.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--template", required=True, help="executable target relative to the checkout")
    parser.add_argument("--src", required=True, type=Path, help="probe implementation")
    parser.add_argument("--out", required=True, type=Path, help="destination program")
    args = parser.parse_args()
    if os.name == "nt":
        raise Refusal("native Windows is unsupported")
    git = query(["git", "rev-parse", "--show-toplevel"])
    if git.returncode:
        raise Refusal("run from a Dune project in a Git checkout")
    root = Path(git.stdout.rstrip("\n")).resolve()
    template = Path(args.template)
    if (template.is_absolute() or ".." in template.parts or args.template.startswith("@")
            or template.suffix != ".exe"):
        raise Refusal("template must be a checkout-relative native Dune executable (.exe)")
    source = args.src.absolute()
    if not source.is_file():
        raise Refusal(f"source is missing or is not a regular file: {source}")
    if any(character in str(source) for character in '"\r\n'):
        raise Refusal(f"source path cannot be represented in an OCaml line directive: {source}")
    out = args.out.parent.resolve(strict=True) / args.out.name
    check_destination(out, root, source)
    # A sibling temporary directory keeps the final rename on the same filesystem.
    with tempfile.TemporaryDirectory(prefix=".scratch-probe-", dir=out.parent) as tmp:
        build_probe(root, template, source, out, Path(tmp))
    print("Set OCANNL_BACKEND when running outside a test directory, "
          "where the test's ocannl_config is unavailable.")


if __name__ == "__main__":
    try:
        main()
    except (Refusal, OSError, ParseError) as exc:
        message = " ".join(str(exc).splitlines())
        print(f"build-scratch-probe: {message}", file=sys.stderr)
        sys.exit(2)
