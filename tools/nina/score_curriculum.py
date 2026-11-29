"""Grade executable coding tasks and exact math and finance answers offline."""

import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
from ctypes import CDLL
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction
from functools import cache
import json
from operator import add, mul, sub, truediv
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .datasets import write_json
else:
    from datasets import write_json


LANGUAGES = {
    "python": ("main.py", (), ("python3", "-I", "-B", "/input/main.py")),
    "c": ("main.c", ("cc", "-std=c11", "-O2", "/input/main.c", "-lm", "-o", "program"), ("./program",)),
    "cpp": ("main.cpp", ("c++", "-std=c++17", "-O2", "/input/main.cpp", "-o", "program"), ("./program",)),
    "javascript": ("main.js", (), ("node", "/input/main.js")),
    "bash": ("main.sh", (), ("bash", "--noprofile", "--norc", "/input/main.sh")),
    "rust": ("main.rs", ("rustc", "--edition=2021", "-O", "/input/main.rs", "-o", "program"), ("./program",)),
    "go": ("main.go", ("go", "build", "-o", "program", "/input/main.go"), ("./program",)),
    "java": ("Main.java", ("javac", "-J-XX:ActiveProcessorCount=2", "-J-Xmx128m", "-d", ".", "/input/Main.java"),
             ("java", "-XX:ActiveProcessorCount=2", "-Xms16m", "-Xmx128m", "-cp", ".", "Main")),
    "ruby": ("main.rb", (), ("ruby", "--disable=gems", "/input/main.rb")),
    "php": ("main.php", (), ("php", "-n", "/input/main.php")),
    "lua": ("main.lua", (), ("lua", "/input/main.lua")),
    "perl": ("main.pl", (), ("perl", "/input/main.pl")),
    "sql": ("main.sql", (), ("sqlite3", "-safe", "-batch", "-bail", "-noheader", "-separator", "|", ":memory:")),
}
ALIASES = {"js": "javascript", "c++": "cpp", "sh": "bash", "sqlite": "sql", "py": "python"}
FENCE = re.compile(r"\A```[^\n]*\n(.*?)\n?```\s*\Z", re.DOTALL)
NUMBER = re.compile(r"[+-]?(?:\d{1,96}/[1-9]\d{0,95}|(?:\d{1,96}(?:\.\d{1,96})?|\.\d{1,96}))\Z", re.ASCII)
FINAL_NUMBER = re.compile(r"\A(?:(?:####|(?:final )?answer\s*:)\s*)?([^\n]*)\Z", re.I)
WORKED = re.compile(r"\ACalculation:\s*([0-9 ()+*/-]{1,96})\nFinal answer:[ \t]*([^\n]+)\Z", re.I)
ARITHMETIC = {ast.Add: add, ast.Sub: sub, ast.Mult: mul, ast.Div: truediv}
SYSTEM_PATH = "/usr/bin:/bin"
LUA_LIBRARY = "liblua5.4.so.0"
LUA_RUNNER = """\
import ctypes as ffi
import sys

lua = ffi.CDLL(sys.argv[1])
state_type = ffi.c_void_p
lua.luaL_newstate.restype = state_type
lua.luaL_openlibs.argtypes = [state_type]
lua.luaL_openlibs.restype = None
lua.luaL_loadfilex.argtypes = [state_type, ffi.c_char_p, ffi.c_char_p]
lua.lua_pcallk.argtypes = [state_type, ffi.c_int, ffi.c_int, ffi.c_int, ffi.c_long, ffi.c_void_p]
lua.lua_close.argtypes = [state_type]
lua.lua_close.restype = None
state = lua.luaL_newstate()
if not state:
    raise SystemExit(1)
try:
    lua.luaL_openlibs(state)
    status = lua.luaL_loadfilex(state, sys.argv[2].encode(), b't')
    if status == 0:
        status = lua.lua_pcallk(state, 0, 0, 0, 0, None)
finally:
    lua.lua_close(state)
raise SystemExit(int(status != 0))
"""

# The launcher receives only trusted commands and inputs. Expected outputs stay
# in the outer process, which checks the return value and stdout for each case.
LAUNCHER = """\
import json, resource, subprocess, sys, tempfile

def limits():
    for name, limit in ((resource.RLIMIT_CPU, 15), (resource.RLIMIT_FSIZE, 16 * 1024 ** 2),
                        (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 64),
                        (resource.RLIMIT_NPROC, 64), (resource.RLIMIT_AS, 3 * 1024 ** 3)):
        resource.setrlimit(name, (limit, limit))

def run(command, input_data, seconds):
    with tempfile.TemporaryFile(dir='/tmp') as output:
        try:
            result = subprocess.run(command, input=input_data.encode(), stdout=output,
                                    stderr=subprocess.DEVNULL, timeout=seconds, preexec_fn=limits)
        except subprocess.TimeoutExpired:
            return {'status': 'timeout'}
        except (OSError, subprocess.SubprocessError):
            return {'status': 'launcher_error'}
        output.seek(0)
        captured = output.read(16385)
    if result.returncode:
        return {'status': 'nonzero_exit'}
    if len(captured) > 16384:
        return {'status': 'oversize_output'}
    try:
        return {'status': 'executed', 'stdout': captured.decode()}
    except UnicodeError:
        return {'status': 'invalid_output'}

request = json.load(sys.stdin)
if request['compile']:
    result = run(request['compile'], '', 25)
    if result['status'] != 'executed':
        print(json.dumps({'compile_status': result['status']}))
        raise SystemExit
tests = []
for input_data in request['inputs']:
    if request['language'] == 'sql':
        with open('/input/main.sql', encoding='utf-8') as source:
            input_data = chr(10).join((input_data, source.read(), ''))
    tests.append(run(request['run'], input_data, 3))
print(json.dumps({'tests': tests}))
"""


def sandbox_command():
    return [
        "bwrap", "--unshare-user", "--unshare-all", "--disable-userns", "--die-with-parent",
        "--new-session", "--clearenv", "--cap-drop", "ALL",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--dev", "/dev",
        "--size", str(192 * 1024**2), "--tmpfs", "/tmp",
        "--size", str(64 * 1024**2), "--tmpfs", "/work", "--chdir", "/work",
        "--setenv", "PATH", SYSTEM_PATH, "--setenv", "HOME", "/tmp",
        "--setenv", "TMPDIR", "/tmp", "--setenv", "GOCACHE", "/tmp/go-cache",
        "--setenv", "GO111MODULE", "off", "--setenv", "GOPROXY", "off",
        "--setenv", "GOSUMDB", "off", "--setenv", "GOMAXPROCS", "2",
    ]


@cache
def sandbox_problem():
    try:
        result = subprocess.run([*sandbox_command(), "--", "/usr/bin/true"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired) as error:
        return str(error)
    return (result.stderr.strip() or f"bwrap exited {result.returncode}") if result.returncode else None


@cache
def rust_toolchain():
    if not Path("/usr/bin/rustup").is_file():
        return None
    try:
        result = subprocess.run(["/usr/bin/rustup", "which", "rustc"], check=True,
                                capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    compiler = Path(result.stdout.strip()).resolve()
    if compiler.name == "rustc" and compiler.is_file() and (compiler.parent.parent / "lib").is_dir():
        return compiler.parent.parent
    return None


def executable(name):
    options = ("lua", "lua5.4", "lua5.3", "luajit") if name == "lua" else (name,)
    for tool in options:
        if path := shutil.which(tool, path=SYSTEM_PATH):
            resolved = Path(path).resolve()
            if resolved.is_relative_to("/usr"):
                return str(resolved)
    return None


@cache
def system_lua_available():
    try:
        CDLL(LUA_LIBRARY)
    except OSError:
        return False
    return True


def language_commands(language):
    filename, compile_args, run_args = LANGUAGES[language]
    sandbox_options = []
    if compile_args:
        compiler = executable(compile_args[0])
        if compiler is None:
            return None
        compile_args = (compiler, *compile_args[1:])
        if language == "rust":
            linker = executable("cc")
            if linker is None:
                return None
            compile_args += ("-C", f"linker={linker}")
            if Path(compiler).name == "rustup":
                toolchain = rust_toolchain()
                if toolchain is None:
                    return None
                sandbox_options += ["--ro-bind", str(toolchain), "/toolchain",
                                    "--setenv", "LD_LIBRARY_PATH", "/toolchain/lib"]
                compile_args = ("/toolchain/bin/rustc", *compile_args[1:])
        if language == "go":
            sandbox_options += ["--setenv", "GOROOT", str(Path(compiler).parent.parent),
                                "--setenv", "GOTELEMETRY", "off"]
        if language == "java":
            java_home = Path(compiler).parent.parent
            sandbox_options += ["--setenv", "LD_LIBRARY_PATH", str(java_home / "lib")]
            config = (java_home / "lib/jvm.cfg").resolve()
            if config.is_relative_to("/etc") and config.parent.name.startswith("java-"):
                sandbox_options += ["--ro-bind", str(config.parent), str(config.parent)]
    if not run_args[0].startswith("./"):
        interpreter = executable(run_args[0])
        if interpreter is not None:
            run_args = (interpreter, *run_args[1:])
        elif language == "lua" and system_lua_available():
            run_args = ("/usr/bin/python3", "-I", "-B", "-c", LUA_RUNNER, LUA_LIBRARY, run_args[1])
        else:
            return None
    return filename, compile_args, run_args, sandbox_options


def cleaned_code(text):
    source = text.strip()
    fence = FENCE.fullmatch(source)
    return (fence[1] if fence else source).strip()


def trimmed_output(text):
    return text.replace("\r\n", "\n").removesuffix("\n")


def run_isolated(language, source, tests, commands):
    filename, compile_args, run_args, sandbox_options = commands
    data = {"language": language, "compile": compile_args, "run": run_args,
            "inputs": [case["stdin"] for case in tests]}
    with TemporaryDirectory(prefix="nina-score-") as staging:
        path = Path(staging)
        (path / filename).write_text(source, encoding="utf-8")
        command = [*sandbox_command(), *sandbox_options, "--ro-bind", str(path), "/input",
                   "--", "/usr/bin/python3", "-I", "-B", "-c", LAUNCHER]
        completed = subprocess.run(command, input=json.dumps(data), text=True, capture_output=True,
                                   timeout=30 + 4 * len(tests))
    if completed.returncode:
        return None
    try:
        result = json.loads(completed.stdout)
    except (ValueError, UnicodeError):
        return None
    if isinstance(result, dict) and "compile_status" in result:
        return result["compile_status"], []
    if not isinstance(result, dict) or not isinstance(result.get("tests"), list) or len(result["tests"]) != len(tests):
        return None
    return None, result["tests"]


def grade_code(case, text):
    language = ALIASES.get(case["language"].lower(), case["language"].lower())
    source = cleaned_code(text)
    reference_exact = source == cleaned_code(case["answer"])
    report = {"language": language, "reference_exact": reference_exact, "executed": False}
    if language not in LANGUAGES or (commands := language_commands(language)) is None:
        return {**report, "correct": None, "status": "tool_unavailable"}
    if problem := sandbox_problem():
        return {**report, "correct": None, "status": "sandbox_unavailable", "detail": problem}
    tests = case["tests"]
    if not 1 <= len(tests) <= 16 or any(
        not isinstance(test.get(key), str) or len(test[key].encode()) > 16384
        for test in tests for key in ("stdin", "stdout")
    ):
        raise ValueError("coding tasks need one to sixteen bounded stdin and stdout cases")
    if not source or "\0" in source or len(source.encode()) > 32768:
        return {**report, "correct": False, "status": "invalid_source"}
    try:
        results = run_isolated(language, source, tests, commands)
    except subprocess.TimeoutExpired:
        return {**report, "correct": False, "status": "sandbox_timeout"}
    except (OSError, UnicodeError) as error:
        return {**report, "correct": None, "status": "sandbox_error", "detail": str(error)}
    if results is None:
        return {**report, "correct": None, "status": "sandbox_error"}
    compile_status, outputs = results
    if compile_status is not None:
        return {**report, "correct": False, "status": f"compile_{compile_status}"}
    passed = sum(output["status"] == "executed" and trimmed_output(output["stdout"]) == trimmed_output(test["stdout"])
                 for output, test in zip(outputs, tests, strict=True))
    return {**report, "executed": True, "correct": passed == len(tests),
            "status": "passed" if passed == len(tests) else "failed_tests",
            "tests_passed": passed, "tests_total": len(tests)}


def parsed_number(text):
    final = FINAL_NUMBER.fullmatch(text.strip())
    if not final or not NUMBER.fullmatch(final[1].strip()):
        return None
    return Fraction(final[1].strip())


def arithmetic(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = arithmetic(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
        return ARITHMETIC[type(node.op)](arithmetic(node.left), arithmetic(node.right))
    raise ValueError("calculation must use numeric literals and basic arithmetic")


def grade_worked(case, text):
    expected = parsed_number(case["grading"]["expected"])
    if expected is None:
        raise ValueError("invalid worked-lesson reference value")
    match = WORKED.fullmatch(text.strip())
    exact = text.strip() == case["answer"].strip()
    if match is None:
        return {"correct": False, "status": "invalid_working", "reference_exact": exact}
    answer = parsed_number(match[2])
    try:
        node = ast.parse(match[1].strip(), mode="eval").body
        if not isinstance(node, ast.BinOp):
            raise ValueError("calculation must include a binary operation")
        value = arithmetic(node)
    except (ArithmeticError, SyntaxError, ValueError):
        return {"correct": False, "status": "invalid_calculation", "reference_exact": exact}
    if case["field"] == "finance":
        with localcontext(prec=110):
            decimal = Decimal(value.numerator) / Decimal(value.denominator)
            value = Fraction(decimal.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return {"correct": answer == expected == value, "status": "parsed", "reference_exact": exact}


def grade(case, text):
    text = text if isinstance(text, str) else ""
    field = case["field"]
    if field == "coding":
        return grade_code(case, text)
    if field not in ("math", "mathematics", "finance"):
        raise ValueError(f"unknown curriculum field {field!r}")
    kind = case.get("grading", {}).get("kind", "exact")
    if kind == "worked":
        return grade_worked(case, text)
    if kind != "exact":
        raise ValueError(f"unknown numerical grading kind {kind!r}")
    expected = parsed_number(case["answer"])
    if expected is None:
        raise ValueError(f"invalid numerical reference {case['answer']!r}")
    actual = parsed_number(text)
    return {"correct": actual == expected, "status": "parsed" if actual is not None else "invalid_number",
            "answer": str(actual) if actual is not None else None,
            "reference_exact": text.strip() == case["answer"].strip()}


def counts(rows):
    return {
        "cases": len(rows), "scored": sum(row["correct"] is not None for row in rows),
        "correct": sum(row["correct"] is True for row in rows),
        "reference_exact": sum(row.get("reference_exact", False) for row in rows),
        "executed": sum(row.get("executed", False) for row in rows),
        "statuses": dict(Counter(row["status"] for row in rows)),
    }


def evaluate(cases, predictions):
    """Evaluate ID-keyed curriculum cases against text strings, without external services."""
    domains = defaultdict(list)
    scores = []
    for case in cases:
        identifier = case["id"]
        if identifier not in predictions:
            raise ValueError(f"missing prediction for {identifier}")
        individual = {"id": identifier, "field": case["field"], **grade(case, predictions[identifier])}
        scores.append(individual)
        domain = individual.get("language", case["field"])
        domains[domain].append(individual)
    return {"total": counts(scores), "by_domain": {key: counts(rows) for key, rows in sorted(domains.items())},
            "predictions": scores}


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".json":
            report = json.load(stream)
            return report["predictions"] if isinstance(report, dict) else report
        return [json.loads(line) for line in stream if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    args = parser.parse_args()
    cases = [row for row in read_rows(args.cases) if row.get("split", args.split) == args.split]
    if not cases:
        parser.error(f"no cases in split {args.split!r}")
    predictions = {row["id"]: row.get("text", row.get("generation", {}).get("output"))
                   for row in read_rows(args.predictions)}
    report = evaluate(cases, predictions)
    write_json(args.out, report)
    print(json.dumps(report["by_domain"], indent=2))


if __name__ == "__main__":
    main()
