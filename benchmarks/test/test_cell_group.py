import ast
import contextlib
import errno
import io
import os
import re
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path

import cell_group
import gh675_cells
import gh1002_cells


HERE = Path(__file__).resolve().parent.parent


def _host_load_ratio():
    """Current runnable/load demand per available CPU (>= 0.0)."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    cpus = max(1, cpus)
    demand = 0.0
    if hasattr(os, "getloadavg"):
        try:
            demand = max(demand, os.getloadavg()[0])
        except OSError:
            pass
    proc_stat = Path("/proc/stat")
    if proc_stat.exists():
        try:
            running = blocked = 0
            for line in proc_stat.read_text().splitlines():
                if line.startswith("procs_running "):
                    running = int(line.split()[1])
                elif line.startswith("procs_blocked "):
                    blocked = int(line.split()[1])
            demand = max(demand, float(running + blocked))
        except (OSError, IndexError, ValueError):
            pass
    return demand / cpus


def load_tolerant_timeout(base_s=15.0, *, cap_s=120.0):
    """Scale a wall-time safety cap with host CPU contention, bounded by `cap_s`.

    A quiet box stays near `base_s` so genuine hangs fail promptly; a loaded box (high 1-minute
    load average or runnable/blocked queue relative to available CPUs) expands up to `cap_s`
    instead of turning scheduling latency into a flake.
    """
    return min(cap_s, max(base_s, base_s * (1.0 + 2.0 * _host_load_ratio())))


def wait_zombie(proc, timeout=None):
    """Wait for direct child `proc` to exit without reaping it, leaving it as a zombie.

    Uses Linux `pidfd_open` + `poll` for an event-driven wait bounded by `timeout` (or a
    load-tolerant cap when omitted), then `waitid(P_PID, ..., WEXITED | WNOWAIT)` so the kernel
    has committed `EXIT_ZOMBIE` in `/proc/<pid>/stat` while leaving the child unreaped. Falls
    back to `waitid(..., WNOHANG)` or `/proc/<pid>/stat` polling where `pidfd_open` is absent.
    Raises `TimeoutError` if `proc` does not reach zombie state within the cap.
    """
    pid = proc.pid
    started = time.monotonic()
    limit = load_tolerant_timeout(15.0) if timeout is None else timeout
    if hasattr(os, "pidfd_open"):
        try:
            pidfd = os.pidfd_open(pid)
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EPERM, errno.EACCES):
                raise
        else:
            try:
                poller = select.poll()
                poller.register(pidfd, select.POLLIN)
                while True:
                    if poller.poll(0):
                        break
                    if timeout is None:
                        limit = max(limit, load_tolerant_timeout(15.0))
                    remaining = limit - (time.monotonic() - started)
                    if remaining <= 0:
                        if poller.poll(0):
                            break
                        raise TimeoutError(f"child pid {pid} did not exit within {limit:.1f}s")
                    step = remaining if timeout is not None else min(1.0, remaining)
                    if poller.poll(step * 1000):
                        break
            finally:
                os.close(pidfd)
            if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
                os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
            return
    while True:
        if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
            if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is not None:
                return
        else:
            try:
                if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                    return
            except (OSError, IndexError):
                pass
        if timeout is None:
            limit = max(limit, load_tolerant_timeout(15.0))
        if time.monotonic() - started >= limit:
            raise TimeoutError(f"child pid {pid} did not become a zombie within {limit:.1f}s")
        time.sleep(0.02)


def reap_or_kill(proc):
    """Kill `proc` if it is still running, then reap it within a load-tolerant bound.

    Reaps via `wait` rather than `communicate` so a surviving descendant that inherited `proc`'s
    pipes cannot hang cleanup after `proc` itself has been killed, then closes any pipe handles.
    """
    try:
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
        timeout = load_tolerant_timeout(10.0)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"failed to reap child pid {proc.pid} within {timeout:.1f}s") from exc
    finally:
        for name in ("stdin", "stdout", "stderr"):
            pipe = getattr(proc, name, None)
            if pipe is not None:
                with contextlib.suppress(OSError):
                    pipe.close()


def publish_pid(path, pid):
    """One line of Python source, for a child a test spawns, that publishes `pid` to the file named
    by `path` (both are Python expressions in the child) so that the file never exists without it.

    `open(path, 'w').write(...)` creates the file EMPTY and fills it a moment later, so a parent
    polling `exists()` can read `''` and fail on `int('')` -- which reddened the per-PR matrix
    (gh-ocannl-1041). Writing a sibling and `os.replace`-ing it into place makes the final name
    appear only with its content, which fixes every reader at once rather than each poll; the
    rename is atomic on POSIX and on Windows alike, and `write_text` has closed the sibling before
    it is renamed. `test_every_published_pid_goes_through_publish_pid` keeps new fixtures on it.
    """
    return (
        "import os, pathlib; "
        f"pathlib.Path({path} + '.pending').write_text(str({pid})); "
        f"os.replace({path} + '.pending', {path})\n"
    )


def kill_the_group(pid):
    """SIGKILL what is left of `pid`'s process group, if it is still shaped like a cell's.

    The pid may name a process long gone and the number reused, so the group is killed only while
    it is the whole of a session -- which `cell_group.spawn` gives every child it starts -- and
    never when it is this process's own. POSIX only: on Windows there is no group to kill and no
    need, since every spawn there sits in a kill-on-close Job.
    """
    if os.name != "posix":
        return
    # ProcessLookupError: everything is gone (on macOS a zombie already answers so);
    # PermissionError: the number was reused by a process that is not ours to signal.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        group = os.getpgid(pid)
        if group == os.getsid(pid) and group != os.getpgrp():
            os.killpg(group, signal.SIGKILL)


def kill_the_group_on_cleanup(case, pidfile):
    """Register on the TestCase `case` a cleanup that SIGKILLs whatever is left of the group of
    the pid a child published (through `publish_pid`) to `pidfile`.

    Every fixture that parks a process in `time.sleep(300)` publishes its pid, and it is the test's
    own assertions that establish the code under test killed it. When one of them fails, nothing
    else will: a cell sits in a session of its own by design, so killing the test's direct child
    -- or a sweep driver, which the cancellation tests SIGKILL, running no handler -- leaves it
    orphaned for the full 300 s (gh-ocannl-1054: a forced failure left three such processes behind,
    and on a shared box or a CI runner they hold whatever a later timing test measures against). So
    the kill is owed on every path; registered after `setUp`, it runs before the directory holding
    the pidfile is removed.

    It kills the GROUP, not the pid: where the published pid is a grandchild, its sleeping parent
    -- the cell -- is the same leak, and `cell_group.spawn` keeps both in the cell's group. The
    pid is read at cleanup time, which is why `kill_the_group` guards against a reused number.
    `test_every_sleeping_fixture_is_killed_on_cleanup` keeps new fixtures registering it.
    """

    def kill_what_is_left():
        if pidfile.exists():
            kill_the_group(int(pidfile.read_text()))

    case.addCleanup(kill_what_is_left)


@contextlib.contextmanager
def cap_counted_from(published, within=120):
    """Start a supervised child's cap only once the child has published to `published`.

    A fixture killed at its cap writes its evidence (a checkpoint, a line of output, a pid) and
    THEN publishes its pid (`publish_pid`), and the test reads that evidence after the kill. With
    the cap counted from the spawn, the evidence is there only if the child started up inside the
    cap -- a race with the box's load, which a one-second cap lost on a loaded macbook-pro
    (gh-ocannl-1807: a killed cell's record without its checkpoint). Here the wait that carries
    the cap (`cell_group.ManagedProcess.wait`, which both `orchestrate.run_cell` and
    `gh1002_cells.run_in_own_group` call) first waits for the publication, or for the child to
    exit without one, so the cap expires after the evidence, at any start-up latency. A child that
    publishes nothing within `within` seconds fails the test rather than hang it; the caller's
    own cleanup then collects it, as it would a cell over its cap. `published=None` gates nothing.
    """
    if published is None:
        yield
        return
    published = Path(published)

    def wait(self, timeout=None):
        if timeout is not None:
            deadline = time.monotonic() + within
            while not published.exists() and self.proc.poll() is None:
                if time.monotonic() >= deadline:
                    raise AssertionError(f"the child published nothing to {published} in {within}s")
                time.sleep(0.01)
        return self.proc.wait(timeout=timeout)

    with unittest.mock.patch.object(cell_group.ManagedProcess, "wait", wait, create=True):
        yield


def interrupt_once_published(case, published, within=120):
    """SIGALRM this process's main thread once a child has published to `published`.

    The interrupt tests' counterpart of `cap_counted_from`: an interval timer armed before the
    spawn lands wherever the child's start-up has got to by then, so evidence the test reads after
    the interrupt (a checkpoint, a pid) is there only if the start-up beat the timer
    (gh-ocannl-1807). Delivered from a thread at the publication instead, the interrupt lands after
    the evidence at any load. A child that publishes nothing within `within` seconds is
    interrupted anyway, so the test fails on its own assertions rather than hang. POSIX only, as
    the SIGALRM tests are; the caller installs the handler.
    """
    published = Path(published)
    stop = threading.Event()

    def deliver():
        deadline = time.monotonic() + within
        while not published.exists() and time.monotonic() < deadline:
            if stop.wait(0.01):
                return
        if not stop.is_set():
            signal.pthread_kill(threading.main_thread().ident, signal.SIGALRM)

    thread = threading.Thread(target=deliver, daemon=True)
    thread.start()
    case.addCleanup(thread.join)
    case.addCleanup(stop.set)


def evidence_fixture_sites(source, filename="<source>"):
    """Return (in-scope sites, ungated sites) for capped published-pid evidence tests.

    This is a structural guard, not a control-flow proof: assertions (including checkpoint/log
    checks) and file reads after a cap site count as evidence reads. Literal numeric timeout=
    arguments and mock.patch.object(..., "*_TIMEOUT_S", number) supply caps; setitimer/alarm supply
    alarms. Embedded driver text also exposes literal timeout= caps and setitimer/alarm calls.
    Helpers may be direct, in embedded child source, or reached through a same-class
    wrapper. A wrapper forwarding a parameter to cap_counted_from requires that argument at the
    call site. Arbitrary aliases, computed caps and ordering/dominance are outside this dialect.
    """
    tree = ast.parse(source, filename=filename)

    def name(call):
        return (call.func.id if isinstance(call.func, ast.Name) else
                call.func.attr if isinstance(call.func, ast.Attribute) else "")

    def calls(node):
        return [n for n in ast.walk(node) if isinstance(n, ast.Call)]

    def embedded(node):
        # Adjacent literals are already joined by the parser. f-strings retain their literal
        # pieces, so a generated driver with an interpolated cap still exposes its helper.
        return "".join(n.value for n in ast.walk(node)
                       if isinstance(n, ast.Constant) and isinstance(n.value, str))

    def helper_calls(node):
        return [c for c in calls(node)
                if name(c) in ("cap_counted_from", "interrupt_once_published")]

    def published_argument(helper):
        position = 1 if name(helper) == "interrupt_once_published" else 0
        if len(helper.args) > position:
            return helper.args[position]
        return next((kw.value for kw in helper.keywords if kw.arg == "published"), None)

    def present(argument):
        return argument is not None and not (isinstance(argument, ast.Constant) and argument.value is None)

    def guarded(node, methods):
        if any(present(published_argument(helper)) for helper in helper_calls(node)):
            return True
        for call in calls(node):
            if not (isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "self"):
                continue
            wrapper = methods.get(name(call))
            if wrapper is None:
                continue
            parameters = {a.arg for a in (*wrapper.args.args, *wrapper.args.kwonlyargs)}
            for helper in helper_calls(wrapper):
                argument = published_argument(helper)
                if isinstance(argument, ast.Name) and argument.id in parameters:
                    supplied = {kw.arg: kw.value for kw in call.keywords}
                    positional = [a.arg for a in wrapper.args.args][1:]
                    supplied.update(zip(positional, call.args))
                    value = supplied.get(argument.id)
                    if present(value):
                        return True
            if re.search(r"\b(?:cap_counted_from|interrupt_once_published)\s*\(", embedded(wrapper)):
                return True
        return bool(re.search(r"\b(?:cap_counted_from|interrupt_once_published)\s*\(", embedded(node)))

    def short(value):
        return (isinstance(value, ast.Constant) and type(value.value) in (int, float)
                and 0 < value.value < 10)

    def cap_site(call):
        if name(call) in ("setitimer", "alarm", "interrupt_once_published"):
            return True
        if any(kw.arg == "timeout" and short(kw.value) for kw in call.keywords):
            return True
        return (name(call) == "object" and len(call.args) >= 3
                and isinstance(call.args[1], ast.Constant)
                and isinstance(call.args[1].value, str)
                and call.args[1].value.endswith("_TIMEOUT_S") and short(call.args[2]))

    in_scope, offenders = [], []
    for case in ast.walk(tree):
        if not isinstance(case, (ast.ClassDef, ast.Module)):
            continue
        methods = {m.name: m for m in case.body if isinstance(m, ast.FunctionDef)}
        for method in methods.values():
            if not method.name.startswith("test"):
                continue
            sites = calls(method)
            if not any(name(c) == "publish_pid" for c in sites):
                continue
            caps = [c.lineno for c in sites if cap_site(c)]
            for literal in ast.walk(method):
                if not (isinstance(literal, ast.Constant) and isinstance(literal.value, str)):
                    continue
                if (re.search(r"\b(?:setitimer|alarm)\s*\(", literal.value)
                        or any(0 < float(n) < 10 for n in re.findall(
                            r"\btimeout\s*=\s*(\d+(?:\.\d*)?)", literal.value))):
                    caps.append(literal.lineno)
            if not caps:
                continue
            reads = [c for c in sites if c.lineno > min(caps)
                     and (name(c).startswith("assert") or name(c) in ("read_text", "read_bytes"))]
            if reads:
                owner = case.name if isinstance(case, ast.ClassDef) else "<module>"
                site = f"{owner}.{method.name}:{method.lineno}"
                in_scope.append(site)
                if not guarded(method, methods):
                    offenders.append(site)
    return in_scope, offenders


def ungated_evidence_fixtures(source, filename="<source>"):
    return evidence_fixture_sites(source, filename)[1]


# Short read-only probes a driver may run directly: they finish in moments and fork no workers of
# their own, unlike a benchmark cell or a build, which go through `cell_group`.
READ_ONLY_PROBES = ("git", "ps", "sysctl")


def imported_modules(source, filename="<source>"):
    """The top-level names of every module `source` imports, at any depth (a driver may import
    orchestrate inside the function that needs it)."""
    names = set()
    for node in ast.walk(ast.parse(source, filename=filename)):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
    return names


def sweep_drivers(directory):
    """The benchmark scripts in `directory` that run children through `cell_group`: every
    non-test `*.py` there importing it, directly or through another script of the directory that
    does (gh1181_cells.py reaches it only through orchestrate). Derived, so a new driver is scanned
    without anyone adding it to a list (gh-ocannl-1234)."""
    sources = {
        path: path.read_text()
        for path in sorted(Path(directory).glob("*.py"))
        if not path.name.startswith("test")
    }
    imports = {path: imported_modules(text, str(path)) for path, text in sources.items()}
    managed = {"cell_group"}
    while True:
        grown = managed | {path.stem for path, names in imports.items() if names & managed}
        if grown == managed:
            break
        managed = grown
    return sorted(path for path in sources if path.stem in managed and path.stem != "cell_group")


def unmanaged_spawn_sites(source, filename="<source>"):
    """The `line subprocess.<call>` sites in `source` that start a child outside `cell_group`,
    other than a call whose argv is a list literal naming one of `READ_ONLY_PROBES`."""
    sites = []
    for node in ast.walk(ast.parse(source, filename=filename)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value
        if not (
            isinstance(owner, ast.Name)
            and owner.id == "subprocess"
            and node.func.attr in ("Popen", "run", "call", "check_call", "check_output")
        ):
            continue
        argv = node.args[0] if node.args else None
        if (
            isinstance(argv, ast.List)
            and argv.elts
            and isinstance(argv.elts[0], ast.Constant)
            and argv.elts[0].value in READ_ONLY_PROBES
        ):
            continue
        sites.append(f"{node.lineno} subprocess.{node.func.attr}")
    return sites


class CellGroupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def python(self, source, *args):
        return [sys.executable, "-c", source, *map(str, args)]

    def wait_file(self, path, timeout=None, *, proc=None):
        started = time.monotonic()
        limit = load_tolerant_timeout(15.0) if timeout is None else timeout
        while not path.exists():
            if proc is not None and proc.poll() is not None:
                if path.exists():
                    break
                out = err = ""
                try:
                    out, err = proc.communicate(timeout=5)
                except subprocess.TimeoutExpired as exc:
                    out, err = exc.output, exc.stderr
                except (OSError, ValueError):
                    pass
                self.fail(
                    f"child exited (returncode={proc.returncode}) before publishing {path}\n"
                    f"stdout:\n{out}\nstderr:\n{err}"
                )
            if timeout is None:
                limit = max(limit, load_tolerant_timeout(15.0))
            if time.monotonic() - started >= limit:
                if path.exists():
                    break
                self.fail(f"child did not publish {path} within {limit:.1f}s")
            time.sleep(0.02)

    @staticmethod
    def alive(pid):
        # Through `cell_group`, not `os.kill(pid, 0)`: on Windows that call TERMINATES the process
        # it is asked about and raises `WinError 87` once it has exited. On Linux, a killed orphan
        # can remain a zombie indefinitely if PID 1 does not reap it, and signal zero still
        # succeeds for that PID.
        if not cell_group.process_is_alive(pid):
            return False
        try:
            if Path("/proc/self/stat").exists():
                return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False  # Exited or failed mid-probe on /proc (e.g. ESRCH, ENOENT, ENOMEM).
        except IndexError:
            pass
        return True

    def wait_gone(self, pid, timeout=None):
        if not self.alive(pid):
            return True
        started = time.monotonic()
        limit = load_tolerant_timeout(10.0) if timeout is None else timeout
        if hasattr(os, "pidfd_open"):
            try:
                pidfd = os.pidfd_open(pid)
            except ProcessLookupError:
                return True
            except OSError as exc:
                if exc.errno not in (errno.ENOSYS, errno.EPERM, errno.EACCES):
                    raise
            else:
                try:
                    poller = select.poll()
                    poller.register(pidfd, select.POLLIN)
                    while True:
                        if poller.poll(0):
                            break
                        if timeout is None:
                            limit = max(limit, load_tolerant_timeout(10.0))
                        remaining = limit - (time.monotonic() - started)
                        if remaining <= 0:
                            break
                        step = remaining if timeout is not None else min(1.0, remaining)
                        if poller.poll(step * 1000):
                            break
                finally:
                    os.close(pidfd)
                if not self.alive(pid):
                    return True
        while self.alive(pid):
            if timeout is None:
                limit = max(limit, load_tolerant_timeout(10.0))
            if time.monotonic() - started >= limit:
                break
            time.sleep(0.02)
        return not self.alive(pid)

    def collect_driver_timeout_diagnostics(self, driver):
        """Request a SIGUSR1 Python stack dump, then kill and reap `driver`, returning `(out, err)`."""
        def decode_partial(value):
            if isinstance(value, bytes) and getattr(driver, "text_mode", False):
                return value.decode(driver.encoding or "utf-8", errors="replace")
            return value

        if driver.poll() is None and hasattr(signal, "SIGUSR1"):
            with contextlib.suppress(ProcessLookupError, OSError):
                driver.send_signal(signal.SIGUSR1)
        try:
            return driver.communicate(timeout=load_tolerant_timeout(1.0, cap_s=10.0))
        except subprocess.TimeoutExpired:
            driver.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                driver.wait(timeout=load_tolerant_timeout(10.0))
            try:
                # A surviving descendant (e.g. an uncollected bare builder) may still hold
                # inherited pipes after the driver is reaped; drain briefly instead of waiting
                # out the full reap cap on EOF.
                return driver.communicate(timeout=load_tolerant_timeout(1.0, cap_s=5.0))
            except subprocess.TimeoutExpired as exc:
                return decode_partial(exc.output), decode_partial(exc.stderr)

    def communicate_with_load_cap(
        self, driver, pid=None, *, label, base_s=15.0, cap_s=120.0, timeout=None
    ):
        """Wait for `driver` to exit and drain its streams within a load-tolerant cap.

        On expiry, collect descendant liveness and a SIGUSR1 Python stack dump before killing
        the driver so genuine timeout or reap failures fail loudly with diagnostics.
        """
        started = time.monotonic()
        limit = load_tolerant_timeout(base_s, cap_s=cap_s) if timeout is None else timeout
        while True:
            if timeout is None:
                limit = max(limit, load_tolerant_timeout(base_s, cap_s=cap_s))
            remaining = limit - (time.monotonic() - started)
            if remaining <= 0:
                if driver.poll() is not None:
                    # Only drain pipes whose write ends are already closed (POLLHUP on POSIX); a
                    # surviving descendant still holding an inherited pipe open -- even with
                    # buffered output -- must enter timeout diagnostics rather than receive a
                    # fresh post-deadline window.
                    open_pipes = [
                        pipe
                        for pipe in (
                            getattr(driver, "stdout", None),
                            getattr(driver, "stderr", None),
                        )
                        if pipe is not None and not getattr(pipe, "closed", False)
                    ]
                    ready = True
                    if os.name == "posix" and open_pipes and hasattr(select, "poll"):
                        for pipe in open_pipes:
                            try:
                                poller = select.poll()
                                poller.register(pipe, select.POLLIN)
                                events = poller.poll(0)
                                if not events or not (events[0][1] & select.POLLHUP):
                                    ready = False
                                    break
                            except (OSError, TypeError, ValueError):
                                ready = False
                                break
                    if ready:
                        try:
                            return driver.communicate(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            break
                break
            step = remaining if timeout is not None else min(1.0, remaining)
            try:
                return driver.communicate(timeout=step)
            except subprocess.TimeoutExpired:
                continue
        descendant_alive = None if pid is None else self.alive(pid)
        out, err = self.collect_driver_timeout_diagnostics(driver)
        self.fail(
            f"{label} exceeded {limit:.1f}s (load_ratio={_host_load_ratio():.2f}, "
            f"descendant_alive={descendant_alive}, driver_returncode={driver.returncode})\n"
            f"driver stdout:\n{out}\ndriver stderr (SIGUSR1 stack):\n{err}"
        )

    def test_a_sleep_chain_is_killed_and_reaped_as_one_group(self):
        pidfile = self.dir / "grandchild.pid"
        kill_the_group_on_cleanup(self, pidfile)
        child = cell_group.spawn(
            self.python(
                "import signal, subprocess, sys, time\n"
                "code = ('import signal, time; '\n"
                "        'signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)')\n"
                "kid = subprocess.Popen([sys.executable, '-c', code],\n"
                "  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                + publish_pid("sys.argv[1]", "kid.pid")
                + "time.sleep(300)\n",
                pidfile,
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.wait_file(pidfile)
        grandchild = int(pidfile.read_text())

        result = cell_group.terminate(child, grace=0.2)

        self.assertIs(result.observation, cell_group.GONE)
        self.assertTrue(result.reaped)
        self.assertTrue(self.wait_gone(grandchild), f"pid {grandchild} survived group cleanup")

    # Windows implements communicate timeouts by joining pipe-reader threads and raises before
    # copying their buffers into TimeoutExpired. The later successful communicate is therefore
    # the first observable snapshot, and this fixture deliberately truncates that return to model
    # the regression -- leaving no earlier partial snapshot whose preservation it can exercise.
    @unittest.skipIf(
        os.name == "nt",
        "communicate timeouts expose no partial pipe snapshot on Windows",
    )
    def test_a_child_killed_mid_stream_preserves_its_partial_stdout(self):
        # The readiness marker is the child's published pid, so that a failure before `terminate`
        # does not leave a SIGTERM-ignoring sleeper behind.
        pidfile = self.dir / "stdout-ready.pid"
        kill_the_group_on_cleanup(self, pidfile)
        child = cell_group.spawn(
            self.python(
                "import signal, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "sys.stdout.write('partial child output')\n"
                "sys.stdout.flush()\n"
                + publish_pid("sys.argv[1]", "os.getpid()")
                + "time.sleep(300)\n",
                pidfile,
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        # The readiness marker is published only after stdout was flushed. This ordering makes
        # the test deterministic: the parent cannot kill the child before the asserted bytes
        # exist, which was the macOS CI flake in the old combined sleep-chain test.
        self.wait_file(pidfile)
        real_communicate = child.communicate

        def shorter_final_snapshot(*args, **kwargs):
            # Model the macOS failure mode deterministically: the grace-period communicate raises
            # TimeoutExpired carrying the partial bytes, then the post-kill reap returns a shorter
            # snapshot. The termination primitive must retain the longest cumulative observation.
            out, err = real_communicate(*args, **kwargs)
            return out[:0] if out is not None else None, err

        child.communicate = shorter_final_snapshot

        result = cell_group.terminate(child, grace=0.2)

        self.assertIs(result.observation, cell_group.GONE)
        self.assertTrue(result.reaped)
        self.assertEqual(result.stdout, b"partial child output")

    def test_text_output_snapshots_are_compared_as_encoded_bytes(self):
        group = unittest.mock.Mock()
        group.encoding = "utf-8"
        group.errors = "strict"
        group.communicate.side_effect = [
            subprocess.TimeoutExpired(
                "child",
                0.1,
                output="éé".encode(),
            ),
            ("ééX", None),
        ]
        group.observe.return_value = cell_group.GONE

        result = cell_group.terminate(group, grace=0.1, poll_interval=0)

        # Raw lengths choose the four-byte partial snapshot over this three-code-point complete
        # one. Comparing both as UTF-8 makes the complete five-byte snapshot authoritative.
        self.assertEqual(result.stdout, "ééX")
        self.assertTrue(result.reaped)

    def test_an_orphan_spawner_is_observed_and_collected_after_its_leader_exits(self):
        pidfile = self.dir / "orphan.pid"
        kill_the_group_on_cleanup(self, pidfile)
        child = cell_group.spawn(
            self.python(
                "import subprocess, sys\n"
                "kid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'],\n"
                "  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                + publish_pid("sys.argv[1]", "kid.pid"),
                pidfile,
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        child.communicate(timeout=load_tolerant_timeout(10.0))
        self.wait_file(pidfile)
        orphan = int(pidfile.read_text())
        # On POSIX the group kill registered above collects the orphan on every path; Windows has
        # no group to kill, so the orphan is killed by pid there.  `os.kill` with any signal is
        # `TerminateProcess` on Windows, which is what is wanted (`signal.SIGKILL` does not exist).
        if os.name != "posix":
            self.addCleanup(lambda: self.alive(orphan) and os.kill(orphan, signal.SIGTERM))

        self.assertIsNot(child.observe(), cell_group.GONE)
        result = cell_group.terminate(child, grace=0.2)

        self.assertIs(result.observation, cell_group.GONE)
        self.assertTrue(self.wait_gone(orphan), f"pid {orphan} survived orphan cleanup")

    @unittest.skipUnless(Path("/proc/self/stat").exists(), "zombie census needs procfs")
    def test_a_zombie_only_group_is_observed_gone(self):
        child = cell_group.spawn(self.python("pass"), stdout=subprocess.DEVNULL)
        self.addCleanup(reap_or_kill, child)
        # Synchronize on the child reaching zombie state (unreaped) before probing the census,
        # so startup latency under load cannot masquerade as a misread of the zombie group.
        wait_zombie(child)
        os.kill(child.pid, 0)  # the unreaped process-table entry still exists

        self.assertIs(child.observe(), cell_group.UNKNOWN)
        self.assertIs(child.observe(allow_zombie_gone=True), cell_group.GONE)

    @unittest.skipUnless(Path("/proc/self/stat").exists(), "zombie census needs procfs")
    def test_terminate_reaps_a_leader_after_cancellation_strands_the_wait_lock(self):
        child = cell_group.spawn(self.python("raise SystemExit(23)"))
        self.addCleanup(reap_or_kill, child)
        wait_zombie(child)
        # A raising cancellation handler can interrupt Popen right after it acquires this lock.
        with child.proc._waitpid_lock:
            result = cell_group.terminate(child, grace=0, final_reap=0)
            self.assertEqual((result.observation, result.reaped), (cell_group.GONE, True))
            self.assertEqual(child.returncode, 23)
            with self.assertRaises(ChildProcessError):
                os.waitpid(child.pid, os.WNOHANG)

    @unittest.skipUnless(sys.platform == "linux", "the census reads Linux procfs")
    def test_unreadable_stat_only_matters_for_a_possible_group_member(self):
        zombie, hidden = Path("/proc/100"), Path("/proc/200")

        def read_stat(path):
            if path == zombie / "stat":
                return "100 (cell) Z 1 100"
            raise PermissionError(path)

        for hidden_group, expected in ((200, cell_group.GONE), (100, cell_group.UNKNOWN)):
            with (
                self.subTest(hidden_group=hidden_group),
                unittest.mock.patch.object(Path, "exists", return_value=True),
                unittest.mock.patch.object(Path, "iterdir", return_value=[zombie, hidden]),
                unittest.mock.patch.object(Path, "read_text", autospec=True, side_effect=read_stat),
                unittest.mock.patch.object(os, "killpg"),
                unittest.mock.patch.object(os, "getpgid", side_effect={100: 100, 200: hidden_group}.__getitem__),
            ):
                self.assertIs(cell_group._observe_posix_group(100, allow_zombie_gone=True), expected)

    @unittest.skipUnless(sys.platform == "linux", "the shared cell death guard is Linux-specific")
    def test_shared_cells_guard_ignores_an_incomplete_group_id(self):
        stdin = unittest.mock.Mock(buffer=io.BytesIO(b"123"))
        with (
            unittest.mock.patch.object(sys, "stdin", stdin),
            unittest.mock.patch.object(os, "killpg") as kill_group,
            unittest.mock.patch.object(cell_group, "_observe_posix_group", return_value=cell_group.GONE),
        ):
            cell_group._guard_driver()
        kill_group.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "the shared cell death guard is Linux-specific")
    def test_guarded_cell_keeps_caller_fds(self):
        with tempfile.TemporaryFile() as descriptor:
            descriptor.write(b"caller data")
            descriptor.seek(0)
            group = cell_group.spawn(
                self.python("import os, sys; print(os.read(int(sys.argv[1]), 100).decode())",
                            descriptor.fileno()),
                watch_driver=True, pass_fds=(descriptor.fileno(),), stdout=subprocess.PIPE,
            )
            try:
                stdout, _ = group.communicate(timeout=load_tolerant_timeout(10.0))
                self.assertEqual((group.returncode, stdout), (0, b"caller data\n"))
            finally:
                cell_group.terminate(group, grace=0.2)

    @unittest.skipUnless(sys.platform == "linux", "the shared cell death guard is Linux-specific")
    def test_guarded_cell_refuses_a_caller_preexec_callback(self):
        with (
            unittest.mock.patch.object(cell_group, "_DriverDeathGuard") as guard,
            unittest.mock.patch.object(subprocess, "Popen"),
        ):
            with self.assertRaisesRegex(ValueError, "preexec_fn"):
                cell_group.spawn(self.python("pass"), watch_driver=True, preexec_fn=lambda: None)
            guard.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "the shared cell death guard is Linux-specific")
    def test_dead_guard_keeps_the_completed_cell_status(self):
        group = cell_group.spawn(self.python("raise SystemExit(4)"), watch_driver=True)
        try:
            self.assertEqual(group.wait(timeout=load_tolerant_timeout(10.0)), 4)
            group.guard.proc.kill()
            group.guard.proc.wait(timeout=load_tolerant_timeout(10.0))
        finally:
            result = cell_group.terminate(group, grace=0.2)
        self.assertIs(result.observation, cell_group.GONE)
        self.assertEqual(group.returncode, 4)

    def launcher_with_driver(self, mode):
        ready = self.dir / "driver.pid"
        thread_exited = self.dir / "thread-exited"
        after_thread = self.dir / "driver-after-thread"
        driver = (
            "import os, pathlib, signal, sys, time, cells\n"
            "parent = os.getppid()\n"
            "cells.install_cancellation('test launcher')\n"
            + publish_pid("sys.argv[1]", "os.getpid()")
            + "if sys.argv[4] == 'thread':\n"
            "    while not pathlib.Path(sys.argv[2]).exists(): time.sleep(0.01)\n"
            "    pathlib.Path(sys.argv[3]).touch()\n"
            "    signal.pause()\n"
            "else:\n"
            "    while os.getppid() == parent: time.sleep(0.01)\n"
            "    signal.raise_signal(signal.SIGHUP)\n"
            "    print('driver survived launcher exit', flush=True)\n"
        )
        launcher = (
            "import pathlib, signal, subprocess, sys, threading, time\n"
            "mode = sys.argv[1]\n"
            "def launch():\n"
            "    subprocess.Popen(sys.argv[4:], stdin=subprocess.DEVNULL)\n"
            "    while not pathlib.Path(sys.argv[2]).exists(): time.sleep(0.01)\n"
            "if mode == 'nohup':\n"
            "    signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
            "    launch()\n"
            "else:\n"
            "    signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
            "    thread = threading.Thread(target=launch)\n"
            "    thread.start()\n"
            "    thread.join()\n"
            "    pathlib.Path(sys.argv[3]).touch()\n"
            "sys.stdin.buffer.read(1)\n"
        )
        with subprocess.Popen(
            self.python(launcher, mode, ready, thread_exited,
                        *self.python(driver, ready, thread_exited, after_thread, mode)),
            cwd=HERE, start_new_session=True, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ) as proc:
            try:
                self.wait_file(ready)
                if mode == "thread":
                    self.wait_file(after_thread)
                out, err = proc.communicate(input=b"x", timeout=load_tolerant_timeout(10.0))
                self.assertEqual(proc.returncode, 0, err)
                return out, err
            finally:
                if proc.poll() is None:
                    proc.kill()
                if ready.exists():
                    pid = int(ready.read_text())
                    if self.alive(pid):
                        with contextlib.suppress(ProcessLookupError):
                            os.kill(pid, signal.SIGKILL)

    @unittest.skipUnless(sys.platform == "linux", "the shared launcher guard is Linux-specific")
    def test_nohup_driver_survives_when_its_launcher_exits(self):
        out, err = self.launcher_with_driver("nohup")
        self.assertEqual(out, b"driver survived launcher exit\n", err)

    @unittest.skipUnless(
        hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"),
        "requires Linux process pidfds",
    )
    def test_launcher_guard_waits_for_the_process_after_its_spawning_thread_exits(self):
        try:
            pidfd = os.pidfd_open(os.getpid())
        except OSError as exc:
            if exc.errno == errno.ENOSYS:
                self.skipTest("the kernel does not provide process pidfds")
            raise
        os.close(pidfd)
        _, err = self.launcher_with_driver("thread")
        self.assertIn(b"test launcher: terminated by signal", err)

    @unittest.skipUnless(sys.platform == "linux", "the shared launcher guard is Linux-specific")
    def test_driver_can_exit_with_sigterm_blocked(self):
        subprocess.run(
            self.python(
                "import signal, cells\n"
                "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
                "signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})\n"
                "cells.install_cancellation('masked signal fixture')\n"
            ),
            cwd=HERE, check=True, timeout=load_tolerant_timeout(10.0),
        )

    @unittest.skipUnless(os.name == "posix", "driver signal fixtures require POSIX")
    def test_shared_cells_reaps_a_resistant_descendant_on_cancel_or_timeout(self):
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, None):
            with self.subTest(signal=signum):
                pidfile = self.dir / f"shared-cells-{signum}.pid"
                kill_the_group_on_cleanup(self, pidfile)
                worker = (
                    "import signal, sys, time\n"
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                    + publish_pid("sys.argv[1]", "os.getpid()")
                    + "time.sleep(300)\n"
                )
                leader = (
                    "import subprocess, sys\n"
                    f"subprocess.Popen([sys.executable, '-c', {worker!r}, sys.argv[1]]).wait()"
                )
                with subprocess.Popen(
                    self.python(
                        "import faulthandler, os, signal, subprocess, sys, cells\n"
                        "from test.test_cell_group import cap_counted_from\n"
                        "if hasattr(signal, 'SIGUSR1'):\n"
                        "    faulthandler.register(signal.SIGUSR1)\n"
                        "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
                        "cells.install_cancellation('test shared cells')\n"
                        "cap = None if sys.argv[3] == 'none' else float(sys.argv[3])\n"
                        "with cap_counted_from(sys.argv[2]):\n"
                        "    print(cells.run_in_group([sys.executable, '-c', sys.argv[1], "
                        "sys.argv[2]], '.', os.environ, cap, "
                        "subprocess.DEVNULL, subprocess.DEVNULL))\n",
                        leader, pidfile, "none" if signum else "0.2",
                    ),
                    cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ) as driver:
                    try:
                        self.wait_file(pidfile, proc=driver)
                        pid = int(pidfile.read_text())
                        if signum is not None:
                            driver.send_signal(signum)
                        out, err = self.communicate_with_load_cap(
                            driver, pid, label=f"shared-cells driver (signal={signum})"
                        )
                    finally:
                        if driver.poll() is None:
                            driver.kill()
                if signum is None:
                    self.assertEqual((driver.returncode, out.strip()), (0, "timeout"), err)
                elif signum == signal.SIGINT:
                    self.assertIn("KeyboardInterrupt", err)
                else:
                    self.assertIn(f"test shared cells: terminated by signal {signum}", err)
                self.assertTrue(self.wait_gone(pid), "descendant outlived the shared cell driver")

    def test_load_tolerant_timeout_scales_with_host_load_and_respects_cap(self):
        self.assertGreaterEqual(_host_load_ratio(), 0.0)
        with unittest.mock.patch.object(sys.modules[__name__], "_host_load_ratio", return_value=0.0):
            self.assertEqual(load_tolerant_timeout(15.0, cap_s=120.0), 15.0)
        with unittest.mock.patch.object(sys.modules[__name__], "_host_load_ratio", return_value=1.2):
            scaled = load_tolerant_timeout(15.0, cap_s=120.0)
            self.assertGreater(scaled, 15.0)
            self.assertLess(scaled, 120.0)
        with unittest.mock.patch.object(sys.modules[__name__], "_host_load_ratio", return_value=50.0):
            self.assertEqual(load_tolerant_timeout(15.0, cap_s=120.0), 120.0)

    @unittest.skipUnless(Path("/proc/self/stat").exists(), "zombie wait needs procfs")
    def test_wait_zombie_fails_loudly_when_child_stays_alive(self):
        proc = subprocess.Popen(
            self.python("import sys; sys.stdin.read()"),
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, start_new_session=True,
        )

        def cleanup():
            if proc.stdin is not None:
                with contextlib.suppress(OSError):
                    proc.stdin.close()
            reap_or_kill(proc)

        self.addCleanup(cleanup)
        with self.assertRaises(TimeoutError):
            wait_zombie(proc, timeout=0.1)
        proc.stdin.close()
        wait_zombie(proc)
        os.kill(proc.pid, 0)  # still unreaped after lifecycle-event wait
        # A ready exit event observed on the first check past the deadline must still succeed.
        wait_zombie(proc, timeout=0)

    def test_reap_or_kill_raises_loudly_on_failed_reap(self):
        proc = unittest.mock.Mock(pid=4242)
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("child", 10.0)
        with self.assertRaisesRegex(TimeoutError, "4242"):
            reap_or_kill(proc)
        proc.kill.assert_called_once_with()
        proc.stdin.close.assert_called_once_with()
        proc.stdout.close.assert_called_once_with()
        proc.stderr.close.assert_called_once_with()

    @unittest.skipUnless(os.name == "posix", "pipe-holding descendant reap fixture requires POSIX")
    def test_reap_or_kill_does_not_hang_on_descendant_holding_pipes(self):
        pidfile = self.dir / "pipe-holder.pid"
        kill_the_group_on_cleanup(self, pidfile)
        group = cell_group.spawn(
            self.python(
                "import subprocess, sys, time\n"
                "kid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])\n"
                + publish_pid("sys.argv[1]", "kid.pid")
                + "time.sleep(300)\n",
                pidfile,
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # LIFO cleanup: terminate the managed group/Job first so surviving descendants release
        # inherited pipes (unblocking Windows communicate reader threads) before closing handles.
        self.addCleanup(reap_or_kill, group)
        self.addCleanup(cell_group.terminate, group, 0.2)
        self.wait_file(pidfile, proc=group)
        descendant = int(pidfile.read_text())
        self.assertTrue(self.alive(descendant))
        reap_or_kill(group)
        self.assertIsNotNone(group.poll())
        self.assertTrue(group.stdout.closed)
        self.assertTrue(group.stderr.closed)

    def test_alive_treats_proc_oserror_as_not_alive(self):
        pid = 4242
        target_stat = Path(f"/proc/{pid}/stat")
        self_stat = Path("/proc/self/stat")

        for exc in (
            ProcessLookupError(errno.ESRCH, "No such process"),
            OSError(errno.EIO, "Input/output error"),
        ):
            with self.subTest(phase="exists_or_read", exc=type(exc).__name__):
                def exists_raising(path, _exc=exc):
                    if path == self_stat:
                        return True
                    if path == target_stat:
                        raise _exc
                    return False

                def read_raising(path, _exc=exc):
                    if path == target_stat:
                        raise _exc
                    raise AssertionError(f"unexpected read_text({path})")

                with (
                    unittest.mock.patch.object(cell_group, "process_is_alive", return_value=True),
                    unittest.mock.patch.object(
                        Path, "exists", autospec=True, side_effect=exists_raising
                    ),
                    unittest.mock.patch.object(
                        Path, "read_text", autospec=True, side_effect=read_raising
                    ),
                ):
                    self.assertFalse(self.alive(pid))

        for exc in (
            ProcessLookupError(errno.ESRCH, "No such process"),
            FileNotFoundError(errno.ENOENT, "No such file or directory"),
            OSError(errno.EIO, "Input/output error"),
        ):
            with self.subTest(phase="read_only", exc=type(exc).__name__):
                def read_raising_only(path, _exc=exc):
                    if path == target_stat:
                        raise _exc
                    raise AssertionError(f"unexpected read_text({path})")

                with (
                    unittest.mock.patch.object(cell_group, "process_is_alive", return_value=True),
                    unittest.mock.patch.object(Path, "exists", return_value=True),
                    unittest.mock.patch.object(
                        Path, "read_text", autospec=True, side_effect=read_raising_only
                    ),
                ):
                    self.assertFalse(self.alive(pid))

        for exc in (
            OSError(errno.ENOMEM, "Cannot allocate memory"),
            ProcessLookupError(errno.ESRCH, "No such process"),
        ):
            with self.subTest(phase="self_stat_exists", exc=type(exc).__name__):
                def self_stat_raising(path, _exc=exc):
                    if path == self_stat:
                        raise _exc
                    raise AssertionError(f"unexpected exists({path})")

                with (
                    unittest.mock.patch.object(cell_group, "process_is_alive", return_value=True),
                    unittest.mock.patch.object(
                        Path, "exists", autospec=True, side_effect=self_stat_raising
                    ),
                    unittest.mock.patch.object(
                        Path,
                        "read_text",
                        side_effect=AssertionError("read_text after failed exists"),
                    ),
                ):
                    self.assertFalse(self.alive(pid))

        for content, expected in (
            ("4242 (malformed without paren", True),
            ("4242 (cmd) S 1 4242", True),
            ("4242 (cmd with ) paren) Z 1 4242", False),
        ):
            with self.subTest(content=content):
                with (
                    unittest.mock.patch.object(cell_group, "process_is_alive", return_value=True),
                    unittest.mock.patch.object(Path, "exists", return_value=True),
                    unittest.mock.patch.object(Path, "read_text", return_value=content),
                ):
                    self.assertIs(self.alive(pid), expected)

        with (
            unittest.mock.patch.object(cell_group, "process_is_alive", return_value=True),
            unittest.mock.patch.object(Path, "exists", return_value=False),
            unittest.mock.patch.object(
                Path, "read_text", side_effect=AssertionError("procfs absent")
            ),
        ):
            self.assertTrue(self.alive(pid))

    def test_post_deadline_ready_events_and_monotonic_limits(self):
        # A real completed driver with piped stdout/stderr observed past its deadline must drain
        # its output instead of being reported as hung (CPython raises TimeoutExpired on
        # communicate(timeout=0) before reading ready pipes).
        done = subprocess.Popen(
            self.python("import sys; sys.stdout.write('done\\n'); sys.stderr.write('err\\n')"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.addCleanup(reap_or_kill, done)
        done.wait(timeout=load_tolerant_timeout(15.0))
        self.assertEqual(
            self.communicate_with_load_cap(done, done.pid, label="done control", timeout=0),
            ("done\n", "err\n"),
        )

        # Dropping host load mid-wait must never move an active deadline backward.
        delayed = unittest.mock.Mock()
        delayed.poll.return_value = None
        delayed.communicate.side_effect = [
            subprocess.TimeoutExpired("driver", 1.0),
            ("recovered\n", ""),
        ]
        # Initial load_ratio=5.0 -> limit=120s; later load_ratio=0.0 would shrink to 15s if
        # recomputed non-monotonically, which at elapsed=20s would prematurely time out.
        clock = iter([0.0, 0.0, 20.0, 20.0])
        loads = iter([5.0, 5.0, 0.0, 0.0])
        with (
            unittest.mock.patch.object(time, "monotonic", side_effect=clock),
            unittest.mock.patch.object(sys.modules[__name__], "_host_load_ratio", side_effect=loads),
        ):
            self.assertEqual(
                self.communicate_with_load_cap(delayed, 1, label="monotonic control", base_s=15.0),
                ("recovered\n", ""),
            )
        self.assertEqual(len(delayed.communicate.call_args_list), 2)
        for call in delayed.communicate.call_args_list:
            self.assertGreater(call.kwargs["timeout"], 0)

        if hasattr(os, "pidfd_open"):
            # A pidfd that becomes ready while the parent is descheduled past the deadline
            # between poll slices must still succeed on the post-deadline poll(0) check.
            poller = unittest.mock.Mock()
            poller.poll.side_effect = [[], [], [(99, select.POLLIN)]]
            zombie_proc = unittest.mock.Mock(pid=12345)
            zclock = iter([0.0, 0.0, 20.0])
            with (
                unittest.mock.patch.object(os, "pidfd_open", return_value=99),
                unittest.mock.patch.object(os, "close") as close_fd,
                unittest.mock.patch.object(select, "poll", return_value=poller),
                unittest.mock.patch.object(os, "waitid", create=True) as waitid,
                unittest.mock.patch.object(time, "monotonic", side_effect=zclock),
            ):
                wait_zombie(zombie_proc, timeout=5.0)
            close_fd.assert_called_once_with(99)
            if hasattr(os, "WNOWAIT"):
                waitid.assert_called_once_with(os.P_PID, 12345, os.WEXITED | os.WNOWAIT)

    @unittest.skipUnless(os.name == "posix", "open-pipe descendant fixture requires POSIX")
    def test_communicate_with_load_cap_does_not_extend_expired_open_pipe(self):
        # An exited driver whose pipe is still held open by a surviving descendant must enter
        # timeout diagnostics immediately without another communicate drain attempt, whether the
        # open pipes are empty or carry buffered output.
        for buffered in (False, True):
            with self.subTest(buffered=buffered):
                pidfile = self.dir / f"post-deadline-holder-{buffered}.pid"
                kill_the_group_on_cleanup(self, pidfile)
                emit = (
                    "sys.stdout.write('partial out\\n'); sys.stdout.flush()\n"
                    "sys.stderr.write('partial err\\n'); sys.stderr.flush()\n"
                    if buffered
                    else ""
                )
                leaked = cell_group.spawn(
                    self.python(
                        "import subprocess, sys\n"
                        + emit
                        + "kid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])\n"
                        + publish_pid("sys.argv[1]", "kid.pid"),
                        pidfile,
                    ),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                self.addCleanup(reap_or_kill, leaked)
                self.addCleanup(cell_group.terminate, leaked, 0.2)
                self.wait_file(pidfile, proc=leaked)
                leaked.wait(timeout=load_tolerant_timeout(15.0))
                holder_pid = int(pidfile.read_text())
                events = []
                real_communicate = leaked.proc.communicate
                real_diagnostics = self.collect_driver_timeout_diagnostics

                def record_communicate(*args, **kwargs):
                    events.append("communicate")
                    return real_communicate(*args, **kwargs)

                def record_diagnostics(driver):
                    events.append("diagnostics")
                    return real_diagnostics(driver)

                with (
                    unittest.mock.patch.object(
                        leaked.proc, "communicate", side_effect=record_communicate
                    ),
                    unittest.mock.patch.object(
                        self, "collect_driver_timeout_diagnostics", side_effect=record_diagnostics
                    ),
                    self.assertRaises(AssertionError) as leaked_failure,
                ):
                    self.communicate_with_load_cap(
                        leaked, holder_pid, label="open-pipe control", timeout=0
                    )
                self.assertTrue(events, "expected timeout diagnostics to run")
                self.assertEqual(
                    events[0],
                    "diagnostics",
                    f"open pipe attempted a post-deadline communicate before diagnostics: {events}",
                )
                self.assertIn("open-pipe control exceeded 0.0s", str(leaked_failure.exception))
                self.assertIn("descendant_alive=True", str(leaked_failure.exception))

    @unittest.skipUnless(os.name == "posix", "leader-exit group cleanup fixture requires POSIX")
    def test_managed_fixture_cleanup_collects_sleeper_after_publication_failure(self):
        # Force PID publication to fail after spawning a 300s sleeper so the leader exits and is
        # reaped by wait_file before cleanup runs. kill_the_group(leader_pid) cannot reach the
        # leaderless group via getpgid, whereas ManagedProcess retains the session pgid from spawn.
        pidfile = self.dir / "pub-fail-witness.pid"
        kill_the_group_on_cleanup(self, pidfile)
        bad_published = "missing-dir/never.pid"
        bad_pidfile = self.dir / bad_published
        builder = (
            "import subprocess, sys\n"
            "kid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'],\n"
            "  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            + publish_pid(repr(str(pidfile)), "kid.pid")
            + publish_pid("sys.argv[1]", "kid.pid")
        )
        with unittest.mock.patch.object(self, "addCleanup", wraps=self.addCleanup) as add_cleanup:
            driver = self.gh1002_build_driver(builder, bad_published, bare=True)
        # LIFO teardown must terminate the managed group/Job before reap_or_kill closes pipes
        # (on Windows, closing a pipe while a descendant keeps communicate's reader thread blocked
        # deadlocks on the buffered stream lock).
        registered = [call.args[0] for call in add_cleanup.call_args_list]
        self.assertEqual(registered, [reap_or_kill, cell_group.terminate])
        with self.assertRaises(AssertionError):
            self.wait_file(bad_pidfile, proc=driver)
        self.assertIsNotNone(driver.poll())
        self.assertFalse(bad_pidfile.exists())
        sleeper = int(pidfile.read_text())
        self.assertTrue(self.alive(sleeper), "expected sleeper to survive leader exit")
        # Control: a leader-pid lookup cannot recover the group once the leader has been reaped.
        kill_the_group(driver.pid)
        self.assertTrue(self.alive(sleeper), "kill_the_group(reaped_pid) unexpectedly killed sleeper")
        result = cell_group.terminate(driver, grace=0.2)
        self.assertIs(result.observation, cell_group.GONE)
        self.assertTrue(self.wait_gone(sleeper), "sleeper survived retained-pgid cleanup")

    @unittest.skipUnless(os.name == "posix", "SIGUSR1 stack diagnostics require POSIX")
    def test_lifecycle_waits_fail_loudly_on_surviving_or_exited_children(self):
        exited = subprocess.Popen(
            self.python("raise SystemExit(7)"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.addCleanup(reap_or_kill, exited)
        exited.wait(timeout=load_tolerant_timeout(15.0))
        with unittest.mock.patch.object(time, "sleep") as sleep:
            with self.assertRaises(AssertionError) as early:
                self.wait_file(self.dir / "never-published.pid", timeout=60, proc=exited)
        sleep.assert_not_called()
        self.assertIn("returncode=7", str(early.exception))

        ready = self.dir / "stuck.ready"
        stuck = subprocess.Popen(
            self.python(
                "import faulthandler, os, pathlib, signal, sys\n"
                "faulthandler.register(signal.SIGUSR1)\n"
                "def wait_forever():\n"
                "    pathlib.Path(sys.argv[1] + '.pending').write_text('ready')\n"
                "    os.replace(sys.argv[1] + '.pending', sys.argv[1])\n"
                "    while True: signal.pause()\n"
                "wait_forever()\n",
                ready,
            ),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.addCleanup(reap_or_kill, stuck)
        self.wait_file(ready, proc=stuck)
        self.assertFalse(self.wait_gone(stuck.pid, timeout=0.1))
        with self.assertRaises(AssertionError) as hung:
            self.communicate_with_load_cap(stuck, stuck.pid, label="stuck control", timeout=0.1)
        message = str(hung.exception)
        self.assertIn("stuck control exceeded 0.1s", message)
        self.assertIn("descendant_alive=True", message)
        self.assertIn("driver stderr (SIGUSR1 stack):", message)
        self.assertIn("wait_forever", message)

    @unittest.skipUnless(sys.platform == "linux", "the shared cell death guard is Linux-specific")
    def test_shared_cells_retain_the_slot_through_launcher_or_driver_death(self):
        import fcntl

        worker = (
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            + publish_pid("sys.argv[1]", "os.getpid()")
            + "time.sleep(300)\n"
        )
        leader = (
            "import subprocess, sys\n"
            f"subprocess.run([sys.executable, '-c', {worker!r}, sys.argv[1]], check=True)\n"
        )
        driver_source = (
            "import os, subprocess, sys, cells\n"
            "cells.install_cancellation('test shared cells')\n"
            "cells.run_in_group([sys.executable, '-c', sys.argv[1], sys.argv[2]], "
            "'.', os.environ, 60, subprocess.DEVNULL, subprocess.DEVNULL)\n"
        )
        launcher_source = (
            "import signal, subprocess, sys\n"
            "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
            "driver = subprocess.Popen(sys.argv[2:], close_fds=False)\n"
            + publish_pid("sys.argv[1]", "driver.pid")
            + "sys.exit(driver.wait())\n"
        )
        for victim in ("launcher", "driver"):
            with self.subTest(victim=victim):
                pidfile = self.dir / f"{victim}-cell.pid"
                kill_the_group_on_cleanup(self, pidfile)
                driver_file = self.dir / f"{victim}-driver.pid"
                lockfile = self.dir / f"{victim}.lock"
                with lockfile.open("wb") as slot:
                    fcntl.flock(slot, fcntl.LOCK_EX)
                    launcher = subprocess.Popen(
                        self.python(launcher_source, driver_file,
                                    *self.python(driver_source, leader, pidfile)),
                        cwd=HERE, pass_fds=(slot.fileno(),), start_new_session=True,
                        stderr=subprocess.DEVNULL,
                    )
                try:
                    self.wait_file(pidfile)
                    self.wait_file(driver_file)
                    holder = int(pidfile.read_text())
                    pgid = os.getpgid(holder)
                    driver_pid = int(driver_file.read_text())
                    self.assertTrue(self.alive(holder))
                    with lockfile.open("rb") as contender:
                        flags = fcntl.LOCK_EX | fcntl.LOCK_NB
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(contender, flags)
                        if victim == "launcher":
                            launcher.terminate()
                        else:
                            os.kill(driver_pid, signal.SIGKILL)
                        launcher.wait(timeout=load_tolerant_timeout(10.0))
                        deadline = time.monotonic() + load_tolerant_timeout(5.0)
                        while True:
                            try:
                                fcntl.flock(contender, flags)
                                break
                            except BlockingIOError:
                                if time.monotonic() >= deadline:
                                    self.fail("the cell's slot was never released")
                                time.sleep(0.02)
                        self.assertFalse(self.alive(holder), "slot released with a live cell member")
                        self.assertFalse(self.alive(pgid), "slot released with a live cell leader")
                finally:
                    if launcher.poll() is None:
                        launcher.kill()
                        launcher.wait()
                    if driver_file.exists() and self.alive(int(driver_file.read_text())):
                        with contextlib.suppress(ProcessLookupError):
                            os.kill(int(driver_file.read_text()), signal.SIGKILL)

    def _parse_published_process(self, text):
        """Parse ``<pid>`` or ``<pid>:<starttime>`` published by a fixture."""
        raw = text.strip()
        if ":" in raw:
            pid_s, start = raw.split(":", 1)
            return int(pid_s), start
        return int(raw), None

    def _open_verified_pidfd(self, pid, start_token):
        """Open a pidfd for ``(pid, start_token)`` while it is still the same process."""
        if not (hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal")):
            return None
        try:
            fd = os.pidfd_open(pid)
        except OSError:
            return None
        if start_token is not None and cell_group.launcher_identity(pid) != f"{pid}:{start_token}":
            os.close(fd)
            return None
        return fd

    def _kill_verified_process(self, pid, start_token, pidfd=None):
        """SIGKILL a fixture process via its pidfd or verified start token; never a recycled PID."""
        if pidfd is not None:
            with contextlib.suppress(ProcessLookupError):
                signal.pidfd_send_signal(pidfd, signal.SIGKILL)
            return
        if start_token is not None and cell_group.launcher_identity(pid) == f"{pid}:{start_token}":
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)

    @unittest.skipUnless(sys.platform == "linux", "launcher handoff guards are Linux-specific")
    def test_early_launcher_death_before_cancellation_is_detected_and_releases_slot(self):
        import fcntl

        driver_source = (
            "import os, pathlib, signal, sys, time, cell_group, cells\n"
            + publish_pid("sys.argv[1]", "cell_group.launcher_identity() or os.getpid()")
            + "while not pathlib.Path(sys.argv[2]).exists():\n"
            "    time.sleep(0.01)\n"
            "cells.install_cancellation('early launcher test')\n"
            "pathlib.Path(sys.argv[3]).write_text(f'survived ppid={os.getppid()}')\n"
            "signal.pause()\n"
        )
        python_launcher = (
            "import os, signal, subprocess, sys, cell_group\n"
            "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
            "mode = sys.argv[1]\n"
            "driver_argv = sys.argv[2:]\n"
            "if mode == 'pidfd':\n"
            "    proc = cell_group.launch_driver(driver_argv, close_fds=False, prefer_fd=True)\n"
            "elif mode == 'id':\n"
            "    proc = cell_group.launch_driver(driver_argv, close_fds=False, prefer_fd=False)\n"
            "elif mode == 'pipe':\n"
            "    r, w = os.pipe()\n"
            "    os.set_inheritable(r, True)\n"
            "    env = dict(os.environ)\n"
            "    env.pop(cell_group.LAUNCHER_ID_ENV, None)\n"
            "    env[cell_group.LAUNCHER_FD_ENV] = str(r)\n"
            "    try:\n"
            "        proc = subprocess.Popen(driver_argv, env=env, close_fds=False)\n"
            "    finally:\n"
            "        os.close(r)\n"
            "    # Keep w open until this launcher dies.\n"
            "    sys.exit(proc.wait())\n"
            "sys.exit(proc.wait())\n"
        )
        shell_launcher = (
            f". {str(HERE / 'launcher-identity.sh')!r}\n"
            'run_with_launcher_identity "$@"\n'
        )
        # Attached launches start with default SIGHUP; restore the test process's disposition.
        prev_hup = signal.getsignal(signal.SIGHUP)
        self.addCleanup(signal.signal, signal.SIGHUP, prev_hup)
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        for mode in ("pidfd", "id", "pipe", "shell"):
            with self.subTest(mode=mode):
                driver_file = self.dir / f"early-{mode}-driver.pid"
                proceed = self.dir / f"early-{mode}-proceed"
                after_marker = self.dir / f"early-{mode}-survived"
                stderr_file = self.dir / f"early-{mode}-stderr"
                lockfile = self.dir / f"early-{mode}.lock"
                driver_argv = self.python(driver_source, driver_file, proceed, after_marker)
                if mode == "shell":
                    launcher_argv = ["bash", "-c", shell_launcher, "early-shell", *driver_argv]
                else:
                    launcher_argv = self.python(python_launcher, mode, *driver_argv)
                with lockfile.open("wb") as slot, stderr_file.open("wb") as err_out:
                    fcntl.flock(slot, fcntl.LOCK_EX)
                    launcher = subprocess.Popen(
                        launcher_argv,
                        cwd=HERE,
                        pass_fds=(slot.fileno(),),
                        start_new_session=True,
                        stdout=subprocess.DEVNULL,
                        stderr=err_out,
                    )
                driver_pid = None
                driver_start = None
                driver_pidfd = None
                try:
                    self.wait_file(driver_file, proc=launcher)
                    driver_pid, driver_start = self._parse_published_process(driver_file.read_text())
                    driver_pidfd = self._open_verified_pidfd(driver_pid, driver_start)
                    with lockfile.open("rb") as contender:
                        flags = fcntl.LOCK_EX | fcntl.LOCK_NB
                        # Kill and reap the launcher strictly BEFORE the driver registers cancellation.
                        launcher.kill()
                        launcher.wait(timeout=load_tolerant_timeout(10.0))
                        # With the launcher gone and the driver paused, contention proves the driver
                        # itself inherited and holds the slot before it cancels and releases it.
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(contender, flags)
                        proceed.touch()
                        deadline = time.monotonic() + load_tolerant_timeout(10.0)
                        while True:
                            try:
                                fcntl.flock(contender, flags)
                                break
                            except BlockingIOError:
                                if time.monotonic() >= deadline:
                                    self.fail(
                                        f"mode={mode}: driver failed to release slot after early "
                                        f"launcher death (marker={after_marker.exists()}, "
                                        f"stderr={stderr_file.read_text(errors='replace')!r})"
                                    )
                                time.sleep(0.02)
                    self.assertTrue(
                        self.wait_gone(driver_pid),
                        f"mode={mode}: driver pid {driver_pid} survived early launcher death",
                    )
                    self.assertFalse(
                        after_marker.exists(),
                        f"mode={mode}: driver proceeded past install_cancellation "
                        f"({after_marker.read_text() if after_marker.exists() else ''})",
                    )
                    self.assertIn(
                        "early launcher test: terminated by signal",
                        stderr_file.read_text(errors="replace"),
                    )
                finally:
                    if launcher.poll() is None:
                        launcher.kill()
                        launcher.wait()
                    if driver_pid is None and driver_file.exists():
                        driver_pid, driver_start = self._parse_published_process(
                            driver_file.read_text()
                        )
                    if driver_pid is not None:
                        self._kill_verified_process(driver_pid, driver_start, driver_pidfd)
                    if driver_pidfd is not None:
                        os.close(driver_pidfd)

    @unittest.skipUnless(sys.platform == "linux", "launcher identity checks are Linux-specific")
    def test_launcher_identity_detects_reused_pid_and_zombie_launcher(self):
        self.addCleanup(setattr, cell_group, "_launcher_guard_pid", cell_group._launcher_guard_pid)
        for label, stat_seq in (
            ("missing", [None]),
            ("zombie", [("Z", "12345")]),
            ("reused_before_open", [("S", "99999")]),
            ("reused_after_open", [("S", "12345"), ("S", "99999")]),
        ):
            with self.subTest(case=label):
                cell_group._launcher_guard_pid = None
                env = {cell_group.LAUNCHER_ID_ENV: "424242:12345"}
                with (
                    unittest.mock.patch.dict(os.environ, env, clear=False),
                    unittest.mock.patch.object(signal, "getsignal", return_value=signal.SIG_DFL),
                    unittest.mock.patch.object(cell_group, "_read_proc_stat", side_effect=stat_seq),
                    unittest.mock.patch.object(os, "pidfd_open", return_value=99) as pidfd_open,
                    unittest.mock.patch.object(os, "close") as close_fd,
                    unittest.mock.patch.object(cell_group, "_start_launcher_guard") as start_guard,
                    unittest.mock.patch.object(signal, "raise_signal") as raise_sig,
                ):
                    cell_group.cancel_on_launcher_exit()
                raise_sig.assert_called_once_with(signal.SIGTERM)
                start_guard.assert_not_called()
                if label == "reused_after_open":
                    pidfd_open.assert_called_once_with(424242)
                    close_fd.assert_called_once_with(99)
                else:
                    pidfd_open.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "launcher handoff validation is Linux-specific")
    def test_invalid_launcher_handoff_env_fails_closed(self):
        self.addCleanup(setattr, cell_group, "_launcher_guard_pid", cell_group._launcher_guard_pid)
        for bad_fd in ("", "abc", "0", "2", "99999"):
            with self.subTest(bad_fd=bad_fd):
                cell_group._launcher_guard_pid = None
                with (
                    unittest.mock.patch.dict(
                        os.environ, {cell_group.LAUNCHER_FD_ENV: bad_fd}, clear=False
                    ),
                    unittest.mock.patch.object(signal, "getsignal", return_value=signal.SIG_DFL),
                    unittest.mock.patch.object(cell_group, "_start_launcher_guard") as start_guard,
                ):
                    with self.assertRaises(ValueError):
                        cell_group.cancel_on_launcher_exit()
                start_guard.assert_not_called()

        # A regular file fd must be rejected without closing the caller's unrelated descriptor.
        with tempfile.TemporaryFile() as regular:
            cell_group._launcher_guard_pid = None
            with (
                unittest.mock.patch.dict(
                    os.environ, {cell_group.LAUNCHER_FD_ENV: str(regular.fileno())}, clear=False
                ),
                unittest.mock.patch.object(signal, "getsignal", return_value=signal.SIG_DFL),
                unittest.mock.patch.object(cell_group, "_start_launcher_guard") as start_guard,
            ):
                with self.assertRaises(ValueError):
                    cell_group.cancel_on_launcher_exit()
            start_guard.assert_not_called()
            os.fstat(regular.fileno())  # still open

        # Self pidfd must be rejected without closing or arming a guard against self.
        if hasattr(os, "pidfd_open"):
            try:
                self_fd = os.pidfd_open(os.getpid())
            except OSError as exc:
                if exc.errno != errno.ENOSYS:
                    raise
            else:
                try:
                    cell_group._launcher_guard_pid = None
                    with (
                        unittest.mock.patch.dict(
                            os.environ, {cell_group.LAUNCHER_FD_ENV: str(self_fd)}, clear=False
                        ),
                        unittest.mock.patch.object(signal, "getsignal", return_value=signal.SIG_DFL),
                        unittest.mock.patch.object(cell_group, "_start_launcher_guard") as start_guard,
                    ):
                        with self.assertRaises(ValueError):
                            cell_group.cancel_on_launcher_exit()
                    start_guard.assert_not_called()
                    os.fstat(self_fd)  # still open
                finally:
                    os.close(self_fd)

        for bad_id in ("", "123", "0:100", "-1:100", "123:abc", "123:456:789", f"{os.getpid()}:1"):
            with self.subTest(bad_id=bad_id):
                cell_group._launcher_guard_pid = None
                with (
                    unittest.mock.patch.dict(
                        os.environ, {cell_group.LAUNCHER_ID_ENV: bad_id}, clear=False
                    ),
                    unittest.mock.patch.object(signal, "getsignal", return_value=signal.SIG_DFL),
                    unittest.mock.patch.object(cell_group, "_start_launcher_guard") as start_guard,
                ):
                    with self.assertRaises(ValueError):
                        cell_group.cancel_on_launcher_exit()
                start_guard.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "launcher handoff guards are Linux-specific")
    def test_launcher_handoff_preserves_nohup_and_is_idempotent(self):
        # 1. Under inherited SIGHUP=SIG_IGN, an explicit handoff FD is closed and stripped from
        #    os.environ without cancelling the driver when the launcher exits.
        ready = self.dir / "nohup-handoff.pid"
        driver = (
            "import os, signal, sys, time, cell_group, cells\n"
            "parent = os.getppid()\n"
            "fd_num = int(os.environ[cell_group.LAUNCHER_FD_ENV])\n"
            "cells.install_cancellation('nohup handoff')\n"
            "assert cell_group.LAUNCHER_FD_ENV not in os.environ\n"
            "assert cell_group.LAUNCHER_ID_ENV not in os.environ\n"
            "try:\n"
            "    os.fstat(fd_num)\n"
            "except OSError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('inherited launcher fd was not closed')\n"
            + publish_pid("sys.argv[1]", "cell_group.launcher_identity() or os.getpid()")
            + "while os.getppid() == parent:\n"
            "    time.sleep(0.01)\n"
            "print('nohup handoff survived', flush=True)\n"
        )
        # Use an explicit pipe descriptor so the nohup FD-cleanup leg runs independently of
        # whether the kernel provides pidfd_open.
        launcher = (
            "import os, pathlib, signal, subprocess, sys, time, cell_group\n"
            "signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
            "r, w = os.pipe()\n"
            "env = dict(os.environ)\n"
            "env.pop(cell_group.LAUNCHER_ID_ENV, None)\n"
            "env[cell_group.LAUNCHER_FD_ENV] = str(r)\n"
            "try:\n"
            "    subprocess.Popen(sys.argv[2:], env=env, pass_fds=(r,), stdin=subprocess.DEVNULL)\n"
            "finally:\n"
            "    os.close(r)\n"
            "while not pathlib.Path(sys.argv[1]).exists():\n"
            "    time.sleep(0.01)\n"
            "sys.stdin.buffer.read(1)\n"
            "os.close(w)\n"
        )
        with subprocess.Popen(
            self.python(launcher, ready, *self.python(driver, ready)),
            cwd=HERE, start_new_session=True, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        ) as proc:
            driver_pid = None
            driver_start = None
            driver_pidfd = None
            try:
                self.wait_file(ready, proc=proc)
                driver_pid, driver_start = self._parse_published_process(ready.read_text())
                driver_pidfd = self._open_verified_pidfd(driver_pid, driver_start)
                out, err = proc.communicate(input="x", timeout=load_tolerant_timeout(15.0))
                self.assertEqual(proc.returncode, 0, err)
                self.assertEqual(out, "nohup handoff survived\n", err)
            finally:
                if proc.poll() is None:
                    proc.kill()
                if driver_pid is None and ready.exists():
                    driver_pid, driver_start = self._parse_published_process(ready.read_text())
                if driver_pid is not None:
                    self._kill_verified_process(driver_pid, driver_start, driver_pidfd)
                if driver_pidfd is not None:
                    os.close(driver_pidfd)

        # 2. Repeated cancel_on_launcher_exit() calls in one PID (e.g. ab.py -> bin_cells.main)
        #    are idempotent and do not spawn a second guard.
        self.addCleanup(setattr, cell_group, "_launcher_guard_pid", cell_group._launcher_guard_pid)
        cell_group._launcher_guard_pid = None
        r, w = os.pipe()
        self.addCleanup(os.close, w)
        with (
            unittest.mock.patch.dict(os.environ, {cell_group.LAUNCHER_FD_ENV: str(r)}, clear=False),
            unittest.mock.patch.object(signal, "getsignal", return_value=signal.SIG_DFL),
            unittest.mock.patch.object(cell_group, "_start_launcher_guard") as start_guard,
        ):
            cell_group.cancel_on_launcher_exit()
            cell_group.cancel_on_launcher_exit()
        start_guard.assert_called_once_with(r)
        with self.assertRaises(OSError):
            os.fstat(r)  # consumed and closed on first call

    @unittest.skipUnless(sys.platform == "linux", "ENOSYS fallback is Linux-specific")
    def test_launcher_handoff_without_pidfd_syscall_falls_back_cleanly(self):
        enosys = OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))
        with unittest.mock.patch.object(os, "pidfd_open", side_effect=enosys):
            with cell_group.launcher_handoff({}) as (child_env, extra_fds):
                self.assertEqual(extra_fds, ())
                self.assertNotIn(cell_group.LAUNCHER_FD_ENV, child_env)
                self.assertEqual(
                    child_env.get(cell_group.LAUNCHER_ID_ENV),
                    cell_group.launcher_identity(),
                )

        # Even without pidfd_open, a pipe lifetime descriptor triggers cancellation via the
        # --launcher-fd-guard fallback when the launcher closes its write end.
        ready = self.dir / "enosys-pipe.pid"
        driver = (
            "import errno, os, signal, sys, unittest.mock, cells\n"
            "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
            "enosys = OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))\n"
            "with unittest.mock.patch.object(os, 'pidfd_open', side_effect=enosys):\n"
            "    cells.install_cancellation('enosys pipe test')\n"
            + publish_pid("sys.argv[1]", "os.getpid()")
            + "signal.pause()\n"
        )
        r, w = os.pipe()
        self.addCleanup(lambda: None if w is None else os.close(w))
        env = dict(os.environ)
        env.pop(cell_group.LAUNCHER_ID_ENV, None)
        env[cell_group.LAUNCHER_FD_ENV] = str(r)
        try:
            proc = subprocess.Popen(
                self.python(driver, ready),
                cwd=HERE, env=env, pass_fds=(r,),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
        finally:
            os.close(r)
        self.addCleanup(reap_or_kill, proc)
        self.wait_file(ready, proc=proc)
        os.close(w)
        w = None
        _, err = proc.communicate(timeout=load_tolerant_timeout(15.0))
        self.assertIn("enosys pipe test: terminated by signal", err)

    @unittest.skipUnless(sys.platform == "linux", "launcher fd handoff is Linux-specific")
    def test_launch_driver_keeps_launcher_fd_with_pass_fds_and_relocates_stdio_slots(self):
        # 1. CPython overrides close_fds=False whenever pass_fds is non-empty; launch_driver must
        #    include its launcher pidfd in pass_fds so both the caller's fd and the launcher fd
        #    arrive open in the child.
        with tempfile.TemporaryFile() as extra:
            extra.write(b"extra payload")
            extra.seek(0)
            proc = cell_group.launch_driver(
                self.python(
                    "import os, sys, cell_group\n"
                    "data = os.read(int(sys.argv[1]), 64).decode()\n"
                    "fd_raw = os.environ.get(cell_group.LAUNCHER_FD_ENV)\n"
                    "if fd_raw is not None:\n"
                    "    fd = int(fd_raw)\n"
                    "    assert fd >= 3, fd\n"
                    "    os.fstat(fd)\n"
                    "print(data, flush=True)\n",
                    extra.fileno(),
                ),
                cwd=HERE,
                close_fds=False,
                pass_fds=(extra.fileno(),),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.addCleanup(reap_or_kill, proc)
            out, err = proc.communicate(timeout=load_tolerant_timeout(15.0))
            self.assertEqual((proc.returncode, out), (0, "extra payload\n"), err)

        # 2. A pidfd allocated in a stdio slot (0, 1, or 2) is relocated to >= 3 before export.
        r, w = os.pipe()
        self.addCleanup(os.close, w)
        with (
            unittest.mock.patch.object(os, "pidfd_open", return_value=2),
            unittest.mock.patch.object(cell_group, "_relocate_fd_above_stdio", return_value=r) as reloc,
        ):
            with cell_group.launcher_handoff({}) as (child_env, extra_fds):
                reloc.assert_called_once_with(2)
                self.assertEqual(child_env[cell_group.LAUNCHER_FD_ENV], str(r))
                self.assertEqual(extra_fds, (r,))
        with self.assertRaises(OSError):
            os.fstat(r)  # closed on context exit

        # Direct test of _relocate_fd_above_stdio: dupes low fd to >= 3 with CLOEXEC and closes it.
        import fcntl

        low_r, low_w = os.pipe()
        self.addCleanup(os.close, low_w)
        with (
            unittest.mock.patch.object(fcntl, "fcntl", return_value=low_r) as mock_fcntl,
            unittest.mock.patch.object(os, "close") as mock_close,
        ):
            self.assertEqual(cell_group._relocate_fd_above_stdio(1), low_r)
        mock_fcntl.assert_called_once_with(1, fcntl.F_DUPFD_CLOEXEC, 3)
        mock_close.assert_called_once_with(1)
        os.close(low_r)

    @unittest.skipUnless(sys.platform == "linux", "launcher handoff guards are Linux-specific")
    def test_gh2372_bf16_crown_early_launcher_death_releases_slot(self):
        import fcntl

        fake_root = self.dir / "crown-root"
        exe = fake_root / "_build/default/benchmarks/runners/ocannl/bench_bf16_crown.exe"
        exe.parent.mkdir(parents=True)
        exe_marker = self.dir / "crown-exe-ran"
        exe.write_text(
            "#!/usr/bin/env python3\n"
            f"import pathlib; pathlib.Path({str(exe_marker)!r}).write_text('ran')\n"
        )
        exe.chmod(0o755)

        driver_file = self.dir / "crown-driver.pid"
        proceed = self.dir / "crown-proceed"
        stderr_file = self.dir / "crown-stderr"
        lockfile = self.dir / "crown.lock"

        # Hook cells.py startup via sitecustomize.py so we exercise the literal
        # benchmarks/gh2372_bf16_crown.py -> benchmarks/cells.py launch before
        # cells.install_cancellation() runs.
        site_dir = self.dir / "site"
        site_dir.mkdir()
        (site_dir / "sitecustomize.py").write_text(
            "import os, pathlib, sys, time\n"
            "if sys.argv and sys.argv[0].endswith('cells.py'):\n"
            f"    sys.path.insert(0, {str(HERE)!r})\n"
            "    import cell_group\n"
            "    "
            + publish_pid(repr(str(driver_file)), "cell_group.launcher_identity() or os.getpid()")
            + f"    while not pathlib.Path({str(proceed)!r}).exists():\n"
            "        time.sleep(0.01)\n"
        )

        prev_hup = signal.getsignal(signal.SIGHUP)
        self.addCleanup(signal.signal, signal.SIGHUP, prev_hup)
        signal.signal(signal.SIGHUP, signal.SIG_DFL)

        env = dict(os.environ)
        env.pop("OCANNL_BUILD_FILES_PREFIX", None)
        existing_pp = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{site_dir}{os.pathsep}{existing_pp}" if existing_pp else str(site_dir)
        )

        with lockfile.open("wb") as slot, stderr_file.open("wb") as err_out:
            fcntl.flock(slot, fcntl.LOCK_EX)
            launcher = subprocess.Popen(
                [sys.executable, str(HERE / "gh2372_bf16_crown.py"), str(fake_root), "hip"],
                cwd=HERE,
                env=env,
                pass_fds=(slot.fileno(),),
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=err_out,
            )
        driver_pid = None
        driver_start = None
        driver_pidfd = None
        try:
            self.wait_file(driver_file, proc=launcher)
            driver_pid, driver_start = self._parse_published_process(driver_file.read_text())
            driver_pidfd = self._open_verified_pidfd(driver_pid, driver_start)
            with lockfile.open("rb") as contender:
                flags = fcntl.LOCK_EX | fcntl.LOCK_NB
                launcher.kill()
                launcher.wait(timeout=load_tolerant_timeout(10.0))
                # With gh2372_bf16_crown.py dead and cells.py paused in startup, contention proves
                # cells.py inherited the slot before install_cancellation detects the dead launcher.
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(contender, flags)
                proceed.touch()
                deadline = time.monotonic() + load_tolerant_timeout(10.0)
                while True:
                    try:
                        fcntl.flock(contender, flags)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            self.fail(
                                "gh2372_bf16_crown early launcher death left slot held "
                                f"(exe_ran={exe_marker.exists()}, "
                                f"stderr={stderr_file.read_text(errors='replace')!r})"
                            )
                        time.sleep(0.02)
            self.assertTrue(self.wait_gone(driver_pid))
            self.assertFalse(exe_marker.exists(), "bench_bf16_crown.exe ran after early launcher death")
            self.assertIn("cells: terminated by signal", stderr_file.read_text(errors="replace"))
        finally:
            if launcher.poll() is None:
                launcher.kill()
                launcher.wait()
            if driver_pid is None and driver_file.exists():
                driver_pid, driver_start = self._parse_published_process(driver_file.read_text())
            if driver_pid is not None:
                self._kill_verified_process(driver_pid, driver_start, driver_pidfd)
            if driver_pidfd is not None:
                os.close(driver_pidfd)

    @unittest.skipUnless(sys.platform == "linux", "pidfd guard relocation is Linux-specific")
    def test_launcher_guard_survives_closed_stdin_and_cancels_on_launcher_exit(self):
        import fcntl

        # With stdin (fd 0) closed before cancel_on_launcher_exit(), both driver_fd (pidfd mode)
        # and launcher_fd (id mode) would land on fd 0 and collide with Popen(stdin=DEVNULL)
        # unless relocated above stdio slots.
        driver_source = (
            "import os, signal, sys, cell_group, cells\n"
            "os.close(0)\n"
            "cells.install_cancellation('closed stdin test')\n"
            + publish_pid("sys.argv[1]", "cell_group.launcher_identity() or os.getpid()")
            + "signal.pause()\n"
        )
        launcher_source = (
            "import signal, sys, cell_group\n"
            "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
            "prefer_fd = sys.argv[1] == 'pidfd'\n"
            "proc = cell_group.launch_driver(sys.argv[2:], close_fds=False, prefer_fd=prefer_fd)\n"
            "sys.exit(proc.wait())\n"
        )
        for mode in ("pidfd", "id"):
            with self.subTest(mode=mode):
                driver_file = self.dir / f"closed-stdin-{mode}.pid"
                stderr_file = self.dir / f"closed-stdin-{mode}.err"
                lockfile = self.dir / f"closed-stdin-{mode}.lock"
                with lockfile.open("wb") as slot, stderr_file.open("wb") as err_out:
                    fcntl.flock(slot, fcntl.LOCK_EX)
                    launcher = subprocess.Popen(
                        self.python(
                            launcher_source, mode, *self.python(driver_source, driver_file)
                        ),
                        cwd=HERE,
                        pass_fds=(slot.fileno(),),
                        start_new_session=True,
                        stdout=subprocess.DEVNULL,
                        stderr=err_out,
                    )
                driver_pid = None
                driver_start = None
                driver_pidfd = None
                try:
                    self.wait_file(driver_file, proc=launcher)
                    driver_pid, driver_start = self._parse_published_process(driver_file.read_text())
                    driver_pidfd = self._open_verified_pidfd(driver_pid, driver_start)
                    with lockfile.open("rb") as contender:
                        flags = fcntl.LOCK_EX | fcntl.LOCK_NB
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(contender, flags)
                        # Launcher stayed alive through registration; now kill it and verify the
                        # guard cancels the driver and releases the slot.
                        launcher.kill()
                        launcher.wait(timeout=load_tolerant_timeout(10.0))
                        deadline = time.monotonic() + load_tolerant_timeout(10.0)
                        while True:
                            try:
                                fcntl.flock(contender, flags)
                                break
                            except BlockingIOError:
                                if time.monotonic() >= deadline:
                                    self.fail(
                                        f"mode={mode}: closed-stdin driver failed to cancel on "
                                        f"launcher exit (stderr={stderr_file.read_text(errors='replace')!r})"
                                    )
                                time.sleep(0.02)
                    self.assertTrue(self.wait_gone(driver_pid))
                    self.assertIn(
                        "closed stdin test: terminated by signal",
                        stderr_file.read_text(errors="replace"),
                    )
                finally:
                    if launcher.poll() is None:
                        launcher.kill()
                        launcher.wait()
                    if driver_pid is None and driver_file.exists():
                        driver_pid, driver_start = self._parse_published_process(
                            driver_file.read_text()
                        )
                    if driver_pid is not None:
                        self._kill_verified_process(driver_pid, driver_start, driver_pidfd)
                    if driver_pidfd is not None:
                        os.close(driver_pidfd)

    @unittest.skipUnless(sys.platform == "linux", "ENOSYS leader-exit guard is Linux-specific")
    def test_launcher_identity_guard_survives_leader_thread_exit_without_pidfd(self):
        # Complementary ENOSYS control: the thread-group leader calls pthread_exit(0) (leaving
        # /proc/<pid>/stat in state 'Z' with num_threads > 1) while a worker thread keeps the
        # launcher process alive. The polling guard must keep the driver alive until the worker
        # thread also exits and ends the process.
        ready = self.dir / "enosys-leader-driver.pid"
        worker_ready = self.dir / "enosys-leader-worker-ready"
        finish_worker = self.dir / "enosys-leader-finish-worker"
        driver_alive_after = self.dir / "enosys-leader-driver-alive"
        check_driver = self.dir / "enosys-leader-check-driver"
        stderr_file = self.dir / "enosys-leader-stderr"

        driver = (
            "import errno, os, pathlib, signal, sys, time, unittest.mock, cell_group, cells\n"
            "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
            "enosys = OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))\n"
            "with unittest.mock.patch.object(os, 'pidfd_open', side_effect=enosys):\n"
            "    cells.install_cancellation('enosys leader test')\n"
            + publish_pid("sys.argv[1]", "cell_group.launcher_identity() or os.getpid()")
            + "while not pathlib.Path(sys.argv[2]).exists():\n"
            "    time.sleep(0.01)\n"
            "pathlib.Path(sys.argv[3]).touch()\n"
            "signal.pause()\n"
        )
        launcher = (
            "import ctypes, errno, os, pathlib, signal, subprocess, sys, threading, time, unittest.mock, cell_group\n"
            "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
            "enosys = OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))\n"
            "with unittest.mock.patch.object(os, 'pidfd_open', side_effect=enosys):\n"
            "    cell_group.launch_driver(sys.argv[4:], stdin=subprocess.DEVNULL)\n"
            "while not pathlib.Path(sys.argv[1]).exists():\n"
            "    time.sleep(0.01)\n"
            "def worker():\n"
            "    pathlib.Path(sys.argv[2]).touch()\n"
            "    while not pathlib.Path(sys.argv[3]).exists():\n"
            "        time.sleep(0.01)\n"
            "threading.Thread(target=worker).start()\n"
            "while not pathlib.Path(sys.argv[2]).exists():\n"
            "    time.sleep(0.01)\n"
            "ctypes.CDLL('libc.so.6').pthread_exit(ctypes.c_void_p(0))\n"
        )
        with stderr_file.open("wb") as err_out:
            proc = subprocess.Popen(
                self.python(
                    launcher, ready, worker_ready, finish_worker,
                    *self.python(driver, ready, check_driver, driver_alive_after),
                ),
                cwd=HERE, start_new_session=True,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err_out,
            )
        driver_pid = None
        driver_start = None
        driver_pidfd = None
        try:
            self.wait_file(ready, proc=proc)
            driver_pid, driver_start = self._parse_published_process(ready.read_text())
            driver_pidfd = self._open_verified_pidfd(driver_pid, driver_start)
            self.wait_file(worker_ready, proc=proc)
            # Wait until /proc/<launcher.pid>/stat shows leader state 'Z' with num_threads >= 2.
            deadline = time.monotonic() + load_tolerant_timeout(10.0)
            while True:
                try:
                    fields = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()
                except (OSError, IndexError):
                    fields = []
                if len(fields) > 17 and fields[0] == "Z" and int(fields[17]) >= 2:
                    break
                if time.monotonic() >= deadline:
                    self.fail(f"launcher leader never entered zombie-with-worker state: {fields!r}")
                time.sleep(0.01)
            # Let several 50 ms guard poll ticks elapse while the leader is 'Z' and worker lives.
            time.sleep(0.25)
            check_driver.touch()
            self.wait_file(driver_alive_after, proc=proc)
            self.assertTrue(
                self.alive(driver_pid),
                "driver was cancelled while launcher worker thread was still alive",
            )
            # Now let the worker thread exit, ending the launcher process.
            finish_worker.touch()
            proc.wait(timeout=load_tolerant_timeout(15.0))
            self.assertTrue(
                self.wait_gone(driver_pid),
                "driver survived after the launcher's last worker thread exited",
            )
            self.assertIn(
                "enosys leader test: terminated by signal",
                stderr_file.read_text(errors="replace"),
            )
        finally:
            finish_worker.touch()
            reap_or_kill(proc)
            if driver_pid is None and ready.exists():
                driver_pid, driver_start = self._parse_published_process(ready.read_text())
            if driver_pid is not None:
                self._kill_verified_process(driver_pid, driver_start, driver_pidfd)
            if driver_pidfd is not None:
                os.close(driver_pidfd)

    @unittest.skipUnless(sys.platform == "linux", "Linux handoff refusal is Linux-specific")
    def test_failed_linux_identity_capture_refuses_launch(self):
        # 1. Python launch_driver fails closed on Linux when neither pidfd nor procfs is usable
        #    and never starts the child.
        enosys = OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))
        child_marker = self.dir / "py-should-not-start"
        with (
            unittest.mock.patch.object(os, "pidfd_open", side_effect=enosys),
            unittest.mock.patch.object(cell_group, "_read_proc_stat", return_value=None),
            unittest.mock.patch.object(subprocess, "Popen") as mock_popen,
        ):
            with self.assertRaisesRegex(RuntimeError, "refusing to launch without handoff"):
                cell_group.launch_driver(
                    self.python(f"import pathlib; pathlib.Path({str(child_marker)!r}).touch()")
                )
            mock_popen.assert_not_called()
        self.assertFalse(child_marker.exists())

        # Non-Linux platforms keep launching without a Linux handoff.
        with unittest.mock.patch.object(sys, "platform", "darwin"):
            with cell_group.launcher_handoff({}) as (child_env, extra_fds):
                self.assertEqual(extra_fds, ())
                self.assertNotIn(cell_group.LAUNCHER_FD_ENV, child_env)
                self.assertNotIn(cell_group.LAUNCHER_ID_ENV, child_env)

        # 2. Shell launcher-identity.sh fails closed on Linux when identity capture fails and
        #    also fails closed when `uname -s` fails; neither case may start the child.
        for label, extra in (
            ("linux_stat_failed", ""),
            ("uname_failed", "uname() { return 1; }\n"),
        ):
            with self.subTest(case=label):
                sh_marker = self.dir / f"sh-should-not-start-{label}"
                script = (
                    f". {str(HERE / 'launcher-identity.sh')!r}\n"
                    "bench_launcher_identity() { return 1; }\n"
                    f"{extra}"
                    f'run_with_launcher_identity {sys.executable!r} -c '
                    f'"import pathlib; pathlib.Path({str(sh_marker)!r}).touch()"\n'
                )
                res = subprocess.run(
                    ["bash", "-c", script],
                    cwd=HERE, capture_output=True, text=True, timeout=load_tolerant_timeout(15.0),
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("refusing to launch without handoff", res.stderr)
                self.assertFalse(
                    sh_marker.exists(),
                    f"{label}: shell helper launched child despite failed identity capture",
                )

    @unittest.skipUnless(sys.platform == "linux", "ENOSYS thread-lifetime guard is Linux-specific")
    def test_launcher_identity_guard_waits_for_process_after_spawning_thread_exits_without_pidfd(self):
        ready = self.dir / "enosys-thread-driver.pid"
        thread_exited = self.dir / "enosys-thread-exited"
        after_thread = self.dir / "enosys-driver-after-thread"
        driver = (
            "import errno, os, pathlib, signal, sys, time, unittest.mock, cell_group, cells\n"
            "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
            "enosys = OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))\n"
            "with unittest.mock.patch.object(os, 'pidfd_open', side_effect=enosys):\n"
            "    cells.install_cancellation('enosys thread test')\n"
            + publish_pid("sys.argv[1]", "cell_group.launcher_identity() or os.getpid()")
            + "while not pathlib.Path(sys.argv[2]).exists():\n"
            "    time.sleep(0.01)\n"
            "pathlib.Path(sys.argv[3]).touch()\n"
            "signal.pause()\n"
        )
        launcher = (
            "import errno, os, pathlib, signal, subprocess, sys, threading, time, unittest.mock, cell_group\n"
            "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
            "enosys = OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))\n"
            "def launch():\n"
            "    with unittest.mock.patch.object(os, 'pidfd_open', side_effect=enosys):\n"
            "        cell_group.launch_driver(sys.argv[3:], stdin=subprocess.DEVNULL)\n"
            "    while not pathlib.Path(sys.argv[1]).exists():\n"
            "        time.sleep(0.01)\n"
            "thread = threading.Thread(target=launch)\n"
            "thread.start()\n"
            "thread.join()\n"
            "pathlib.Path(sys.argv[2]).touch()\n"
            "sys.stdin.buffer.read(1)\n"
        )
        with subprocess.Popen(
            self.python(
                launcher, ready, thread_exited,
                *self.python(driver, ready, thread_exited, after_thread),
            ),
            cwd=HERE, start_new_session=True, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ) as proc:
            driver_pid = None
            driver_start = None
            driver_pidfd = None
            try:
                self.wait_file(ready, proc=proc)
                driver_pid, driver_start = self._parse_published_process(ready.read_text())
                driver_pidfd = self._open_verified_pidfd(driver_pid, driver_start)
                self.wait_file(after_thread, proc=proc)
                _, err = proc.communicate(input=b"x", timeout=load_tolerant_timeout(15.0))
                self.assertEqual(proc.returncode, 0, err)
                self.assertIn(b"enosys thread test: terminated by signal", err)
                self.assertTrue(self.wait_gone(driver_pid))
            finally:
                if proc.poll() is None:
                    proc.kill()
                if driver_pid is None and ready.exists():
                    driver_pid, driver_start = self._parse_published_process(ready.read_text())
                if driver_pid is not None:
                    self._kill_verified_process(driver_pid, driver_start, driver_pidfd)
                if driver_pidfd is not None:
                    os.close(driver_pidfd)

    def test_shell_drivers_carry_launcher_identity_for_shared_cell_runners(self):
        """Every non-test benchmarks/*.sh invoking cells.py or bin_cells.py (not via `exec`)
        must source `launcher-identity.sh` and launch through `run_with_launcher_identity`.

        Closed dialect: scans non-comment lines containing `python3` plus `cells.py` or
        `bin_cells.py`. `exec python3 ...` (e.g. `gh1343_ab.sh`) replaces the shell and preserves
        its caller's launcher identity, so it is outside the requirement.
        """
        call_re = re.compile(r"\bpython3\b.*\b(?:cells|bin_cells)\.py\b")
        exec_re = re.compile(r"^\s*exec\s+")
        source_re = re.compile(r"^\s*(?:\.|source)\s+.*launcher-identity\.sh\b")

        def scan(text):
            sourced = any(source_re.search(line) for line in text.splitlines())
            bad = []
            hits = 0
            for lineno, raw in enumerate(text.splitlines(), 1):
                line = raw.lstrip()
                if not line or line.startswith("#"):
                    continue
                if not call_re.search(line) or exec_re.search(raw):
                    continue
                hits += 1
                if "run_with_launcher_identity " not in line or not sourced:
                    bad.append(lineno)
            return hits, bad

        # Two-sided negative controls.
        self.assertEqual(scan('python3 "$HERE/cells.py" cell\n'), (1, [1]))
        self.assertEqual(scan('. "$HERE/launcher-identity.sh"\npython3 "$HERE/bin_cells.py"\n'), (1, [2]))
        self.assertEqual(
            scan('. "$HERE/launcher-identity.sh"\nrun_with_launcher_identity python3 "$HERE/cells.py"\n'),
            (1, []),
        )
        self.assertEqual(scan('exec python3 "$HERE/bin_cells.py"\n'), (0, []))

        checked = []
        offenders = []
        for path in sorted(HERE.glob("*.sh")):
            if path.name.startswith("test-") or path.name == "launcher-identity.sh":
                continue
            hits, bad = scan(path.read_text())
            if hits:
                checked.append(path.name)
                offenders.extend(f"{path.name}:{ln}" for ln in bad)
        for required in ("gh1051_bf16_ab.sh", "gh1180_tie_ab.sh", "gh1253_cells.sh", "gh740_cells.sh"):
            self.assertIn(required, checked)
        self.assertEqual(offenders, [], "shell drivers launching cells.py/bin_cells.py without launcher identity")

    def gh1002_driver(self, child_source, pidfile, timeout=30):
        driver = subprocess.Popen(
            self.python(
                "import faulthandler, signal, subprocess, sys, gh1002_cells as driver\n"
                "if hasattr(signal, 'SIGUSR1'):\n"
                "    faulthandler.register(signal.SIGUSR1)\n"
                "from test.test_cell_group import cap_counted_from\n"
                # A terminal driver does not inherit SIG_IGN from a detached parent shell;
                # nohup preservation is pinned by test_a_nohup_driver_keeps_ignoring_hangups.
                "if hasattr(signal, 'SIGHUP'):\n"
                "    signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
                "driver._cancellation.install()\n"
                "driver.CELL_TERMINATE_GRACE_S = 0.1\n"
                f"driver.CELL_TIMEOUT_S = {timeout!r}\n"
                # The cap counts from the child's publication, not its spawn (gh-ocannl-1807).
                "with cap_counted_from(sys.argv[2]):\n"
                "    status = driver.run_in_own_group([sys.executable, '-c', sys.argv[1], "
                "sys.argv[2]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                "print(status)\n",
                child_source,
                pidfile,
            ),
            cwd=HERE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        self.addCleanup(reap_or_kill, driver)
        return driver

    def communicate_direct_term(self, driver, pid, marker, timeout=10):
        """Keep the response deadline; on failure collect the driver's stack before killing it.

        SIGUSR1 is installed before the cell can publish. The extra second is diagnostic
        collection after a failed deadline, never extra time in which the test can pass.
        """
        try:
            return driver.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            marker_written = marker.exists()
            marker_text = marker.read_text() if marker_written else None
            cell_alive = self.alive(pid)
            out, err = self.collect_driver_timeout_diagnostics(driver)
            self.fail(
                f"gh1002 driver exceeded {timeout}s: marker_written={marker_written}, "
                f"cell_alive={cell_alive}, marker={marker_text!r}, "
                f"driver_returncode={driver.returncode}\n"
                f"driver stdout:\n{out}\ndriver stderr (SIGUSR1 stack):\n{err}"
            )

    @unittest.skipUnless(os.name == "posix", "driver stack diagnostics require SIGUSR1")
    def test_gh1002_direct_term_timeout_reports_wait_and_cell_state(self):
        pidfile = self.dir / "gh1002-diagnostic.pid"
        kill_the_group_on_cleanup(self, pidfile)
        marker = self.dir / "not-written"
        driver = self.gh1002_driver(
            "import sys, time\n"
            + publish_pid("sys.argv[1]", "os.getpid()")
            + "time.sleep(300)\n",
            pidfile,
        )
        self.wait_file(pidfile)
        pid = int(pidfile.read_text())
        # Withhold TERM deliberately: the live wait must be visible, rather than just a
        # TimeoutExpired mentioning the Popen argv. Cleanup still owns the parked cell.
        with self.assertRaises(AssertionError) as failure:
            self.communicate_direct_term(driver, pid, marker, timeout=0.1)
        message = str(failure.exception)
        self.assertIn("marker_written=False, cell_alive=True", message)
        self.assertIn("driver stderr (SIGUSR1 stack):", message)
        self.assertIn("run_in_own_group", message)
        self.assertIn("test_cell_group.py", message)

    @unittest.skipUnless(os.name == "posix", "direct group signals require POSIX")
    def test_gh1002_cell_receives_direct_group_sigterm(self):
        pidfile = self.dir / "gh1002-direct.pid"
        kill_the_group_on_cleanup(self, pidfile)
        marker = self.dir / "term-received"
        driver = self.gh1002_driver(
            "import signal, sys, time, pathlib\n"
            f"def term(*_): pathlib.Path({str(marker)!r}).write_text('TERM'); sys.exit(0)\n"
            "signal.signal(signal.SIGTERM, term)\n"
            + publish_pid("sys.argv[1]", "os.getpid()")
            + "time.sleep(300)\n",
            pidfile,
        )
        self.wait_file(pidfile)
        pid = int(pidfile.read_text())
        os.killpg(pid, signal.SIGTERM)
        out, err = self.communicate_direct_term(driver, pid, marker)
        self.assertEqual(driver.returncode, 0, err)
        self.assertEqual(out.strip(), "0")
        self.assertEqual(marker.read_text(), "TERM")
        self.assertTrue(self.wait_gone(pid))

    @unittest.skipUnless(os.name == "posix", "driver signal fixtures require POSIX")
    def test_gh1002_driver_cancellation_collects_the_cell(self):
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            with self.subTest(signal=signum):
                pidfile = self.dir / f"gh1002-cancel-{signum}.pid"
                kill_the_group_on_cleanup(self, pidfile)
                driver = self.gh1002_driver(
                    "import sys, time\n"
                    + publish_pid("sys.argv[1]", "os.getpid()")
                    + "time.sleep(300)\n",
                    pidfile,
                    timeout=300,
                )
                self.wait_file(pidfile)
                pid = int(pidfile.read_text())
                driver.send_signal(signum)
                out, err = self.communicate_with_load_cap(
                    driver, pid, label=f"gh1002 driver (signal={signum})", base_s=10.0
                )
                self.assertNotEqual(driver.returncode, 0, (out, err))
                if signum == signal.SIGINT:
                    self.assertIn("KeyboardInterrupt", err)
                else:
                    self.assertIn(f"gh1002_cells: terminated by signal {signum}", err)
                self.assertTrue(self.wait_gone(pid), "cell outlived driver cancellation")

    def test_gh1002_timeout_collects_the_cell(self):
        pidfile = self.dir / "gh1002-timeout.pid"
        kill_the_group_on_cleanup(self, pidfile)
        driver = self.gh1002_driver(
            "import sys, time\n"
            + publish_pid("sys.argv[1]", "os.getpid()")
            + "time.sleep(300)\n",
            pidfile,
            timeout=2,
        )
        self.wait_file(pidfile)
        pid = int(pidfile.read_text())
        out, err = self.communicate_with_load_cap(
            driver, pid, label="gh1002 timeout driver", base_s=10.0
        )
        self.assertEqual(driver.returncode, 0, err)
        self.assertEqual(out.strip(), "timeout")
        self.assertTrue(self.wait_gone(pid))

    def test_gh1002_completed_cell_collects_its_descendant(self):
        pidfile = self.dir / "gh1002-descendant.pid"
        kill_the_group_on_cleanup(self, pidfile)
        driver = self.gh1002_driver(
            "import subprocess, sys\n"
            "kid = subprocess.Popen([sys.executable, '-c', "
            "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "time.sleep(300)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            + publish_pid("sys.argv[1]", "kid.pid"),
            pidfile,
        )
        self.wait_file(pidfile)
        pid = int(pidfile.read_text())
        out, err = self.communicate_with_load_cap(
            driver, pid, label="gh1002 completed-cell driver", base_s=10.0
        )
        self.assertEqual(driver.returncode, 0, err)
        self.assertEqual(out.strip(), "0")
        self.assertTrue(self.wait_gone(pid), "descendant outlived the completed cell")

    def test_gh1002_cleanup_failure_stops_the_matrix(self):
        group = unittest.mock.Mock()
        group.wait.return_value = 0
        group.pid = 123
        for observation, reaped in ((cell_group.UNKNOWN, True), (cell_group.GONE, False)):
            with self.subTest(observation=observation, reaped=reaped):
                result = cell_group.Termination(None, None, observation, reaped)
                with unittest.mock.patch.object(cell_group, "spawn", return_value=group), \
                     unittest.mock.patch.object(cell_group, "terminate", return_value=result):
                    with self.assertRaisesRegex(cell_group.CleanupFailed, "stopping the matrix"):
                        gh1002_cells.run_in_own_group(["fixture"])

    @unittest.skipUnless(os.name == "posix", "spawn-window signal injection requires POSIX")
    def test_gh1002_spawn_window_owns_cleanup_before_cancellation(self):
        pidfile = self.dir / "gh1002-spawn.pid"
        kill_the_group_on_cleanup(self, pidfile)
        spawned = []
        real_popen = subprocess.Popen
        cancellation = gh1002_cells._cancellation
        for sig in (signal.SIGTERM, signal.SIGINT):
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))
        self.addCleanup(setattr, cancellation, "depth", 0)
        self.addCleanup(setattr, cancellation, "held_signal", None)
        self.addCleanup(lambda: [kill_the_group(pid) for pid in spawned])
        cancellation.install()

        def spawn_then_cancel(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            spawned.append(proc.pid)
            os.kill(os.getpid(), signal.SIGTERM)
            return proc

        with unittest.mock.patch.object(cell_group.subprocess, "Popen", side_effect=spawn_then_cancel), \
             unittest.mock.patch.object(gh1002_cells, "CELL_TERMINATE_GRACE_S", 0.1):
            with self.assertRaises(SystemExit):
                gh1002_cells.run_in_own_group(
                    self.python(
                        "import sys, time\n"
                        + publish_pid("sys.argv[1]", "os.getpid()")
                        + "time.sleep(300)\n",
                        pidfile,
                    )
                )
        self.assertEqual(len(spawned), 1)
        self.assertTrue(self.wait_gone(spawned[0]))

    def gh1002_build_driver(self, builder_source, published, timeout=30, bare=False):
        """A driver process running gh1002's preflight build, with `builder_source` standing in for
        Dune and `self.dir` for ROOT. The builder is handed `published`, a path RELATIVE to its
        working directory, so a build started anywhere but ROOT publishes nowhere the test looks.

        `bare` runs the build the way it ran before gh-ocannl-1200, by a direct `subprocess.run`:
        the control showing that the fixture's sleeper does outlive a build which is not collected
        as a group, so that the managed path's reaping is a claim the fixture could have failed.
        The driver leads a session of its own so that the sleeper the control leaks sits in a group
        `kill_the_group` will collect, rather than in this test process's own."""
        build = (
            "subprocess.run(driver.BUILD_ARGV, cwd=driver.ROOT)"
            if bare
            else "driver.build_bench_gpt()"
        )
        driver = cell_group.spawn(
            self.python(
                "import faulthandler, pathlib, signal, subprocess, sys, gh1002_cells as driver\n"
                "if hasattr(signal, 'SIGUSR1'):\n"
                "    faulthandler.register(signal.SIGUSR1)\n"
                "from test.test_cell_group import cap_counted_from\n"
                # Same terminal-driver SIGHUP disposition as gh1002_driver.
                "if hasattr(signal, 'SIGHUP'):\n"
                "    signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
                "driver._cancellation.install()\n"
                "driver.CELL_TERMINATE_GRACE_S = 0.1\n"
                f"driver.BUILD_TIMEOUT_S = {timeout!r}\n"
                "driver.ROOT = pathlib.Path(sys.argv[2])\n"
                "driver.BUILD_ARGV = [sys.executable, '-c', sys.argv[1], sys.argv[3]]\n"
                # The deadline counts from the builder's publication (gh-ocannl-1807).
                "with cap_counted_from(driver.ROOT / sys.argv[3]):\n"
                f"    {build}\n"
                "print('built')\n",
                builder_source,
                self.dir,
                published,
            ),
            cwd=HERE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # LIFO cleanup: terminate the managed group/Job first so surviving descendants release
        # inherited pipes (unblocking Windows communicate reader threads) before closing handles.
        self.addCleanup(reap_or_kill, driver)
        self.addCleanup(cell_group.terminate, driver, 0.2)
        return driver

    @unittest.skipUnless(os.name == "posix", "driver stack diagnostics require SIGUSR1")
    def test_gh1002_build_driver_timeout_fails_loudly_and_cleans_up(self):
        builder = (
            "import subprocess, sys, time\n"
            "kid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'],\n"
            "  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            + publish_pid("sys.argv[1]", "kid.pid")
            + "time.sleep(300)\n"
        )
        published = "builder-stuck.pid"
        pidfile = self.dir / published
        kill_the_group_on_cleanup(self, pidfile)
        driver = self.gh1002_build_driver(builder, published, bare=True)
        self.wait_file(pidfile, proc=driver)
        sleeper = int(pidfile.read_text())
        # Withhold cancellation: a stuck build driver must still fail within the cap with its
        # SIGUSR1 stack, and cleanup must reap the driver without blocking on the bare builder's
        # inherited pipes.
        with self.assertRaises(AssertionError) as failure:
            self.communicate_with_load_cap(
                driver, sleeper, label="gh1002 stuck build driver", timeout=0.1
            )
        message = str(failure.exception)
        self.assertIn("gh1002 stuck build driver exceeded 0.1s", message)
        self.assertIn("descendant_alive=True", message)
        self.assertIn("driver stderr (SIGUSR1 stack):", message)
        self.assertIn("subprocess", message)
        self.assertIn("in run", message)

    @unittest.skipUnless(os.name == "posix", "driver signal fixtures require POSIX")
    def test_gh1002_build_cancellation_collects_the_builders_descendants(self):
        # The builder forks a SIGTERM-ignoring sleeper, as Dune forks compilers, and waits on it.
        builder = (
            "import subprocess, sys, time\n"
            "kid = subprocess.Popen([sys.executable, '-c', "
            "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "time.sleep(300)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            + publish_pid("sys.argv[1]", "kid.pid")
            + "time.sleep(300)\n"
        )
        # SIGHUP is the hangup of the terminal or ssh session the driver runs in: with the build in
        # a session of its own, the driver is the only one to receive it.
        for bare in (True, False):
            for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                with self.subTest(bare=bare, signal=signum):
                    published = f"builder-{'bare' if bare else 'managed'}-{signum}.pid"
                    pidfile = self.dir / published
                    kill_the_group_on_cleanup(self, pidfile)
                    driver = self.gh1002_build_driver(
                        builder, published, timeout=300, bare=bare
                    )
                    self.wait_file(pidfile)
                    sleeper = int(pidfile.read_text())
                    driver.send_signal(signum)
                    out, err = self.communicate_with_load_cap(
                        driver,
                        sleeper,
                        label=f"gh1002 build driver (bare={bare}, signal={signum})",
                        base_s=10.0,
                    )
                    self.assertNotEqual(driver.returncode, 0, (out, err))
                    self.assertNotIn("built", out)
                    if signum == signal.SIGINT:
                        self.assertIn("KeyboardInterrupt", err)
                    else:
                        self.assertIn(f"gh1002_cells: terminated by signal {signum}", err)
                    if bare:
                        # The control: the old path killed the builder and left its descendant.
                        self.assertTrue(self.alive(sleeper), "the bare build leaked nothing")
                    else:
                        self.assertTrue(self.wait_gone(sleeper), "sleeper outlived cancellation")

    def test_gh1002_build_timeout_collects_the_builders_descendants(self):
        pidfile = self.dir / "builder-timeout.pid"
        kill_the_group_on_cleanup(self, pidfile)
        driver = self.gh1002_build_driver(
            "import subprocess, sys, time\n"
            "kid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'],\n"
            "  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            + publish_pid("sys.argv[1]", "kid.pid")
            + "time.sleep(300)\n",
            pidfile.name,
            timeout=2,
        )
        self.wait_file(pidfile)
        sleeper = int(pidfile.read_text())
        out, err = self.communicate_with_load_cap(
            driver, sleeper, label="gh1002 build timeout driver", base_s=20.0
        )
        self.assertEqual(driver.returncode, 1, (out, err))
        self.assertNotIn("built", out)
        self.assertIn("failed (status timeout)", err)
        self.assertTrue(self.wait_gone(sleeper), "sleeper outlived the build's deadline")

    def test_gh1002_completed_build_collects_its_descendant(self):
        pidfile = self.dir / "builder-done.pid"
        kill_the_group_on_cleanup(self, pidfile)
        driver = self.gh1002_build_driver(
            "import subprocess, sys\n"
            "kid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'],\n"
            "  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
            + publish_pid("sys.argv[1]", "kid.pid"),
            pidfile.name,
        )
        out, err = self.communicate_with_load_cap(
            driver, None, label="gh1002 completed-build driver", base_s=20.0
        )
        self.assertEqual(driver.returncode, 0, err)
        self.assertEqual(out.strip(), "built")
        # Published relative to the builder's working directory: the build ran from ROOT.
        sleeper = int(pidfile.read_text())
        self.assertTrue(self.wait_gone(sleeper), "descendant outlived the completed build")

    def test_gh1002_build_refuses_an_unproven_cleanup(self):
        group = unittest.mock.Mock()
        group.wait.return_value = 0
        group.pid = 123
        for observation, reaped in ((cell_group.UNKNOWN, True), (cell_group.GONE, False)):
            with self.subTest(observation=observation, reaped=reaped):
                result = cell_group.Termination(None, None, observation, reaped)
                with unittest.mock.patch.object(cell_group, "spawn", return_value=group) as spawn, \
                     unittest.mock.patch.object(cell_group, "terminate", return_value=result):
                    # CleanupFailed, not the build-failure exit: a build that SUCCEEDED beside a
                    # survivor is no more fit to measure under.
                    with self.assertRaisesRegex(cell_group.CleanupFailed, "not proven gone"):
                        gh1002_cells.build_bench_gpt()
                spawn.assert_called_once_with(gh1002_cells.BUILD_ARGV, cwd=gh1002_cells.ROOT)
                group.wait.assert_called_with(timeout=gh1002_cells.BUILD_TIMEOUT_S)

    def test_sweep_drivers_have_no_unmanaged_spawn_site(self):
        # Two-sided: the scan flags the preflight build exactly as gh1002_cells.py spelled it before
        # gh-ocannl-1200, and passes its read-only probes, so it can neither miss a direct build
        # nor pass gh1002_cells.py by flagging nothing there.
        self.assertEqual(
            unmanaged_spawn_sites(
                'subprocess.run(["dune", "build", "x.exe"], cwd=ROOT)\n'
                'subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT)\n'
                'subprocess.run(["ps", "-Ao", "pcpu,pid,comm", "-r"])\n'
                "subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'])\n"
            ),
            ["1 subprocess.run"],
        )
        drivers = sweep_drivers(HERE)
        # The population is derived (gh-ocannl-1234); these are the drivers it must reach, the
        # orchestrate-only one included, so a derivation that found nothing cannot pass.
        for name in ("orchestrate.py", "gh675_cells.py", "gh998_cells.py", "gh1002_cells.py",
                     "gh1181_cells.py"):
            self.assertIn(HERE / name, drivers)
        offenders = [
            f"{path.name}:{site}"
            for path in drivers
            for site in unmanaged_spawn_sites(path.read_text(), str(path))
        ]
        self.assertEqual(offenders, [], "unmanaged benchmark child sites: " + ", ".join(offenders))

    def test_a_new_driver_is_scanned_without_editing_the_test(self):
        # A driver that imports cell_group directly, one that reaches it through another script,
        # and a script that reaches neither: only the first two are drivers.
        sources = {
            "cell_group.py": "import os\n",
            "fresh_cells.py": "import subprocess\nimport cell_group\n",
            "via_fresh.py": "def main():\n    import fresh_cells\n",
            "helper.py": "import json\n",
            "test_fresh.py": "import cell_group\n",
        }
        for name, text in sources.items():
            (self.dir / name).write_text(text)
        self.assertEqual(
            [path.name for path in sweep_drivers(self.dir)], ["fresh_cells.py", "via_fresh.py"]
        )

    def test_a_published_pid_file_never_exists_without_its_pid(self):
        # The property the pollers rely on, observed at the one moment it could fail: when the
        # final name appears (the rename), it must not have existed before, and what lands there
        # must already be the whole pid.
        pidfile = self.dir / "published.pid"
        seen = []
        real_replace = os.replace

        def observing_replace(src, dst):
            seen.append((Path(dst).exists(), Path(src).read_text()))
            return real_replace(src, dst)

        with unittest.mock.patch.object(os, "replace", observing_replace):
            exec(publish_pid("path", "4242"), {"path": str(pidfile)})

        self.assertEqual(seen, [(False, "4242")])
        self.assertEqual(pidfile.read_text(), "4242")
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["published.pid"])

    def test_every_published_pid_goes_through_publish_pid(self):
        # Fixtures here are written by copying a neighbour, so one truncating pid write left in
        # any test source is how the empty-read flake comes back (gh-ocannl-1041).
        truncating = re.compile(r"open\([^()\n]*,\s*\\*'w\\*'\)\.write\(str\(")
        # Two-sided, so the scan cannot pass by matching nothing: it catches both spellings it
        # replaced -- plain, and escaped inside a driver's nested source -- and not the helper.
        # (Each is split across two literals so that this file does not match itself.)
        for old in (
            "open(sys.argv[1], 'w')" ".write(str(kid.pid))",
            "open(sys.argv[1], \\'w\\')" ".write(str(os.getpid()))",
        ):
            self.assertRegex(old, truncating)
        self.assertNotRegex(publish_pid("sys.argv[1]", "kid.pid"), truncating)

        sources = sorted([*HERE.glob("test*.py"), *HERE.glob("test/test*.py")])
        self.assertIn(HERE / "test_orchestrate.py", sources)
        self.assertIn(HERE / "test" / "test_cell_group.py", sources)
        offenders = [
            f"{path.relative_to(HERE)}:{lineno}"
            for path in sources
            for lineno, line in enumerate(path.read_text().splitlines(), 1)
            if truncating.search(line)
        ]
        self.assertEqual(offenders, [], "pid files written in place, not via publish_pid")

    def test_capped_evidence_scan_controls(self):
        fixture = """class FreshTest:
    def test_fresh(self):
        cell = publish_pid("path", "pid")
        result = self.run_cell(cell, timeout=0.5)
        self.assertEqual(result["checkpoint"], expected)
"""
        self.assertEqual(ungated_evidence_fixtures(fixture), ["FreshTest.test_fresh:2"])
        for cap in ("timeout=2", "timeout=9.9"):
            self.assertTrue(ungated_evidence_fixtures(fixture.replace("timeout=0.5", cap)))
        for cap in ("timeout=10", "timeout=60"):
            self.assertEqual(ungated_evidence_fixtures(fixture.replace("timeout=0.5", cap)), [])
        fixed = fixture.replace("        result =", "        with cap_counted_from(pidfile):\n            result =")
        self.assertEqual(ungated_evidence_fixtures(fixed), [])
        self.assertTrue(ungated_evidence_fixtures(fixed.replace("(pidfile)", "(None)")))
        self.assertEqual(ungated_evidence_fixtures(fixed.replace(
            "(pidfile)", "(published=pidfile)")), [])
        self.assertTrue(ungated_evidence_fixtures(fixed.replace(
            "(pidfile)", "(published=None)")))
        self.assertTrue(ungated_evidence_fixtures("\n".join(
            line[4:] for line in fixture.splitlines()[1:])))
        embedded = fixture.replace("result = self.run_cell(cell, timeout=0.5)",
                                   'driver = "run(cell, timeout=0.5)"')
        self.assertTrue(ungated_evidence_fixtures(embedded))
        self.assertEqual(ungated_evidence_fixtures(embedded.replace(
            '"run(cell, timeout=0.5)"',
            '"with cap_counted_from(pidfile): run(cell, timeout=0.5)"')), [])
        alarm = fixture.replace("result = self.run_cell(cell, timeout=0.5)",
                                "signal.setitimer(signal.ITIMER_REAL, 0.5)\n        result = run(cell)")
        self.assertTrue(ungated_evidence_fixtures(alarm))
        self.assertTrue(ungated_evidence_fixtures(alarm.replace(
            "setitimer(signal.ITIMER_REAL, 0.5)", "alarm(1)")))
        self.assertTrue(ungated_evidence_fixtures(embedded.replace(
            "run(cell, timeout=0.5)", "signal.alarm(1); run(cell)")))
        self.assertEqual(ungated_evidence_fixtures(alarm.replace(
            "        signal.setitimer(signal.ITIMER_REAL, 0.5)",
            "        interrupt_once_published(self, pidfile)")), [])
        patched = fixture.replace("result = self.run_cell(cell, timeout=0.5)",
                                  'mock.patch.object(driver, "CELL_TIMEOUT_S", 1)')
        self.assertTrue(ungated_evidence_fixtures(patched))
        wrapper = """
    def run_cell(self, cell, timeout, started=None):
        with cap_counted_from(started):
            return run(cell, timeout=timeout)
"""
        self.assertTrue(ungated_evidence_fixtures(fixture + wrapper))
        for helper in ("cap_counted_from(published=started)",
                       "interrupt_once_published(case=self, published=started)"):
            keyword_wrapper = wrapper.replace("cap_counted_from(started)", helper)
            self.assertEqual(ungated_evidence_fixtures(fixture.replace(
                "timeout=0.5", "timeout=0.5, started=pidfile") + keyword_wrapper), [])
            self.assertTrue(ungated_evidence_fixtures(fixture.replace(
                "timeout=0.5", "timeout=0.5, started=None") + keyword_wrapper))
        self.assertEqual(ungated_evidence_fixtures(fixture.replace(
            "timeout=0.5", "timeout=0.5, started=pidfile") + wrapper), [])
        self.assertEqual(ungated_evidence_fixtures(fixture.replace(
            '        self.assertEqual(result["checkpoint"], expected)\n', "")), [])

    def test_every_capped_evidence_fixture_waits_for_publication(self):
        sources = sorted([*HERE.glob("test*.py"), *HERE.glob("test/test*.py")])
        self.assertIn(HERE / "test_orchestrate.py", sources)
        self.assertIn(HERE / "test" / "test_cell_group.py", sources)
        # Removing the gates from the actual corpus must expose fixtures too, so this census
        # cannot pass because its predicates stopped reaching the current fixture dialect.
        in_scope, mutant_hits, offenders = set(), set(), []
        for path in sources:
            text = path.read_text()
            sites, ungated = evidence_fixture_sites(text, str(path))
            in_scope.update((str(path.relative_to(HERE)), site) for site in sites)
            mutant = text.replace("cap_counted_from", "ungated_cap").replace(
                "interrupt_once_published", "setitimer")
            mutant_hits.update((str(path.relative_to(HERE)), site)
                               for site in ungated_evidence_fixtures(mutant, str(path)))
            offenders.extend(f"{path.relative_to(HERE)}:{site}" for site in ungated)
        self.assertTrue(in_scope, "the corpus must contain capped evidence fixtures")
        self.assertEqual(mutant_hits, in_scope, "removing gates must expose every in-scope fixture")
        self.assertEqual(offenders, [], "capped evidence fixtures need cap_counted_from / "
                         "interrupt_once_published (or a forwarding wrapper)")

    def test_every_sleeping_fixture_is_killed_on_cleanup(self):
        # Fixtures here are written by copying a neighbour, and one that parks a sleeper with no
        # kill on cleanup passes every green run: the leak shows only when an assertion fails
        # (gh-ocannl-1054, gh-ocannl-1089). The census is keyed on the SLEEP, not on a published
        # pid: a fixture that never publishes is exactly the one a pid-keyed census cannot see,
        # and nine of them did not (gh-ocannl-1105). A sleeper is a string literal -- the source
        # of a child -- sleeping a second or more; the test process's own polling sleeps are
        # calls, not literals, and a docstring describes rather than spawns.
        sleep = re.compile(r"sleep\(\s*(\d+(?:\.\d*)?)\s*\)")

        def parks(literal):
            return any(float(seconds) >= 1 for seconds in sleep.findall(literal))

        # Two-sided on the predicate, with the needles built at run time so that this test's own
        # literals are not sleepers: the fixtures' spelling matches, a short child sleep does not.
        self.assertTrue(parks("import time; time.sleep(" + "300)"))
        self.assertTrue(parks("'import time; time.sleep(" + "300)'])\n"))
        self.assertFalse(parks("time.sleep(" + "0.2)\n"))
        # (Split so that this test's own source matches neither.)
        publishes, registers = "publish" "_pid(", "kill_the_group" "_on_cleanup(self, pidfile)"
        sources = sorted([*HERE.glob("test*.py"), *HERE.glob("test/test*.py")])
        sleepers, offenders = set(), set()
        for path in sources:
            text = path.read_text()
            tree = ast.parse(text, filename=str(path))
            docstrings = {
                id(node.body[0].value)
                for node in ast.walk(tree)
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
                and node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
            }
            fixture_of = {
                id(node): method
                for case in ast.walk(tree)
                if isinstance(case, ast.ClassDef)
                for method in case.body
                if isinstance(method, ast.FunctionDef) and method.name.startswith("test")
                for node in ast.walk(method)
            }
            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in docstrings
                    and parks(node.value)
                ):
                    continue
                method = fixture_of.get(id(node))
                where = f"{path.relative_to(HERE)}:{node.lineno}"
                if method is None:
                    # A sleeper built in a helper or at module level: no fixture's source can be
                    # read for its cleanup, so it is reported rather than trusted.
                    offenders.add(f"{where} (outside a test method)")
                    continue
                sleepers.add(method.name)
                source = ast.get_source_segment(text, method)
                if publishes not in source or registers not in source:
                    offenders.add(f"{path.relative_to(HERE)}:{method.lineno} {method.name}")
        # Two-sided: the census reaches fixtures in both files -- ones that always published, the
        # ones gh-ocannl-1105 found publishing nothing, and the one whose pid is taken at `Popen`
        # -- so it cannot pass by finding no sleeper at all.
        for found in (
            "test_a_sigterm_to_the_sweep_takes_the_running_cell_with_it",
            "test_a_sleep_chain_is_killed_and_reaped_as_one_group",
            "test_a_cell_over_the_cap_is_a_runner_failure_naming_the_cap",
            "test_a_killed_cell_leaves_a_log_of_what_it_printed",
            "test_a_cancellation_inside_the_spawn_window_still_kills_the_cell",
            "test_the_gh675_spawn_window_defers_cancellation_until_cleanup_is_owned",
        ):
            self.assertIn(found, sleepers)
        self.assertEqual(
            sorted(offenders), [], "sleeping fixtures that publish no pid or kill none on cleanup"
        )

    def test_a_failed_windows_job_assignment_kills_the_unassigned_child_too(self):
        job = unittest.mock.Mock()
        child = unittest.mock.Mock()

        cell_group._cleanup_failed_windows_spawn(job, child)

        job.terminate.assert_called_once_with()
        job.close.assert_called_once_with()
        child.kill.assert_called_once_with()
        child.wait.assert_called_once_with(timeout=1)

    @unittest.skipUnless(os.name == "posix", "SIGHUP is POSIX-only")
    def test_a_nohup_driver_keeps_ignoring_hangups(self):
        # A driver started under `nohup` asked to outlive the hangup: `install` must not turn the
        # ignored SIGHUP back into a termination. Two-sided: a default SIGHUP is taken over.
        self.addCleanup(signal.signal, signal.SIGHUP, signal.getsignal(signal.SIGHUP))
        for sig in (signal.SIGTERM, signal.SIGINT):
            self.addCleanup(signal.signal, sig, signal.getsignal(sig))
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        cell_group.CancellationDeferral("nohup driver").install()
        self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        cell_group.CancellationDeferral("terminal driver").install()
        self.assertTrue(callable(signal.getsignal(signal.SIGHUP)))

    def test_a_held_signal_does_not_replace_a_cleanup_failure(self):
        cancellation = cell_group.CancellationDeferral("test driver")

        with self.assertRaises(cell_group.CleanupFailed) as raised:
            with cancellation.deferring():
                cancellation.held_signal = signal.SIGTERM
                raise cell_group.CleanupFailed("SURVIVORS still hold the device")

        self.assertIn("SURVIVORS", str(raised.exception))
        self.assertNotIn("cleaned first", str(raised.exception))
        self.assertIsNone(cancellation.held_signal)

    @unittest.skipUnless(os.name == "posix", "spawn-window signal fixture uses POSIX delivery")
    def test_the_gh675_spawn_window_defers_cancellation_until_cleanup_is_owned(self):
        # gh675's passes run through orchestrate's cell runner (gh-ocannl-1234), so its spawn
        # window is orchestrate's: a cancellation landing between the spawn and its cleanup owner
        # is held, and the cell is collected before it is delivered.
        import orchestrate

        spawned = []
        real_popen = cell_group.subprocess.Popen
        cancellation = orchestrate._cancellation
        cancellation.depth = 0
        cancellation.held_signal = None
        previous_term = signal.getsignal(signal.SIGTERM)
        previous_int = signal.getsignal(signal.SIGINT)
        self.addCleanup(signal.signal, signal.SIGTERM, previous_term)
        self.addCleanup(signal.signal, signal.SIGINT, previous_int)
        if hasattr(signal, "SIGHUP"):
            self.addCleanup(signal.signal, signal.SIGHUP, signal.getsignal(signal.SIGHUP))
        self.addCleanup(setattr, cancellation, "depth", 0)
        self.addCleanup(setattr, cancellation, "held_signal", None)
        # The child sleeps 300 s in a session of its own; when the cancellation this test pins
        # fails to collect it, nothing else will (gh-ocannl-1089). The pid taken at `Popen` covers
        # a child killed before it ran a line; the published one, one the census can see.
        self.addCleanup(lambda: [kill_the_group(pid) for pid in spawned])
        pidfile = self.dir / "spawn-window.pid"
        kill_the_group_on_cleanup(self, pidfile)
        orchestrate.install_termination_handler()

        def popen_then_cancel(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            spawned.append(proc.pid)
            os.kill(os.getpid(), signal.SIGTERM)
            return proc

        with unittest.mock.patch.object(
            cell_group.subprocess, "Popen", side_effect=popen_then_cancel
        ), unittest.mock.patch.object(gh675_cells, "gate", return_value=True), \
                unittest.mock.patch.object(gh675_cells, "TASKSET", []), \
                unittest.mock.patch.object(orchestrate, "CELL_KILL_GRACE_S", 0.5), \
                contextlib.redirect_stdout(open(os.devnull, "w")) as quiet:
            self.addCleanup(quiet.close)
            with self.assertRaises(SystemExit):
                gh675_cells.run(
                    "cancelled pass",
                    self.python(
                        "import sys, time\n"
                        + publish_pid("sys.argv[1]", "os.getpid()")
                        + "time.sleep(300)\n",
                        pidfile,
                    ),
                    timeout=60,
                )

        self.assertEqual(len(spawned), 1)
        self.assertTrue(self.wait_gone(spawned[0]), "the spawn-window child outlived cancellation")


if __name__ == "__main__":
    unittest.main()
