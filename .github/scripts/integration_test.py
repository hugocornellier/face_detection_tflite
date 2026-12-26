#!/usr/bin/env python3
"""Runs `flutter test` on a device and fails unless every declared test passed.

    python3 ../.github/scripts/integration_test.py integration_test/ -d emulator-5554

Used by every integration job (macOS, iOS, Linux, Windows, Android). Run it
from the app's directory; the arguments go to `flutter test` unchanged, except
for a leading `--limit=SECONDS`, which stops a run that takes longer.

When the app dies in the middle of a run (a crash, an abort in native code, the
system killing it), package:test marks every test that had not finished as
complete. The log then shows a check mark for tests that never ran and ends in
"N tests passed." with no failure. Only the exit code of `flutter test`, which
is 1, and the JSON report tell the truth. So the log is never searched here: a
run is good only when `flutter test` exits 0 and the report says that every
test the app declared has finished and none failed.

One thing is tolerated: a `flutter test` that does not exit by itself after it
has reported that the whole run succeeded. It is stopped after a minute and
the complete report decides.

Exits 0 when every declared test passed (or is marked as skipped), 1 when a
test failed, and 2 when the run did not get that far: the app did not build or
start, it stopped before its tests had finished, or the limit was reached. A
job that tries again may do so on 2; it is a failure all the same.

A test that fails gets no new attempt in a job: the same command then exits 1
every time, without a run, so a test that fails now and then cannot turn green.
An app that stops in the middle of its tests gets one new attempt, not more:
the second time the same command does that, this exits 1, and so does every
later attempt. $RUNNER_TEMP/integration_test_stops.json holds what happened; a
job that repeats a run on purpose deletes it before each.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

EXIT_GRACE = 60  # seconds `flutter test` has to exit after its report is complete
NOT_A_TEST = re.compile(r'^loading |\((setUpAll|tearDownAll)\)$')


class Report:
    """What a `flutter test` JSON report says."""

    def __init__(self, path):
        self.declared = 0
        self.finished = 0
        self.complete = False  # the run reached its end
        self.success = False  # and flutter calls it a success
        self.passed, self.failed, self.skipped, self.cut_off = [], [], [], []
        self.not_loaded = []
        tests, files, errors = {}, {}, set()
        try:
            with open(path, encoding='utf-8', errors='replace') as lines:
                events = [json.loads(line) for line in lines if line.endswith('}\n')]
        except OSError:
            events = []
        for event in events:
            kind = event.get('type')
            if kind == 'suite':
                file = event['suite'].get('path') or ''
                files[event['suite']['id']] = file.replace('\\', '/').split('/')[-1]
            elif kind == 'group' and event['group'].get('parentID') is None:
                # The root group of a file: what the app declared at its start.
                self.declared += event['group']['testCount']
            elif kind == 'testStart':
                tests[event['test']['id']] = event['test']
            elif kind == 'error':
                errors.add(event['testID'])
            elif kind == 'testDone':
                self._done(event, tests[event['testID']], files, event['testID'] in errors)
            elif kind == 'done':
                self.complete = True
                self.success = event.get('success') is True

    def _done(self, event, test, files, has_error):
        name = test['name']
        is_test = not NOT_A_TEST.search(name)
        good = event['result'] == 'success'
        if is_test and (good or has_error):
            self.finished += 1
        name = '%s: %s' % (files.get(test['suiteID'], ''), name)
        if good:
            if is_test:
                (self.skipped if event.get('skipped') else self.passed).append(name)
        elif not has_error:
            # An error result without any error: the end of the app cut it off.
            self.cut_off.append(name)
        elif test['name'].startswith('loading '):
            self.not_loaded.append(name)
        else:
            self.failed.append(name)

    @property
    def good(self):
        return bool(self.success and self.passed and self.finished == self.declared
                    and not (self.failed or self.cut_off or self.not_loaded))


def stop(process):
    if os.name == 'nt':
        # `flutter` is a batch file there: stop what it started, too.
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(process.pid)], stdout=subprocess.DEVNULL)
    else:
        process.terminate()
    try:
        process.wait(30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_flutter(args, path, limit):
    """Runs `flutter test`; returns its exit code, or why it was stopped."""
    command = [shutil.which('flutter') or 'flutter', 'test', *args, '--file-reporter', 'json:' + path]
    process = subprocess.Popen(command)
    start = time.monotonic()
    completed = None
    while True:
        try:
            return process.wait(2)
        except subprocess.TimeoutExpired:
            pass
        now = time.monotonic()
        if completed is None and Report(path).complete:
            completed = now
        if completed is not None and now - completed > EXIT_GRACE:
            stop(process)
            return 'hung'
        if completed is None and limit and now - start > limit:
            stop(process)
            return 'limit'


def print_crash_reports(since):
    """Says why the app died, on macOS: the system writes a report a few seconds later."""
    folder = os.path.expanduser('~/Library/Logs/DiagnosticReports')
    for _ in range(10):
        time.sleep(3)
        paths = [p for p in glob.glob(os.path.join(folder, '*.ips')) if os.path.getmtime(p) >= since]
        if paths:
            break
    else:
        print('No crash report was written: the app exited, or something stopped it.')
        return
    for path in paths[:5]:
        print('CRASH REPORT %s' % os.path.basename(path))
        try:
            with open(path, encoding='utf-8', errors='replace') as file:
                crash = json.loads(file.read().split('\n', 1)[1])
            for key in ('exception', 'termination', 'asi'):
                print('  %s: %s' % (key, json.dumps(crash.get(key))))
            for frame in crash['threads'][crash['faultingThread']]['frames'][:25]:
                image = crash['usedImages'][frame['imageIndex']].get('name', '?')
                print('  %s  %s + %s' % (image, frame.get('symbol', '?'),
                                         frame.get('symbolLocation', frame.get('imageOffset'))))
        except (ValueError, KeyError, IndexError, TypeError) as error:
            print('  not readable: %r' % error)


class Earlier:
    """What happened to one command earlier in this job: tests that failed, apps that stopped too soon."""

    def __init__(self, args):
        folder = os.environ.get('RUNNER_TEMP')
        self.path = folder and os.path.join(folder, 'integration_test_stops.json')
        self.key = ' '.join(args)
        self.all = {}
        if self.path and os.path.exists(self.path):
            with open(self.path, encoding='utf-8') as file:
                self.all = json.load(file)
        seen = self.all.setdefault(self.key, {'failed': [], 'stopped': []})
        self.failed, self.stopped = seen['failed'], seen['stopped']

    def add(self, seen, text):
        seen.append(text)
        if self.path:
            with open(self.path, 'w', encoding='utf-8') as file:
                json.dump(self.all, file)


def main(args):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    limit = 0
    if args and args[0].startswith('--limit='):
        limit = int(args.pop(0).split('=', 1)[1])
    earlier = Earlier(args)
    if earlier.failed:
        print('::error::not run again: a test failed in an earlier attempt (%s)' % earlier.failed[0])
        return 1
    if len(earlier.stopped) > 1:
        print('::error::not run again: the app stopped in the middle of its tests in %d attempts (%s)' % (
            len(earlier.stopped), '; '.join(earlier.stopped)))
        return 1
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, 'report.json')
    start = time.time()
    code = run_flutter(args, path, limit)
    report = Report(path)
    shutil.rmtree(folder, ignore_errors=True)

    for label, names in (('SKIPPED', report.skipped), ('FAILED', report.failed),
                         ('NOT LOADED', report.not_loaded), ('CUT OFF', report.cut_off)):
        for name in names:
            print('%s: %s' % (label, name))
    ended = {'hung': 'did not exit by itself', 'limit': 'was stopped after %d s' % limit}.get(
        code, 'exited %s' % code)
    print('%d tests declared, %d finished: %d passed, %d failed, %d skipped (flutter test %s).' % (
        report.declared, report.finished, len(report.passed), len(report.failed), len(report.skipped), ended))
    missing = report.declared - report.finished
    if missing > 0:
        print('::error::%d of %d tests did not finish. A check mark in the log above does not mean that a test ran.'
              % (missing, report.declared))
    # Cut off without a missing test: it stopped in the last tearDownAll.
    stopped = missing > 0 or bool(report.cut_off)
    if stopped and sys.platform == 'darwin':
        print_crash_reports(start)
    if report.good and code == 'hung':
        print('::warning::flutter test did not exit within %d s of a complete, successful report' % EXIT_GRACE)
        code = 0
    if report.good and code == 0:
        if earlier.stopped:
            print('::warning::passed, but in an earlier attempt the app stopped in the middle of its tests (%s)'
                  % earlier.stopped[0])
        return 0
    if report.failed:
        earlier.add(earlier.failed, report.failed[0])
        return 1
    if stopped:
        earlier.add(earlier.stopped, '%d of %d tests finished, cut off: %s' % (
            report.finished, report.declared, (report.cut_off or ['unknown'])[0]))
        if len(earlier.stopped) > 1:
            print('::error::the app stopped in the middle of its tests in an earlier attempt, too (%s)'
                  % earlier.stopped[0])
            return 1
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
