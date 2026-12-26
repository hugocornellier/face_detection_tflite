// The Invoker is the only place that knows how a plain test() ended.
// flutter_test pins test_api to one exact version.
// ignore_for_file: depend_on_referenced_packages, implementation_imports

import 'package:integration_test/common.dart';
import 'package:integration_test/integration_test.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:test_api/src/backend/group.dart';
import 'package:test_api/src/backend/invoker.dart';
import 'package:test_api/src/backend/live_test.dart';

/// Makes `flutter drive` see the result of every test in this app.
///
/// The integration test binding only records what `testWidgets` reports. With
/// plain `test()`, or when a setUp, a setUpAll or a timeout fails, it records
/// nothing and `flutter drive` says "All tests passed." and exits 0.
///
/// Call this first in `main`, before any test, setUp or tearDown is declared:
/// tear-downs run in reverse, so its own run last and see the final result.
/// It hands every failure to the binding, counts a declared test that never
/// finished (its setUpAll failed, say) as a failure, and sends the counts and
/// errors to test_driver/integration_test.dart, which prints them.
///
/// A failing tearDownAll inside a group is the one thing it cannot see.
void reportTestsToDriver() {
  final binding = IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  final finished = <LiveTest>[];

  tearDown(() => finished.add(Invoker.current!.liveTest));

  // Declared after the binding's own tearDownAll, so it runs before that one
  // tells the driver whether all tests passed.
  tearDownAll(() {
    final self = Invoker.current!.liveTest;
    final declared = <String>[];
    final skipped = <String>[];
    void collect(Group group, bool skip) {
      for (final entry in group.entries) {
        final skipEntry = skip || entry.metadata.skip;
        if (entry is Group) {
          collect(entry, skipEntry);
        } else {
          (skipEntry ? skipped : declared).add(entry.name);
        }
      }
    }

    collect(self.groups.first, false);

    final failed = <String, String>{
      for (final test in [...finished, self])
        if (!test.state.result.isPassing)
          test.test.name: test.errors
              .map((e) => '${e.error}\n${e.stackTrace}')
              .join('\n'),
    };
    final names = {for (final test in finished) test.test.name};
    for (final name in declared) {
      if (!names.contains(name)) failed[name] = 'The test did not run.';
    }
    if (declared.isEmpty) failed['(no tests)'] = 'No test was declared.';

    failed.forEach((name, error) {
      binding.results[name] = Failure(name, error);
    });
    binding.reportData = {
      'passed': [
        for (final name in declared)
          if (!failed.containsKey(name)) name,
      ],
      'failed': failed,
      'skipped': skipped,
    };
  });
}
