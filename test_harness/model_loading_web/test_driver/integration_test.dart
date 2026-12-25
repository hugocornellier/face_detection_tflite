// integration_test brings flutter_driver along.
// ignore_for_file: depend_on_referenced_packages

import 'dart:io';

import 'package:flutter_driver/flutter_driver.dart';
import 'package:integration_test/common.dart';
import 'package:integration_test/integration_test_driver.dart'
    show writeResponseData;

/// Prints what `reportTestsToDriver` recorded, and fails if it recorded no
/// passed test. The stock `integrationDriver()` prints no test names or counts,
/// and passes an app that reported nothing.
Future<void> main() async {
  final driver = await FlutterDriver.connect();
  final response = Response.fromJson(await driver.requestData(null));
  await driver.close();

  final data = response.data ?? const <String, dynamic>{};
  await writeResponseData(data);

  final passed = (data['passed'] as List?) ?? const [];
  final failed = (data['failed'] as Map?) ?? const {};
  final skipped = (data['skipped'] as List?) ?? const [];
  for (final name in passed) {
    stdout.writeln('PASSED: $name');
  }
  for (final name in skipped) {
    stdout.writeln('SKIPPED: $name');
  }
  for (final MapEntry(key: name, value: error) in failed.entries) {
    stdout.writeln('FAILED: $name\n$error');
  }
  stdout.writeln(
    '${passed.length} tests passed, ${failed.length} failed, '
    '${skipped.length} skipped.',
  );
  await stdout.flush();
  exit(response.allTestsPassed && failed.isEmpty && passed.isNotEmpty ? 0 : 1);
}
