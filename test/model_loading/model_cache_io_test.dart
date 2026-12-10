@TestOn('vm')
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_cache_io.dart';

/// File-system specifics of the native model cache.
void main() {
  late Directory directory;
  late ModelCache cache;

  setUp(() async {
    directory = await Directory.systemTemp.createTemp('model_cache_io_test_');
    cache = ModelCache(
      packageName: 'model_cache_io_test',
      releaseTag: 'models-test',
      directory: '${directory.path}${Platform.pathSeparator}nested',
    );
  });

  tearDown(() => directory.delete(recursive: true));

  List<String> names() =>
      Directory('${directory.path}${Platform.pathSeparator}nested')
          .listSync()
          .map((e) => e.uri.pathSegments.where((s) => s.isNotEmpty).last)
          .toList()
        ..sort();

  test('a miss returns null and deleting a missing file is fine', () async {
    expect(await cache.read('a.tflite'), isNull);
    await cache.delete('a.tflite');
    await cache.clear();
  });

  test('write creates the directory and leaves no .part file', () async {
    final bytes = Uint8List.fromList([1, 2, 3]);
    await cache.write('a.tflite', bytes);
    expect(await cache.read('a.tflite'), bytes);
    expect(names(), ['a.tflite']);
  });

  test('write replaces an existing file', () async {
    await cache.write('a.tflite', Uint8List.fromList([1]));
    await cache.write('a.tflite', Uint8List.fromList([2, 2]));
    expect(await cache.read('a.tflite'), [2, 2]);
  });

  test('concurrent writes of one file all succeed', () async {
    final bytes = Uint8List.fromList(List.filled(1 << 16, 9));
    await Future.wait([
      for (var i = 0; i < 8; i++) cache.write('a.tflite', bytes),
    ]);
    expect(await cache.read('a.tflite'), bytes);
    expect(names(), ['a.tflite']);
  });

  test('clear deletes files and stale .part files, not folders', () async {
    await cache.write('a.tflite', Uint8List.fromList([1]));
    final nested = '${directory.path}${Platform.pathSeparator}nested';
    File(
      '$nested${Platform.pathSeparator}b.tflite.1.2.part',
    ).writeAsBytesSync([0]);
    Directory('$nested${Platform.pathSeparator}keep').createSync();
    await cache.clear();
    expect(names(), ['keep']);
    expect(await cache.read('a.tflite'), isNull);
  });

  test('delete removes one file', () async {
    await cache.write('a.tflite', Uint8List.fromList([1]));
    await cache.write('b.tflite', Uint8List.fromList([2]));
    await cache.delete('a.tflite');
    expect(names(), ['b.tflite']);
  });
}
