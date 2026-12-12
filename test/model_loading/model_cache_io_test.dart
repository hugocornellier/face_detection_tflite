@TestOn('vm')
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_cache_io.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_loading_core.dart';

import 'test_manifest.dart';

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
    await cache.clear(['a.tflite']);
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

  test('clear removes only the named files and their .part files', () async {
    await cache.write('a.tflite', Uint8List.fromList([1]));
    await cache.write('b.tflite', Uint8List.fromList([2]));
    final nested = '${directory.path}${Platform.pathSeparator}nested';
    void put(String name) =>
        File('$nested${Platform.pathSeparator}$name').writeAsBytesSync([0]);
    put('a.tflite.4242.9f3a.part'); // a crashed write of a.tflite
    put('b.tflite.1.2.part'); // b.tflite is not cleared
    put('notes.txt');
    put('a.tflite.bak');
    put('a.tflite.x.part');
    put('xa.tflite');
    Directory('$nested${Platform.pathSeparator}keep').createSync();
    await cache.clear(['a.tflite']);
    expect(names(), [
      'a.tflite.bak',
      'a.tflite.x.part',
      'b.tflite',
      'b.tflite.1.2.part',
      'keep',
      'notes.txt',
      'xa.tflite',
    ]);
    expect(await cache.read('a.tflite'), isNull);
    expect(await cache.read('b.tflite'), [2]);
  });

  group('clearCache in a folder passed as cacheDirectory', () {
    setUpAll(() {
      ModelProvider.debugRetryDelay = const Duration(milliseconds: 1);
    });

    late int requests;
    ModelFetcher serving() => FakeFetcher((uri) async {
      requests++;
      final bytes = testFiles[uri.pathSegments.last];
      return bytes == null
          ? fakeResponse(const [], 404)
          : fakeResponse(bytes, 200);
    });

    setUp(() => requests = 0);

    String inFolder(String name) =>
        '${directory.path}${Platform.pathSeparator}$name';

    test('keeps every file of the app in that folder', () async {
      // The app passed one of its own folders, as is (no sub-folder).
      File(inFolder('notes.txt')).writeAsStringSync('the app own file');
      File(inFolder('photo.jpg')).writeAsBytesSync([1, 2, 3]);
      File(inFolder('a.tflite.bak')).writeAsBytesSync([4]);
      Directory(inFolder('drafts')).createSync();
      File(
        '${inFolder('drafts')}${Platform.pathSeparator}a.tflite',
      ).writeAsBytesSync([5]);
      final models = TestModels.download(
        cacheDirectory: directory.path,
        fetcher: serving(),
      );
      await models.download(['a.tflite', 'b.tflite']);
      File(inFolder('b.tflite.77.ff.part')).writeAsBytesSync([0]);
      expect(requests, 2);

      await models.clearCache();
      expect(await models.missing(['a.tflite', 'b.tflite']), [
        'a.tflite',
        'b.tflite',
      ]);
      expect(
        File(inFolder('notes.txt')).readAsStringSync(),
        'the app own file',
      );
      expect(File(inFolder('photo.jpg')).readAsBytesSync(), [1, 2, 3]);
      expect(File(inFolder('a.tflite.bak')).existsSync(), isTrue);
      expect(
        File(
          '${inFolder('drafts')}${Platform.pathSeparator}a.tflite',
        ).readAsBytesSync(),
        [5],
      );
      expect(File(inFolder('b.tflite.77.ff.part')).existsSync(), isFalse);

      // Downloads still work after clearCache.
      expect(await models.load('a.tflite'), testFiles['a.tflite']);
      expect(requests, 3);
      expect(await models.isAvailable('a.tflite'), isTrue);
    });

    test('keeps the files of another package in a shared folder', () async {
      final mine = TestModels.download(
        cacheDirectory: directory.path,
        fetcher: serving(),
      );
      await mine.download(['a.tflite', 'other.tflite']);
      await mine.clearCache();
      expect(File(inFolder('a.tflite')).existsSync(), isFalse);
      expect(File(inFolder('other.tflite')).existsSync(), isTrue);
      final owner = OtherModels.download(
        cacheDirectory: directory.path,
        fetcher: FakeFetcher((uri) async => fail('Unexpected request $uri')),
      );
      expect(await owner.load('other.tflite'), testFiles['other.tflite']);
      await mine.download(['a.tflite']);
      await owner.clearCache();
      expect(File(inFolder('other.tflite')).existsSync(), isFalse);
      expect(File(inFolder('a.tflite')).existsSync(), isTrue);
    });
  });

  test('delete removes one file', () async {
    await cache.write('a.tflite', Uint8List.fromList([1]));
    await cache.write('b.tflite', Uint8List.fromList([2]));
    await cache.delete('a.tflite');
    expect(names(), ['b.tflite']);
  });
}
