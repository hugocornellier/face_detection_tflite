import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_cache.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_loading_core.dart';

import 'test_cache_directory_web.dart'
    if (dart.library.io) 'test_cache_directory_io.dart';
import 'test_manifest.dart';

/// The four modes of the shared core, its hosts, retries, progress, cache
/// and errors. Identical in every package; runs on the VM and in Chrome.
void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  String? cacheDirectory;
  late List<Uri> requests;

  setUpAll(() {
    ModelProvider.debugRetryDelay = const Duration(milliseconds: 1);
  });

  /// Empties the caches of both test packages (clearCache of one never
  /// touches the other's files).
  Future<void> clearBoth() async {
    await TestModels.download(cacheDirectory: cacheDirectory).clearCache();
    await OtherModels.download(cacheDirectory: cacheDirectory).clearCache();
  }

  setUp(() async {
    requests = [];
    cacheDirectory = await createTestCacheDirectory();
    await clearBoth();
  });

  tearDown(() async {
    await clearBoth();
    await deleteTestCacheDirectory(cacheDirectory);
  });

  /// Serves every test file from any host, unless [status] or [body] says
  /// otherwise for a URL prefix.
  ModelFetcher serving({
    Map<String, int> status = const {},
    Map<String, Uint8List> body = const {},
  }) => FakeFetcher((r) async {
    requests.add(r);
    final url = r.toString();
    for (final MapEntry(key: prefix, value: code) in status.entries) {
      if (url.startsWith(prefix)) return fakeResponse(const [], code);
    }
    for (final MapEntry(key: prefix, value: bytes) in body.entries) {
      if (url.startsWith(prefix)) return fakeResponse(bytes, 200);
    }
    final bytes = testFiles[r.pathSegments.last];
    return bytes == null
        ? fakeResponse(const [], 404)
        : fakeResponse(bytes, 200);
  });

  /// A fetcher that fails the test if it is used.
  ModelFetcher noNetwork() =>
      FakeFetcher((r) async => fail('Unexpected request to $r'));

  TestModels download({
    ModelFetcher? fetcher,
    List<String>? hosts,
    Set<String>? allowedModels,
    Duration timeout = const Duration(seconds: 30),
  }) => TestModels.download(
    fetcher: fetcher ?? serving(),
    hosts: hosts,
    allowedModels: allowedModels,
    cacheDirectory: cacheDirectory,
    timeout: timeout,
  );

  String github(String file) => '${kIsWeb ? rawA : githubA}/$file';
  String hf(String file) => '$hfA/$file';

  Matcher failsWith(ModelErrorReason reason, {String? message}) => throwsA(
    isA<TestModelException>()
        .having((e) => e.reason, 'reason', reason)
        .having(
          (e) => e.message,
          'message',
          message == null ? anything : contains(message),
        ),
  );

  group('bundled', () {
    final bundle = MapAssetBundle({
      'assets/pkg_a/models/a.tflite': testFiles['a.tflite']!,
    });

    test('loads a bundled file and never uses the network', () async {
      final models = TestModels.bundled(bundle: bundle);
      expect(await models.load('a.tflite'), testFiles['a.tflite']);
      expect(models.sourcesFor('a.tflite'), isEmpty);
      expect(await models.isAvailable('a.tflite'), isTrue);
      expect(await models.missing(['a.tflite', 'b.tflite']), ['b.tflite']);
    });

    test(
      'a missing file is notBundled, with the command and pubspec line',
      () async {
        final models = TestModels.bundled(bundle: bundle);
        await expectLater(
          models.load('b.tflite'),
          failsWith(
            ModelErrorReason.notBundled,
            message: 'dart run pkg_a:download_models --models b.tflite',
          ),
        );
        try {
          await models.load('b.tflite');
        } on TestModelException catch (e) {
          expect(e.file, 'b.tflite');
          expect(e.message, contains('    - assets/pkg_a/models/'));
          expect(
            e.message.split('\n').first,
            startsWith('b.tflite: no bundled'),
          );
          expect(e.attempts.single.reason, ModelErrorReason.notBundled);
        }
        await expectLater(
          models.download(['b.tflite']),
          failsWith(ModelErrorReason.notBundled),
        );
      },
    );

    test('a custom directory is used and named in the command', () async {
      final models = TestModels.bundled(
        directory: 'assets/ml/',
        bundle: MapAssetBundle({'assets/ml/b.tflite': testFiles['b.tflite']!}),
      );
      expect(await models.load('b.tflite'), testFiles['b.tflite']);
      await expectLater(
        models.load('a.tflite'),
        failsWith(ModelErrorReason.notBundled, message: '--out assets/ml'),
      );
    });

    test('isAvailable works without an AssetManifest', () async {
      final models = TestModels.bundled(
        bundle: MapAssetBundle({
          'assets/pkg_a/models/a.tflite': testFiles['a.tflite']!,
        }, withManifest: false),
      );
      expect(await models.isAvailable('a.tflite'), isTrue);
      expect(await models.isAvailable('b.tflite'), isFalse);
    });

    test('unknown file names are ArgumentErrors', () async {
      final models = TestModels.bundled(bundle: bundle);
      await expectLater(models.load('nope.tflite'), throwsArgumentError);
      await expectLater(models.missing(['nope.tflite']), throwsArgumentError);
    });
  });

  group('files of another package', () {
    final ownerCopy = testFiles['other.tflite']!;
    // Different bytes, to tell which folder a load used (bundled files are
    // not checked against the SHA-256).
    final fallbackCopy = Uint8List.fromList([9, 9, 9]);

    test('come from the owner folder by default', () async {
      final models = TestModels.bundled(
        bundle: MapAssetBundle({
          'assets/pkg_other/models/other.tflite': ownerCopy,
          'assets/pkg_a/models/other.tflite': fallbackCopy,
        }),
      );
      expect(
        testManifest.bundledDirectoryOf('other.tflite'),
        'assets/pkg_other/models',
      );
      expect(
        testManifest.bundledDirectoryOf('a.tflite'),
        'assets/pkg_a/models',
      );
      expect(testManifest.bundledDirectories, [
        'assets/pkg_a/models',
        'assets/pkg_other/models',
      ]);
      expect(await models.isAvailable('other.tflite'), isTrue);
      expect(await models.load('other.tflite'), ownerCopy);
    });

    test('fall back to the package folder', () async {
      for (final withManifest in [true, false]) {
        final models = TestModels.bundled(
          bundle: MapAssetBundle({
            'assets/pkg_a/models/other.tflite': fallbackCopy,
          }, withManifest: withManifest),
        );
        expect(await models.isAvailable('other.tflite'), isTrue);
        expect(await models.missing(['other.tflite']), isEmpty);
        expect(await models.load('other.tflite'), fallbackCopy);
      }
    });

    test('an explicit directory is the only folder for every file', () async {
      final models = TestModels.bundled(
        directory: 'assets/ml',
        bundle: MapAssetBundle({
          'assets/ml/other.tflite': fallbackCopy,
          'assets/pkg_other/models/a.tflite': testFiles['a.tflite']!,
          'assets/pkg_a/models/a.tflite': testFiles['a.tflite']!,
        }),
      );
      expect(await models.load('other.tflite'), fallbackCopy);
      expect(await models.isAvailable('a.tflite'), isFalse);
      try {
        await models.load('a.tflite');
        fail('expected notBundled');
      } on TestModelException catch (e) {
        expect(e.reason, ModelErrorReason.notBundled);
        expect(
          e.attempts.single.detail,
          'assets/ml/a.tflite is not in the '
          'app bundle.',
        );
        expect(e.message, contains('--out assets/ml`'));
        expect(e.message, contains('    - assets/ml/\n'));
      }
      final empty = TestModels.bundled(
        directory: 'assets/ml',
        bundle: MapAssetBundle({
          'assets/pkg_other/models/other.tflite': ownerCopy,
        }),
      );
      await expectLater(
        empty.load('other.tflite'),
        failsWith(
          ModelErrorReason.notBundled,
          message:
              'other.tflite: no bundled copy (assets/ml/other.tflite is '
              'not an asset of this app).',
        ),
      );
    });

    test('a missing one is notBundled, naming the owner folder', () async {
      final models = TestModels.bundled(bundle: MapAssetBundle({}));
      try {
        await models.load('other.tflite');
        fail('expected notBundled');
      } on TestModelException catch (e) {
        expect(e.reason, ModelErrorReason.notBundled);
        expect(e.file, 'other.tflite');
        expect(
          e.message,
          startsWith(
            'other.tflite: no bundled copy (neither '
            'assets/pkg_other/models/other.tflite nor '
            'assets/pkg_a/models/other.tflite is an asset of this app).\n',
          ),
        );
        // The command writes it to the owner folder: no --out.
        expect(
          e.message,
          contains('`dart run pkg_a:download_models --models other.tflite`'),
        );
        expect(e.message, contains('    - assets/pkg_other/models/\n'));
        expect(e.message, isNot(contains('assets/pkg_a/models/\n')));
        expect(
          e.message,
          endsWith(
            'other.tflite is a file of pkg_other, so assets/pkg_other/models/ '
            'is shared with that package: an app that uses both bundles the '
            'file once.',
          ),
        );
        expect(e.attempts.map((a) => a.detail), [
          'assets/pkg_other/models/other.tflite is not in the app bundle.',
          'assets/pkg_a/models/other.tflite is not in the app bundle.',
        ]);
        expect(e.toString(), contains('no bundled copy'));
      }
    });

    test('an own file names only the package folder', () async {
      final models = TestModels.bundled(bundle: MapAssetBundle({}));
      try {
        await models.load('a.tflite');
        fail('expected notBundled');
      } on TestModelException catch (e) {
        expect(
          e.message,
          startsWith(
            'a.tflite: no bundled copy (assets/pkg_a/models/a.tflite is not '
            'an asset of this app).\n',
          ),
        );
        expect(e.message, isNot(contains('pkg_other')));
        expect(e.message, isNot(contains('shared')));
        expect(e.attempts, hasLength(1));
      }
    });

    test('bundledThenDownload: both folders, then the network', () async {
      final models = TestModels.bundledThenDownload(
        bundle: MapAssetBundle({}),
        fetcher: serving(status: {'https://': 503}),
        cacheDirectory: cacheDirectory,
      );
      await expectLater(
        models.load('other.tflite'),
        failsWith(
          ModelErrorReason.httpError,
          message:
              'other.tflite: no bundled copy; GitHub 3x 503; '
              'Hugging Face 3x 503.',
        ),
      );
      final bundled = TestModels.bundledThenDownload(
        bundle: MapAssetBundle({
          'assets/pkg_other/models/other.tflite': ownerCopy,
        }),
        fetcher: noNetwork(),
        cacheDirectory: cacheDirectory,
      );
      expect(await bundled.load('other.tflite'), ownerCopy);
      final excluded = TestModels.bundledThenDownload(
        bundle: MapAssetBundle({}),
        allowedModels: const {},
        fetcher: noNetwork(),
        cacheDirectory: cacheDirectory,
      );
      try {
        await excluded.load('other.tflite');
        fail('expected notAllowed');
      } on TestModelException catch (e) {
        expect(e.reason, ModelErrorReason.notAllowed);
        expect(e.attempts.map((a) => a.reason), [
          ModelErrorReason.notBundled,
          ModelErrorReason.notBundled,
          ModelErrorReason.notAllowed,
        ]);
      }
    });

    test('share the download cache with their owner package', () async {
      final mine = download();
      expect(await mine.load('other.tflite'), ownerCopy);
      expect(requests, [
        Uri.parse(
          '${kIsWeb ? rawOther : githubOther}/'
          'other.tflite',
        ),
      ]);
      // The owner package's own provider finds the copy without a request,
      // and the other way round.
      final owner = OtherModels.download(
        cacheDirectory: cacheDirectory,
        fetcher: noNetwork(),
      );
      expect(await owner.isAvailable('other.tflite'), isTrue);
      expect(await owner.load('other.tflite'), ownerCopy);
      await owner.remove('other.tflite');
      expect(await mine.isAvailable('other.tflite'), isFalse);
      final ownerOnline = OtherModels.download(
        cacheDirectory: cacheDirectory,
        fetcher: serving(),
      );
      expect(await ownerOnline.load('other.tflite'), ownerCopy);
      final mineOffline = download(fetcher: noNetwork());
      expect(await mineOffline.load('other.tflite'), ownerCopy);
      expect(requests, hasLength(2));
      await ownerOnline.clearCache();
    });
  });

  group('download', () {
    test('downloads from the first host, verifies and caches', () async {
      final models = download();
      expect(await models.load('a.tflite'), testFiles['a.tflite']);
      expect(requests, [Uri.parse(github('a.tflite'))]);
      final offline = download(fetcher: noNetwork());
      expect(await offline.isAvailable('a.tflite'), isTrue);
      expect(await offline.missing(['a.tflite', 'b.tflite']), ['b.tflite']);
      expect(await offline.load('a.tflite'), testFiles['a.tflite']);
    });

    test('default hosts per platform', () {
      final models = download();
      expect(models.sourcesFor('a.tflite').map((s) => '${s.uri}'), [
        github('a.tflite'),
        hf('a.tflite'),
      ]);
      expect(models.sourcesFor('gh_only.tflite').map((s) => '${s.uri}'), [
        github('gh_only.tflite'),
      ]);
      expect(testManifest.defaultHosts(web: false), [githubA, hfA]);
      expect(testManifest.defaultHosts(web: true), [rawA, hfA]);
    });

    test('progress: overall totals, monotonic, ends at 1.0', () async {
      final events = <ModelDownloadProgress>[];
      final models = download();
      await models.download(['a.tflite', 'b.tflite'], onProgress: events.add);
      final total =
          testFiles['a.tflite']!.length + testFiles['b.tflite']!.length;
      expect(events, isNotEmpty);
      expect(events.every((e) => e.totalBytes == total), isTrue);
      expect(events.every((e) => e.fileCount == 2), isTrue);
      for (var i = 1; i < events.length; i++) {
        expect(events[i].bytes, greaterThanOrEqualTo(events[i - 1].bytes));
      }
      expect(events.last.fraction, 1.0);
      expect(events.last.fileIndex, 1);
      expect(await models.missing(['a.tflite', 'b.tflite']), isEmpty);

      final again = <ModelDownloadProgress>[];
      await download(
        fetcher: noNetwork(),
      ).download(['a.tflite'], onProgress: again.add);
      expect(again.single.fraction, 1.0);
      expect(again.single.fileCount, 0);
    });

    test('a 503 is retried, then the next host serves the file', () async {
      final models = download(
        fetcher: serving(status: {githubA: 503, rawA: 503}),
      );
      expect(await models.load('b.tflite'), testFiles['b.tflite']);
      expect(requests.map((u) => '$u'), [
        github('b.tflite'),
        github('b.tflite'),
        github('b.tflite'),
        hf('b.tflite'),
      ]);
    });

    for (final code in [403, 404]) {
      test('a $code moves to the next host at once', () async {
        final models = download(
          fetcher: serving(status: {githubA: code, rawA: code}),
        );
        expect(await models.load('a.tflite'), testFiles['a.tflite']);
        expect(requests.map((u) => '$u'), [github('a.tflite'), hf('a.tflite')]);
      });
    }

    test(
      'wrong bytes everywhere: checksumMismatch after 3 tries per host',
      () async {
        final wrong = Uint8List.fromList(List.filled(4096, 1));
        final models = download(
          fetcher: serving(body: {githubA: wrong, rawA: wrong, hfA: wrong}),
        );
        await expectLater(
          models.load('a.tflite'),
          failsWith(
            ModelErrorReason.checksumMismatch,
            message:
                'a.tflite: GitHub 3x wrong SHA-256; Hugging Face 3x wrong SHA-256',
          ),
        );
        expect(requests, hasLength(6));
        expect(await models.isAvailable('a.tflite'), isFalse);
      },
    );

    test('unreachable hosts: offline, with the platform fix', () async {
      final models = download(
        fetcher: FakeFetcher((r) async {
          requests.add(r);
          throw FakeNetworkException('Connection refused', r);
        }),
      );
      await expectLater(
        models.load('a.tflite'),
        failsWith(
          ModelErrorReason.offline,
          message: kIsWeb ? 'CORS' : 'android.permission.INTERNET',
        ),
      );
      expect(requests, hasLength(6));
    });

    test('a host that never answers: timeout', () async {
      final models = download(
        fetcher: FakeFetcher((r) => Completer<ModelFetchResponse>().future),
        timeout: const Duration(milliseconds: 20),
      );
      await expectLater(
        models.load('gh_only.tflite'),
        failsWith(ModelErrorReason.timeout, message: 'GitHub 3x timeout'),
      );
    });

    test('a body that stalls mid-way: timeout', () async {
      final models = download(
        fetcher: FakeFetcher((r) async {
          requests.add(r);
          final controller = StreamController<List<int>>();
          controller.add(testFiles['gh_only.tflite']!.sublist(0, 10));
          return ModelFetchResponse(statusCode: 200, body: controller.stream);
        }),
        timeout: const Duration(milliseconds: 20),
      );
      await expectLater(
        models.load('gh_only.tflite'),
        failsWith(ModelErrorReason.timeout, message: 'GitHub 3x timeout'),
      );
      expect(requests, hasLength(3));
    });

    test('a body that breaks off: offline, retried', () async {
      var calls = 0;
      final models = download(
        fetcher: FakeFetcher((r) async {
          requests.add(r);
          calls++;
          final bytes = testFiles['gh_only.tflite']!;
          if (calls > 1) return fakeResponse(bytes, 200);
          return ModelFetchResponse(
            statusCode: 200,
            body: Stream.fromFutures([
              Future.value(bytes.sublist(0, 10)),
              Future.error(const FakeNetworkException('reset', null)),
            ]),
          );
        }),
      );
      expect(await models.load('gh_only.tflite'), testFiles['gh_only.tflite']);
      expect(requests, hasLength(2));
    });

    test('progress follows the chunks of the body', () async {
      final models = download(
        fetcher: FakeFetcher((r) async {
          requests.add(r);
          return fakeResponse(
            testFiles[r.pathSegments.last]!,
            200,
            chunkSize: 512,
          );
        }),
      );
      final events = <ModelDownloadProgress>[];
      await models.download(['a.tflite'], onProgress: events.add);
      // 4096 bytes in 512-byte chunks, then the final event.
      expect(events.map((e) => e.fileBytes), [
        for (var i = 1; i <= 8; i++) i * 512,
        4096,
      ]);
      expect(events.last.fraction, 1.0);
    });

    test('debugCacheDirectory: the folder of the cache', () async {
      final models = download();
      final folder = await models.debugCacheDirectory('a.tflite');
      expect(folder, cacheDirectory);
      expect(
        await TestModels.bundled().debugCacheDirectory('a.tflite'),
        isNull,
      );
    });

    test('404 everywhere: notFound', () async {
      final models = download(fetcher: serving(status: {'https://': 404}));
      await expectLater(
        models.load('a.tflite'),
        failsWith(
          ModelErrorReason.notFound,
          message: 'a.tflite: GitHub 404; Hugging Face 404',
        ),
      );
    });

    test('allowedModels: anything else is notAllowed, no network', () async {
      final models = download(
        fetcher: noNetwork(),
        allowedModels: {'a.tflite'},
      );
      await expectLater(
        models.load('b.tflite'),
        failsWith(ModelErrorReason.notAllowed, message: 'allowedModels'),
      );
      await expectLater(
        models.download(['b.tflite']),
        failsWith(ModelErrorReason.notAllowed),
      );
      expect(
        () => download(allowedModels: {'nope.tflite'}),
        throwsArgumentError,
      );
    });

    test('concurrent loads of one file share one download', () async {
      final models = download();
      final results = await Future.wait([
        models.load('a.tflite'),
        models.load('a.tflite'),
        models.download(['a.tflite']).then((_) => Uint8List(0)),
      ]);
      expect(results[0], testFiles['a.tflite']);
      expect(results[1], testFiles['a.tflite']);
      expect(requests, hasLength(1));
    });

    test('a corrupt cache entry is ignored and downloaded again', () async {
      final cache = ModelCache(
        packageName: 'pkg_a',
        releaseTag: 'models-test',
        directory: cacheDirectory,
      );
      await cache.write('a.tflite', Uint8List.fromList(List.filled(4096, 1)));
      final models = download();
      expect(await models.isAvailable('a.tflite'), isFalse);
      expect(await models.load('a.tflite'), testFiles['a.tflite']);
      expect(requests, hasLength(1));
      expect(await cache.read('a.tflite'), testFiles['a.tflite']);
    });

    test('remove and clearCache', () async {
      final models = download();
      await models.download(['a.tflite', 'other.tflite']);
      await models.remove('a.tflite');
      expect(await models.missing(['a.tflite', 'other.tflite']), ['a.tflite']);
      await models.download(['a.tflite', 'b.tflite']);
      await models.clearCache();
      // Only the package's own files go; other.tflite belongs to pkg_other.
      expect(await models.missing(['a.tflite', 'b.tflite', 'other.tflite']), [
        'a.tflite',
        'b.tflite',
      ]);
      // Downloads work again after clearCache.
      final before = requests.length;
      expect(await models.load('a.tflite'), testFiles['a.tflite']);
      expect(requests, hasLength(before + 1));
    });

    test('clearCache leaves the files of another package alone', () async {
      final mine = download();
      await mine.download(['a.tflite', 'other.tflite']);
      final owner = OtherModels.download(
        cacheDirectory: cacheDirectory,
        fetcher: noNetwork(),
      );
      await mine.clearCache();
      expect(await mine.isAvailable('a.tflite'), isFalse);
      expect(await owner.isAvailable('other.tflite'), isTrue);
      expect(await mine.isAvailable('other.tflite'), isTrue);
      await mine.download(['a.tflite']);
      await owner.clearCache();
      expect(await owner.isAvailable('other.tflite'), isFalse);
      expect(await mine.isAvailable('a.tflite'), isTrue);
    });
  });

  group('hosts', () {
    test('app hosts replace the defaults, in order', () async {
      final models = download(
        hosts: [
          'https://mirror.example/models/',
          ...testManifest.defaultHosts(web: kIsWeb),
        ],
      );
      expect(models.sourcesFor('a.tflite').map((s) => '${s.uri}'), [
        'https://mirror.example/models/a.tflite',
        github('a.tflite'),
        hf('a.tflite'),
      ]);
      expect(models.sourcesFor('a.tflite').first.label, 'mirror.example');
    });

    test('a known base maps to that kind of host of the file', () {
      // pkg_a's GitHub and Hugging Face bases stand for pkg_other's hosts
      // for pkg_other's file, and the release base becomes the raw base on
      // the web.
      final models = download(hosts: [hfA, githubA]);
      expect(models.sourcesFor('other.tflite').map((s) => '${s.uri}'), [
        '$hfOther/other.tflite',
        '${kIsWeb ? rawOther : githubOther}/other.tflite',
      ]);
      expect(download(hosts: [hfA]).sourcesFor('gh_only.tflite'), isEmpty);
    });

    test('no configured host carries the file: notFound', () async {
      final models = download(fetcher: noNetwork(), hosts: [hfA]);
      await expectLater(
        models.load('gh_only.tflite'),
        failsWith(ModelErrorReason.notFound, message: 'hosts'),
      );
    });

    test('first host unreachable, then the second serves it', () async {
      final models = download(
        fetcher: FakeFetcher((r) async {
          requests.add(r);
          if (r.host == 'down.example') {
            throw FakeNetworkException('Connection refused', r);
          }
          return fakeResponse(testFiles[r.pathSegments.last]!, 200);
        }),
        hosts: ['https://down.example/m', hfA],
      );
      expect(await models.load('a.tflite'), testFiles['a.tflite']);
      expect(requests.map((u) => u.host), [
        'down.example',
        'down.example',
        'down.example',
        'hf.example',
      ]);
    });

    test('wrong bytes from a custom host: checksumMismatch', () async {
      final models = download(
        fetcher: serving(
          body: {
            'https://evil.example': Uint8List.fromList([1, 2, 3]),
          },
        ),
        hosts: ['https://evil.example/m'],
      );
      await expectLater(
        models.load('a.tflite'),
        failsWith(
          ModelErrorReason.checksumMismatch,
          message: 'evil.example 3x wrong SHA-256',
        ),
      );
    });
  });

  group('bundledThenDownload', () {
    test('mode D: bundled, downloaded, excluded', () async {
      final models = TestModels.bundledThenDownload(
        bundle: MapAssetBundle({
          'assets/pkg_a/models/a.tflite': testFiles['a.tflite']!,
        }),
        allowedModels: {'b.tflite'},
        fetcher: serving(),
        cacheDirectory: cacheDirectory,
      );
      expect(await models.missing(['a.tflite', 'b.tflite']), ['b.tflite']);
      expect(await models.load('a.tflite'), testFiles['a.tflite']);
      expect(requests, isEmpty);
      final events = <ModelDownloadProgress>[];
      await models.download(['a.tflite', 'b.tflite'], onProgress: events.add);
      expect(events.last.fraction, 1.0);
      expect(events.last.totalBytes, testFiles['b.tflite']!.length);
      expect(await models.load('b.tflite'), testFiles['b.tflite']);
      expect(requests, [Uri.parse(github('b.tflite'))]);
      try {
        await models.load('gh_only.tflite');
        fail('expected notAllowed');
      } on TestModelException catch (e) {
        expect(e.reason, ModelErrorReason.notAllowed);
        expect(e.attempts.map((a) => a.reason), [
          ModelErrorReason.notBundled,
          ModelErrorReason.notAllowed,
        ]);
        expect(e.message, startsWith('gh_only.tflite: no bundled copy, and'));
      }
      expect(requests, hasLength(1));
    });

    test('the summary starts with the missing bundle', () async {
      final models = TestModels.bundledThenDownload(
        bundle: MapAssetBundle({}),
        fetcher: serving(status: {'https://': 503}),
        cacheDirectory: cacheDirectory,
      );
      await expectLater(
        models.load('a.tflite'),
        failsWith(
          ModelErrorReason.httpError,
          message:
              'a.tflite: no bundled copy; GitHub 3x 503; '
              'Hugging Face 3x 503.',
        ),
      );
    });
  });

  group('custom', () {
    test('uses the loader for every file, no checks, no network', () async {
      final asked = <String>[];
      final models = TestModels.custom((file) async {
        asked.add(file);
        return Uint8List.fromList([42]);
      });
      expect(await models.load('a.tflite'), [42]);
      expect(await models.missing(['a.tflite', 'b.tflite']), isEmpty);
      expect(await models.isAvailable('b.tflite'), isTrue);
      final events = <ModelDownloadProgress>[];
      await models.download(['b.tflite'], onProgress: events.add);
      expect(events.single.fraction, 1.0);
      await models.clearCache();
      expect(asked, ['a.tflite']);
    });
  });

  test('cacheWriteFailed when the cache cannot be written', () async {
    final unwritable = await createUnwritableCacheDirectory();
    if (unwritable == null) return; // The web cache falls back to memory.
    final models = TestModels.download(
      fetcher: serving(),
      cacheDirectory: unwritable,
    );
    await expectLater(
      models.load('a.tflite'),
      failsWith(ModelErrorReason.cacheWriteFailed, message: 'cacheDirectory'),
    );
  });
}
