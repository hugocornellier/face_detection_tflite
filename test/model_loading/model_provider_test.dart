import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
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

  setUp(() async {
    requests = [];
    cacheDirectory = await createTestCacheDirectory();
    await TestModels.download(cacheDirectory: cacheDirectory).clearCache();
  });

  tearDown(() async {
    await TestModels.download(cacheDirectory: cacheDirectory).clearCache();
    await deleteTestCacheDirectory(cacheDirectory);
  });

  /// Serves every test file from any host, unless [status] or [body] says
  /// otherwise for a URL prefix.
  http.Client serving({
    Map<String, int> status = const {},
    Map<String, Uint8List> body = const {},
  }) => MockClient((r) async {
    requests.add(r.url);
    final url = r.url.toString();
    for (final MapEntry(key: prefix, value: code) in status.entries) {
      if (url.startsWith(prefix)) return http.Response('error $code', code);
    }
    for (final MapEntry(key: prefix, value: bytes) in body.entries) {
      if (url.startsWith(prefix)) return http.Response.bytes(bytes, 200);
    }
    final bytes = testFiles[r.url.pathSegments.last];
    return bytes == null
        ? http.Response('missing', 404)
        : http.Response.bytes(bytes, 200);
  });

  /// A client that fails the test if it is used.
  http.Client noNetwork() =>
      MockClient((r) async => fail('Unexpected request to ${r.url}'));

  TestModels download({
    http.Client? client,
    List<String>? hosts,
    Set<String>? allowedModels,
    Duration timeout = const Duration(seconds: 30),
  }) => TestModels.download(
    httpClient: client ?? serving(),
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

  group('download', () {
    test('downloads from the first host, verifies and caches', () async {
      final models = download();
      expect(await models.load('a.tflite'), testFiles['a.tflite']);
      expect(requests, [Uri.parse(github('a.tflite'))]);
      final offline = download(client: noNetwork());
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
        client: noNetwork(),
      ).download(['a.tflite'], onProgress: again.add);
      expect(again.single.fraction, 1.0);
      expect(again.single.fileCount, 0);
    });

    test('a 503 is retried, then the next host serves the file', () async {
      final models = download(
        client: serving(status: {githubA: 503, rawA: 503}),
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
          client: serving(status: {githubA: code, rawA: code}),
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
          client: serving(body: {githubA: wrong, rawA: wrong, hfA: wrong}),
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
        client: MockClient((r) async {
          requests.add(r.url);
          throw http.ClientException('Connection refused', r.url);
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
        client: MockClient((r) => Completer<http.Response>().future),
        timeout: const Duration(milliseconds: 20),
      );
      await expectLater(
        models.load('gh_only.tflite'),
        failsWith(ModelErrorReason.timeout, message: 'GitHub 3x timeout'),
      );
    });

    test('404 everywhere: notFound', () async {
      final models = download(client: serving(status: {'https://': 404}));
      await expectLater(
        models.load('a.tflite'),
        failsWith(
          ModelErrorReason.notFound,
          message: 'a.tflite: GitHub 404; Hugging Face 404',
        ),
      );
    });

    test('allowedModels: anything else is notAllowed, no network', () async {
      final models = download(client: noNetwork(), allowedModels: {'a.tflite'});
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
      await models.clearCache();
      expect(await models.missing(['a.tflite', 'other.tflite']), [
        'a.tflite',
        'other.tflite',
      ]);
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
      final models = download(client: noNetwork(), hosts: [hfA]);
      await expectLater(
        models.load('gh_only.tflite'),
        failsWith(ModelErrorReason.notFound, message: 'hosts'),
      );
    });

    test('first host unreachable, then the second serves it', () async {
      final models = download(
        client: MockClient((r) async {
          requests.add(r.url);
          if (r.url.host == 'down.example') {
            throw http.ClientException('Connection refused', r.url);
          }
          return http.Response.bytes(testFiles[r.url.pathSegments.last]!, 200);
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
        client: serving(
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
        httpClient: serving(),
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
        httpClient: serving(status: {'https://': 503}),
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
      httpClient: serving(),
      cacheDirectory: unwritable,
    );
    await expectLater(
      models.load('a.tflite'),
      failsWith(ModelErrorReason.cacheWriteFailed, message: 'cacheDirectory'),
    );
  });
}
