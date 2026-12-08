import 'dart:async';

import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:face_detection_tflite/src/model_loading/model_downloader_core.dart';
import 'package:face_detection_tflite/src/model_loading/model_fetch.dart';
import 'package:face_detection_tflite/src/model_loading/model_release.dart';

import 'test_cache_directory_web.dart'
    if (dart.library.io) 'test_cache_directory_io.dart';

/// Generic tests of the shared model-loading core. Identical in every
/// package; they run on the VM and in Chrome.
void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const packageName = 'model_loading_core_test';
  const releaseBase = 'https://example.com/releases/download/models-test';
  const webBase = 'https://example.com/raw/models-test/assets/models';

  final modelA = _bytes(4096, 3);
  final modelB = _bytes(2048, 5);
  final releaseOnly = _bytes(1024, 7);
  final release = ModelRelease(
    packageName: packageName,
    classPrefix: 'Test',
    releaseTag: 'models-test',
    releaseBaseUrl: releaseBase,
    webBaseUrl: webBase,
    sha256Sums: {
      'a.tflite': sha256.convert(modelA).toString(),
      'b.tflite': sha256.convert(modelB).toString(),
      'release_only.tflite': sha256.convert(releaseOnly).toString(),
    },
    releaseOnlyFiles: const {'release_only.tflite'},
  );
  final served = {
    'a.tflite': modelA,
    'b.tflite': modelB,
    'release_only.tflite': releaseOnly,
  };

  String? cacheDirectory;
  late List<Uri> requests;

  /// Serves [served] and records every request.
  http.Client serving([Map<String, Uint8List>? files]) => MockClient((r) async {
    requests.add(r.url);
    final body = (files ?? served)[r.url.pathSegments.last];
    return body == null
        ? http.Response('missing', 404)
        : http.Response.bytes(body, 200);
  });

  /// A client that fails the test if it is used.
  http.Client offline() => MockClient((r) async {
    fail('Unexpected request to ${r.url}');
  });

  ModelDownloaderCore core({
    http.Client? client,
    bool verifyChecksum = true,
    Set<String>? allowedModels,
    String? baseUrl,
    int maxAttempts = 3,
    Duration timeout = const Duration(seconds: 30),
    ModelDownloadProgressCallback? onProgress,
  }) => ModelDownloaderCore(
    release,
    exceptionFactory: _TestDownloadException.new,
    baseUrl: baseUrl,
    httpClient: client ?? serving(),
    cacheDirectory: cacheDirectory,
    verifyChecksum: verifyChecksum,
    allowedModels: allowedModels,
    retryDelay: const Duration(milliseconds: 1),
    maxAttempts: maxAttempts,
    timeout: timeout,
    onProgress: onProgress,
  );

  setUp(() async {
    requests = [];
    cacheDirectory = await createTestCacheDirectory();
    await core().clearCache();
  });

  tearDown(() async {
    await core().clearCache();
    await deleteTestCacheDirectory(cacheDirectory);
  });

  group('download', () {
    test('downloads, verifies, reports progress and caches', () async {
      final progress = <(String, int, int?)>[];
      final downloader = core(
        onProgress: (name, received, total) =>
            progress.add((name, received, total)),
      );

      expect(await downloader.load('a.tflite'), modelA);
      expect(requests, [
        Uri.parse('${kIsWeb ? webBase : releaseBase}/a.tflite'),
      ]);
      expect(progress, isNotEmpty);
      expect(progress.last, ('a.tflite', modelA.length, modelA.length));
      expect(await downloader.isCached('a.tflite'), isTrue);
      expect(await downloader.isCached('b.tflite'), isFalse);
    });

    test('a custom baseUrl is used with or without a trailing slash', () async {
      await core(baseUrl: 'https://mirror.test/models/').load('a.tflite');
      expect(requests, [Uri.parse('https://mirror.test/models/a.tflite')]);
    });

    test('checksum mismatch throws, retries and caches nothing', () async {
      final downloader = core(
        client: serving({'a.tflite': modelB}),
        maxAttempts: 2,
      );
      final error = await _failure(downloader.load('a.tflite'));
      expect(error.isChecksumMismatch, isTrue);
      expect(error.modelFileName, 'a.tflite');
      expect(error.message, contains('SHA-256 mismatch'));
      expect(requests, hasLength(2));
      expect(await downloader.isCached('a.tflite'), isFalse);
    });

    for (final status in [503, 429]) {
      test('HTTP $status then 200 succeeds on the retry', () async {
        var calls = 0;
        final downloader = core(
          client: MockClient((r) async {
            requests.add(r.url);
            return ++calls == 1
                ? http.Response('busy', status)
                : http.Response.bytes(modelA, 200);
          }),
        );
        expect(await downloader.load('a.tflite'), modelA);
        expect(requests, hasLength(2));
      });
    }

    test('a network error is retried', () async {
      var calls = 0;
      final downloader = core(
        client: MockClient((r) async {
          requests.add(r.url);
          if (++calls == 1) throw http.ClientException('reset', r.url);
          return http.Response.bytes(modelA, 200);
        }),
      );
      expect(await downloader.load('a.tflite'), modelA);
      expect(requests, hasLength(2));
    });

    for (final status in [404, 403]) {
      test('HTTP $status fails at once without a retry', () async {
        final downloader = core(
          client: MockClient((r) async {
            requests.add(r.url);
            return http.Response('nope', status);
          }),
        );
        final error = await _failure(downloader.load('a.tflite'));
        expect(error.statusCode, status);
        expect(error.uri, requests.single);
        expect(error.isChecksumMismatch, isFalse);
        expect(requests, hasLength(1));
      });
    }

    test('gives up after maxAttempts with the last status', () async {
      final downloader = core(
        maxAttempts: 2,
        client: MockClient((r) async {
          requests.add(r.url);
          return http.Response('down', 500);
        }),
      );
      final error = await _failure(downloader.load('a.tflite'));
      expect(error.statusCode, 500);
      expect(error.message, contains('2 attempts'));
      expect(requests, hasLength(2));
    });

    test('an empty body is an error', () async {
      final downloader = core(
        maxAttempts: 1,
        client: MockClient((r) async => http.Response('', 200)),
      );
      final error = await _failure(downloader.load('a.tflite'));
      expect(error.message, contains('empty'));
    });

    test('a stalled download times out', () async {
      final stalled = StreamController<List<int>>();
      addTearDown(stalled.close);
      final downloader = core(
        maxAttempts: 1,
        timeout: const Duration(milliseconds: 100),
        client: MockClient.streaming(
          (request, body) async => http.StreamedResponse(stalled.stream, 200),
        ),
      );
      final error = await _failure(downloader.load('a.tflite'));
      expect(error.message, contains('stalled'));
    });

    test('concurrent calls for one file share one request', () async {
      final downloader = core();
      final results = await Future.wait([
        downloader.load('a.tflite'),
        downloader.load('a.tflite'),
        downloader.load('a.tflite'),
      ]);
      expect(results, everyElement(modelA));
      expect(requests, hasLength(1));
    });

    test('an injected client is never closed', () async {
      final client = _CloseCountingClient(serving());
      await core(client: client).load('a.tflite');
      expect(client.closeCount, 0);
    });
  });

  group('cache', () {
    test('a cache hit needs no request', () async {
      await core().load('a.tflite');
      expect(await core(client: offline()).load('a.tflite'), modelA);
    });

    test('a corrupt cache entry is deleted and downloaded again', () async {
      final corrupt = core(
        verifyChecksum: false,
        client: serving({'a.tflite': modelB}),
      );
      expect(await corrupt.load('a.tflite'), modelB);
      requests.clear();

      final downloader = core();
      expect(await downloader.load('a.tflite'), modelA);
      expect(requests, hasLength(1));
      expect(await core(client: offline()).load('a.tflite'), modelA);
    });

    test('isCached reports and removes a corrupt entry', () async {
      await core(
        verifyChecksum: false,
        client: serving({'a.tflite': modelB}),
      ).load('a.tflite');
      final downloader = core(client: offline());
      expect(await downloader.isCached('a.tflite'), isFalse);
      expect(
        await core(
          client: offline(),
          verifyChecksum: false,
        ).isCached('a.tflite'),
        isFalse,
      );
    });

    test('clearCache removes every file', () async {
      final downloader = core();
      await downloader.prefetch(['a.tflite', 'b.tflite']);
      await downloader.clearCache();
      expect(await downloader.isCached('a.tflite'), isFalse);
      expect(await downloader.isCached('b.tflite'), isFalse);
    });

    test('prefetch downloads each file once', () async {
      final downloader = core();
      await downloader.prefetch(['a.tflite', 'b.tflite']);
      await downloader.prefetch(['a.tflite', 'b.tflite']);
      expect(requests, hasLength(2));
      expect(await downloader.isCached('b.tflite'), isTrue);
    });
  });

  group('names', () {
    test('an unknown file is an ArgumentError before any request', () async {
      final downloader = core();
      await expectLater(downloader.load('other.tflite'), throwsArgumentError);
      await expectLater(
        downloader.prefetch(['a.tflite', 'other.tflite']),
        throwsArgumentError,
      );
      await expectLater(
        downloader.isCached('other.tflite'),
        throwsArgumentError,
      );
      expect(requests, isEmpty);
    });

    test('verifyChecksum false allows files outside the table', () async {
      final downloader = core(
        verifyChecksum: false,
        client: serving({'other.tflite': modelB}),
      );
      expect(await downloader.load('other.tflite'), modelB);
    });

    test('paths are rejected even without checksum checks', () async {
      for (final name in ['', '.', '..', '../a.tflite', r'x\a.tflite']) {
        await expectLater(
          core(verifyChecksum: false).load(name),
          throwsArgumentError,
          reason: name,
        );
      }
      expect(requests, isEmpty);
    });

    test('release-only files are refused on the web default URL', () async {
      final downloader = core();
      if (kIsWeb) {
        final error = await _failure(downloader.load('release_only.tflite'));
        expect(error.message, contains('CORS'));
        expect(error.message, contains('TestModelAssetLoader'));
        expect(requests, isEmpty);
        expect(downloader.defaultPrefetchFiles, ['a.tflite', 'b.tflite']);
      } else {
        expect(await downloader.load('release_only.tflite'), releaseOnly);
        expect(downloader.defaultPrefetchFiles, release.modelFiles);
      }
    });

    test('prefetch() fetches every reachable file by default', () async {
      await core().prefetch();
      expect(
        requests.map((u) => u.pathSegments.last),
        kIsWeb ? ['a.tflite', 'b.tflite'] : release.modelFiles,
      );
    });

    test('release-only files load on the web from a custom host', () async {
      final downloader = core(baseUrl: 'https://mirror.test/m');
      expect(await downloader.load('release_only.tflite'), releaseOnly);
    });
  });

  group('allowedModels', () {
    test('an excluded file throws at once without network access', () async {
      final downloader = core(allowedModels: {'a.tflite'}, client: offline());
      final error = await _failure(downloader.load('b.tflite'));
      expect(error.modelFileName, 'b.tflite');
      expect(error.uri, isNull);
      expect(error.message, contains("excluded by this app's configuration"));
      expect(error.message, contains('allowedModels'));
      expect(
        error.message,
        contains('dart run $packageName:download_models --models b.tflite'),
      );
      await expectLater(downloader.isCached('b.tflite'), completion(isFalse));
    });

    test('an allowed file downloads normally', () async {
      final downloader = core(allowedModels: {'a.tflite'});
      expect(downloader.allowedModels, {'a.tflite'});
      expect(await downloader.load('a.tflite'), modelA);
      expect(requests, hasLength(1));
    });

    test('prefetch() fetches only the allowed files', () async {
      final downloader = core(allowedModels: {'b.tflite', 'a.tflite'});
      expect(downloader.defaultPrefetchFiles, ['a.tflite', 'b.tflite']);
      await downloader.prefetch();
      expect(requests.map((u) => u.pathSegments.last), [
        'a.tflite',
        'b.tflite',
      ]);
    });

    test('prefetch of an excluded file fails before any download', () async {
      final downloader = core(allowedModels: {'a.tflite'});
      await _failure(downloader.prefetch(['a.tflite', 'b.tflite']));
      expect(requests, isEmpty);
    });

    test('allowedModels is validated and copied', () {
      expect(() => core(allowedModels: {'other.tflite'}), throwsArgumentError);
      expect(() => core(allowedModels: {'../a.tflite'}), throwsArgumentError);
      expect(
        core(
          verifyChecksum: false,
          allowedModels: {'other.tflite'},
        ).allowedModels,
        {'other.tflite'},
      );
      final names = {'a.tflite'};
      final downloader = core(allowedModels: names);
      names.add('b.tflite');
      expect(downloader.allowedModels, {'a.tflite'});
      expect(
        () => downloader.allowedModels!.add('b.tflite'),
        throwsA(anything),
      );
    });

    test('an empty set allows nothing', () async {
      final downloader = core(allowedModels: {}, client: offline());
      expect(downloader.defaultPrefetchFiles, isEmpty);
      await downloader.prefetch();
      await _failure(downloader.load('a.tflite'));
    });
  });

  group('remove', () {
    test('deletes one cached file and keeps the others', () async {
      final downloader = core();
      await downloader.prefetch(['a.tflite', 'b.tflite']);
      await downloader.remove('a.tflite');
      expect(await downloader.isCached('a.tflite'), isFalse);
      expect(await downloader.isCached('b.tflite'), isTrue);
      requests.clear();
      expect(await downloader.load('a.tflite'), modelA);
      expect(requests, hasLength(1));
    });

    test('a file that is not cached is fine', () async {
      await core().remove('b.tflite');
    });

    test('an unknown name is an ArgumentError', () async {
      await expectLater(core().remove('other.tflite'), throwsArgumentError);
      await expectLater(
        core(verifyChecksum: false).remove('../x'),
        throwsArgumentError,
      );
    });
  });

  group('messages', () {
    test('a network error says how to fix it', () async {
      final downloader = core(
        maxAttempts: 1,
        client: MockClient((r) async {
          throw http.ClientException('Failed host lookup', r.url);
        }),
      );
      final error = await _failure(downloader.load('a.tflite'));
      expect(error.statusCode, isNull);
      expect(error.message, contains('online'));
      expect(
        error.message,
        contains('dart run $packageName:download_models --models a.tflite'),
      );
      expect(error.message, contains('TestModelAssetLoader'));
      if (kIsWeb) {
        expect(error.message, contains('CORS'));
      } else {
        expect(error.message, contains('android.permission.INTERNET'));
        expect(error.message, contains('com.apple.security.network.client'));
      }
    });

    test('an HTTP error carries no network advice', () async {
      final downloader = core(client: serving({}));
      final error = await _failure(downloader.load('a.tflite'));
      expect(error.statusCode, 404);
      expect(error.message, contains('does not exist'));
      expect(error.message, isNot(contains('INTERNET')));
    });
  });

  test('invalid options are rejected', () {
    expect(() => core(maxAttempts: 0), throwsArgumentError);
    expect(() => core(timeout: Duration.zero), throwsArgumentError);
  });

  test('sha256Hex is lowercase hex', () {
    expect(
      sha256Hex([]),
      'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    );
  });
}

Uint8List _bytes(int length, int seed) =>
    Uint8List.fromList(List.generate(length, (i) => (i * seed + 11) & 0xff));

Future<_TestDownloadException> _failure(Future<Object?> future) async {
  try {
    await future;
  } on _TestDownloadException catch (e) {
    return e;
  }
  fail('Expected a _TestDownloadException');
}

class _TestDownloadException implements Exception {
  _TestDownloadException({
    required this.modelFileName,
    required this.message,
    this.uri,
    this.statusCode,
    this.isChecksumMismatch = false,
  });

  final String modelFileName;
  final String message;
  final Uri? uri;
  final int? statusCode;
  final bool isChecksumMismatch;

  @override
  String toString() => '_TestDownloadException($modelFileName): $message';
}

class _CloseCountingClient extends http.BaseClient {
  _CloseCountingClient(this._inner);

  final http.Client _inner;
  int closeCount = 0;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) =>
      _inner.send(request);

  @override
  void close() => closeCount++;
}
