// Model loading in a real browser: the web side of
// example/integration_test/model_loading_integration_test.dart (web
// detection itself is covered by example_web). Every mode, every
// error reason an app can meet, host fallback, and CORS on the default web
// hosts (raw.githubusercontent.com and Hugging Face).
//
// First bundle one file (mode B, `--models`):
//   dart run face_detection_tflite:download_models --models intel0095_float32.tflite
// then run it with chromedriver on port 4444:
//   flutter drive --profile --driver=test_driver/integration_test.dart \
//     --target=integration_test/model_loading_web_test.dart \
//     -d web-server --browser-name=chrome

// The harness tests the package's model-loading library on its own.
// ignore_for_file: implementation_imports

import 'dart:async';
import 'dart:js_interop';

import 'package:face_detection_tflite/src/model_loading/face_detection_tflite_model_loading.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_litert/model_loading.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:web/web.dart' as web;

import 'web_test_reporting.dart';

/// The one file the harness bundles.
const String bundledFile = 'intel0095_float32.tflite';

/// A file it downloads.
const String downloadFile = 'face_landmark.tflite';

/// A second file it downloads. Mode D excludes it.
const String excludedFile = 'iris_landmark.tflite';

/// A host nothing listens on (connection refused at once).
const String unreachableHost = 'http://127.0.0.1:9/models';

/// A real host that answers 404 (with CORS) for every model file.
const String missingFolderHost =
    'https://raw.githubusercontent.com/hugocornellier/face_detection_tflite/'
    'models-v1/no-such-folder';

/// The Hugging Face default host of the package.
final String huggingFaceHost = FaceModels.defaultHosts.firstWhere(
  (host) => host.contains('huggingface.co'),
);

/// The default hosts with Hugging Face first. The others are asked when it
/// does not answer.
final List<String> huggingFaceFirst = {
  huggingFaceHost,
  ...FaceModels.defaultHosts,
}.toList();

const Duration _noHang = Duration(minutes: 3);

/// For the tests that download: the default of 30 seconds is too short when a
/// host is slow or has to be asked again.
const Timeout _networkTimeout = Timeout(Duration(minutes: 5));

/// Tries per host when the real hosts serve the files, with a minute of waits
/// in all: they can fail for longer than the default 3 tries last.
const int _attempts = 7;

void expectVerified(String name, Uint8List bytes) {
  final entry = FaceModels.files.firstWhere((f) => f.name == name);
  expect(bytes.length, entry.sizeBytes, reason: name);
  expect(sha256Hex(bytes), entry.sha256, reason: name);
}

void main() {
  reportTestsToDriver();

  Future<void> clearDownloads() => FaceModels.download().clearCache();

  test('runs in a browser', () {
    expect(kIsWeb, isTrue);
    // GitHub release downloads send no CORS headers, so the web hosts are
    // raw.githubusercontent.com and Hugging Face.
    expect(
      FaceModels.defaultHosts.where((h) => h.contains('/releases/download/')),
      isEmpty,
    );
  });

  group('B: one file bundled with download_models --models', () {
    test('the bundled file loads and is verified', () async {
      final models = FaceModels.bundled();
      expect(await models.missing([bundledFile, downloadFile]), [downloadFile]);
      expectVerified(bundledFile, await models.load(bundledFile));
    });

    test('an unbundled file fails with notBundled and the fix', () async {
      final error = await _failure(FaceModels.bundled().load(downloadFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.file, downloadFile);
      expect(
        error.message,
        contains(
          'dart run face_detection_tflite:download_models --models $downloadFile',
        ),
      );
    });

    test('a missing asset folder fails with notBundled', () async {
      final models = FaceModels.bundled(
        directory: 'assets/face_detection_tflite/not_bundled',
      );
      expect(await models.isAvailable(bundledFile), isFalse);
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(
        error.message,
        contains('--out assets/face_detection_tflite/not_bundled'),
      );
    });
  });

  group('C: downloaded at runtime from the default web hosts', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('download with progress, cache, remove and clearCache', () async {
      final fetcher = _CountingFetcher();
      final models = FaceModels.download(
        attemptsPerHost: _attempts,
        fetcher: fetcher,
      );
      final names = [excludedFile, downloadFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events.last.fraction, 1.0);
      expect(events.last.bytes, events.last.totalBytes);
      // fetch's body is read with a stream reader: progress moves while
      // each file arrives.
      for (final name in names) {
        final partial = events.where(
          (e) => e.file == name && e.fileBytes < e.fileTotal,
        );
        expect(partial.length, greaterThan(1), reason: '$name progress');
      }
      // The web cache is Cache Storage, not a folder.
      expect(await models.debugCacheDirectory(excludedFile), isNull);
      expect(
        _timesBack(events),
        lessThanOrEqualTo(fetcher.requests - names.length),
        reason: 'progress goes back only for a retry',
      );
      // The first default web host is raw.githubusercontent.com. Hugging
      // Face follows when that does not answer.
      expect(fetcher.hosts.first, 'raw.githubusercontent.com');
      expect(fetcher.notFound, isEmpty);
      expect(fetcher.downloads, unorderedEquals(names));
      expect(await models.missing(names), isEmpty);

      // Served from the browser cache: a fetcher that throws is never used.
      final offline = FaceModels.download(fetcher: _ThrowingFetcher());
      expectVerified(excludedFile, await offline.load(excludedFile));
      expectVerified(downloadFile, await offline.load(downloadFile));

      await models.remove(excludedFile);
      expect(await models.isAvailable(excludedFile), isFalse);
      expect(await models.isAvailable(downloadFile), isTrue);
      // clearCache removes only the package's model entries: another entry
      // in the same Cache Storage cache stays.
      final version = FaceModels.files.first.version;
      final cache = await web.window.caches
          .open('face_detection_tflite-$version')
          .toDart;
      const foreignKey = 'https://model-cache.invalid/app_entry.txt';
      await cache.put(foreignKey.toJS, web.Response('kept'.toJS)).toDart;
      await models.clearCache();
      expect(await models.isAvailable(downloadFile), isFalse);
      expect(await cache.match(foreignKey.toJS).toDart, isNotNull);
      await cache.delete(foreignKey.toJS).toDart;
    }, timeout: _networkTimeout);

    test('concurrent loads of one file share one download', () async {
      final fetcher = _CountingFetcher();
      final models = FaceModels.download(
        attemptsPerHost: _attempts,
        fetcher: fetcher,
      );
      final results = await Future.wait([
        models.load(downloadFile),
        models.load(downloadFile),
      ]).timeout(_noHang);
      expect(fetcher.downloads, [downloadFile]);
      for (final bytes in results) {
        expectVerified(downloadFile, bytes);
      }
    }, timeout: _networkTimeout);
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final fetcher = _CountingFetcher();
      final models = FaceModels.bundledThenDownload(
        attemptsPerHost: _attempts,
        allowedModels: {downloadFile},
        fetcher: fetcher,
      );
      expectVerified(bundledFile, await models.load(bundledFile));
      expect(fetcher.requests, 0, reason: 'bundled: no download');
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(fetcher.downloads, [downloadFile], reason: 'downloaded');
      final requests = fetcher.requests;
      final error = await _failure(models.load(excludedFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, excludedFile);
      expect(fetcher.requests, requests, reason: 'excluded: no network');
    }, timeout: _networkTimeout);
  });

  test('custom loader: the bytes the app supplies', () async {
    final bundled = FaceModels.bundled();
    final requested = <String>[];
    final models = FaceModels.custom((name) {
      requested.add(name);
      return bundled.load(name);
    });
    expectVerified(bundledFile, await models.load(bundledFile));
    expect(requested, [bundledFile]);
  });

  group('errors and host fallback', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('wrong bytes from a custom host fail with checksumMismatch', () async {
      final models = FaceModels.download(
        hosts: const ['https://models.example.com/face'],
        attemptsPerHost: 2,
        fetcher: _WrongBytesFetcher(),
      );
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.checksumMismatch);
      expect(error.attempts, hasLength(2));
      expect(error.message, contains('models.example.com'));
    });

    test('Hugging Face alone serves its file (CORS)', () async {
      final fetcher = _CountingFetcher();
      final models = FaceModels.download(
        attemptsPerHost: _attempts,
        hosts: [huggingFaceHost],
        fetcher: fetcher,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(fetcher.hosts, ['huggingface.co']);
    }, timeout: _networkTimeout);

    test('an unreachable first host falls back to Hugging Face', () async {
      final fetcher = _CountingFetcher();
      final models = FaceModels.download(
        hosts: [unreachableHost, ...huggingFaceFirst],
        fetcher: fetcher,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(fetcher.hosts.take(2), ['127.0.0.1', 'huggingface.co']);
      expect(fetcher.downloads, [downloadFile]);
      expect(fetcher.notFound, isEmpty);
    }, timeout: _networkTimeout);

    test('a 404 on the first host falls back to Hugging Face', () async {
      final fetcher = _CountingFetcher();
      final models = FaceModels.download(
        hosts: [missingFolderHost, ...huggingFaceFirst],
        fetcher: fetcher,
      );
      expectVerified(
        downloadFile,
        await models.load(downloadFile).timeout(_noHang),
      );
      expect(fetcher.hosts.take(2), [
        'raw.githubusercontent.com',
        'huggingface.co',
      ]);
      expect(fetcher.downloads, [downloadFile]);
      // The first host's only 404, unless it failed in another way.
      expect(
        fetcher.notFound.map((u) => u.host),
        anyOf(isEmpty, ['raw.githubusercontent.com']),
      );
    }, timeout: _networkTimeout);

    test('a file no configured host carries fails with notFound', () async {
      final models = FaceModels.download(
        attemptsPerHost: _attempts,
        hosts: ['$huggingFaceHost/no-such-folder'],
      );
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.notFound);
    }, timeout: _networkTimeout);

    test('an unreachable host alone fails with offline and the fix', () async {
      final models = FaceModels.download(
        hosts: const [unreachableHost],
        attemptsPerHost: 1,
      );
      final error = await _failure(models.load(downloadFile));
      expect(error.reason, ModelErrorReason.offline);
      expect(error.message, contains('CORS'));
    });
  });

  // The real hosts do this now and then. Fake hosts do it in every run, so
  // the checks of the download tests above are known to hold when it happens.
  group('hosts that fail for a moment', () {
    const hosts = ['https://first.example.com', 'https://second.example.com'];
    final retryDelay = ModelProvider.debugRetryDelay;
    late Map<String, Uint8List> files;

    setUp(() async {
      ModelProvider.debugRetryDelay = const Duration(milliseconds: 1);
      files = {bundledFile: await FaceModels.bundled().load(bundledFile)};
      await clearDownloads();
    });
    tearDown(() async {
      ModelProvider.debugRetryDelay = retryDelay;
      await clearDownloads();
    });

    for (final fault in _Fault.values) {
      for (final recovers in [true, false]) {
        final what = recovers ? 'once' : 'until the next host serves the file';

        test('${fault.name} $what: still one download', () async {
          _CountingFetcher newFetcher() => _CountingFetcher(
            _FakeHosts(
              files,
              fault: fault,
              fails: (uri, attempt) =>
                  uri.host == 'first.example.com' &&
                  (attempt == 1 || !recovers),
            ),
          );
          // A second try at the first host, or three there and one at the
          // second host.
          final requests = recovers ? 2 : 4;

          var fetcher = newFetcher();
          var models = FaceModels.download(hosts: hosts, fetcher: fetcher);
          final events = <ModelDownloadProgress>[];
          await models
              .download([bundledFile], onProgress: events.add)
              .timeout(_noHang);
          expect(events.last.fraction, 1.0);
          expect(_timesBack(events), lessThan(requests));
          expect(fetcher.downloads, [bundledFile]);
          expect(fetcher.requests, requests);

          await clearDownloads();
          fetcher = newFetcher();
          models = FaceModels.download(hosts: hosts, fetcher: fetcher);
          final results = await Future.wait([
            models.load(bundledFile),
            models.load(bundledFile),
          ]).timeout(_noHang);
          expect(fetcher.downloads, [bundledFile]);
          expect(fetcher.requests, requests);
          for (final bytes in results) {
            expectVerified(bundledFile, bytes);
          }
        }, timeout: _networkTimeout);
      }

      test('${fault.name} once for a file the host does not have', () async {
        final models = FaceModels.download(
          hosts: [hosts.first],
          fetcher: _FakeHosts(
            {},
            fault: fault,
            fails: (uri, attempt) => attempt == 1,
          ),
        );
        final error = await _failure(models.load(bundledFile));
        expect(error.file, bundledFile);
        expect(error.attempts, hasLength(2));
        expect(error.attempts.last.reason, ModelErrorReason.notFound);
      });
    }

    test('a file no host has fails with notFound', () async {
      final fetcher = _CountingFetcher(_FakeHosts({}));
      final models = FaceModels.download(hosts: hosts, fetcher: fetcher);
      final error = await _failure(models.load(bundledFile));
      expect(error.reason, ModelErrorReason.notFound);
      expect(error.file, bundledFile);
      expect(fetcher.requests, 2, reason: 'a 404 is not retried');
    });

    test('a 404 on the first host: the second is asked at once', () async {
      final fetcher = _CountingFetcher(
        _FakeHosts(files, emptyHost: 'first.example.com'),
      );
      final models = FaceModels.download(hosts: hosts, fetcher: fetcher);
      expectVerified(
        bundledFile,
        await models.load(bundledFile).timeout(_noHang),
      );
      expect(fetcher.hosts, ['first.example.com', 'second.example.com']);
      expect(fetcher.requests, 2, reason: 'a 404 is not retried');
    });
  });
}

/// The [FaceModelException] [future] fails with, without hanging.
Future<FaceModelException> _failure(Future<Object?> future) async {
  final Object? error = await future
      .timeout(_noHang)
      .then<Object?>((_) => null, onError: (Object e) => e);
  expect(error, isA<FaceModelException>());
  return error! as FaceModelException;
}

/// The built-in fetcher (or another one), recording what the loader asks for
/// and what arrives.
///
/// The real hosts fail for a moment now and then. The loader then asks again,
/// or asks the next host, so one download can take several requests. The tests
/// therefore count [downloads], and use [requests] to show that nothing more
/// was asked for.
class _CountingFetcher extends ModelFetcher {
  _CountingFetcher([ModelFetcher? inner])
    : _inner = inner ?? ModelFetcher.platform();

  final ModelFetcher _inner;

  /// Every request, in order.
  final List<Uri> urls = [];

  /// The name of each file that arrived whole, once per download.
  final List<String> downloads = [];

  /// The requests answered with a 404.
  final List<Uri> notFound = [];

  int get requests => urls.length;

  /// The hosts, in the order they were first asked.
  List<String> get hosts => {for (final uri in urls) uri.host}.toList();

  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    urls.add(uri);
    final response = await _inner.get(uri);
    if (response.statusCode == 404) notFound.add(uri);
    if (response.statusCode != 200) return response;
    final name = uri.pathSegments.last;
    final size = FaceModels.files.firstWhere((f) => f.name == name).sizeBytes;
    var received = 0;
    return ModelFetchResponse(
      statusCode: response.statusCode,
      contentLength: response.contentLength,
      body: response.body.map((chunk) {
        final before = received;
        received += chunk.length;
        if (before < size && received >= size) downloads.add(name);
        return chunk;
      }),
    );
  }
}

/// How often the progress in [events] goes back: only a retry may do that, as
/// it starts the file again.
int _timesBack(List<ModelDownloadProgress> events) {
  var times = 0;
  for (var i = 1; i < events.length; i++) {
    if (events[i].fraction < events[i - 1].fraction) times++;
  }
  return times;
}

/// What can go wrong at a host for a moment.
enum _Fault { http429, http500, http503, droppedConnection, cutBody, timeout }

/// Fake hosts that serve [files] and answer 404 for any other file, except
/// that each request [fails] picks ends in [fault].
class _FakeHosts extends ModelFetcher {
  _FakeHosts(
    this.files, {
    this.fault = _Fault.http500,
    this.fails = _neverFails,
    this.emptyHost,
  });

  final Map<String, Uint8List> files;
  final _Fault fault;
  final bool Function(Uri uri, int attempt) fails;

  /// A host that has none of the files.
  final String? emptyHost;

  final Map<Uri, int> _requests = {};

  static bool _neverFails(Uri uri, int attempt) => false;

  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    final attempt = _requests[uri] = (_requests[uri] ?? 0) + 1;
    final bytes = uri.host == emptyHost ? null : files[uri.pathSegments.last];
    if (!fails(uri, attempt)) {
      return bytes == null ? _status(404) : _file(bytes);
    }
    return switch (fault) {
      _Fault.http429 => _status(429),
      _Fault.http500 => _status(500),
      _Fault.http503 => _status(503),
      _Fault.droppedConnection => throw Exception('connection dropped'),
      _Fault.cutBody => _file(bytes ?? Uint8List(1000), cut: true),
      _Fault.timeout => throw TimeoutException('no answer'),
    };
  }

  static ModelFetchResponse _status(int code) =>
      ModelFetchResponse(statusCode: code, body: const Stream.empty());

  static ModelFetchResponse _file(Uint8List bytes, {bool cut = false}) =>
      ModelFetchResponse(
        statusCode: 200,
        contentLength: bytes.length,
        body: _chunks(bytes, cut: cut),
      );

  static Stream<List<int>> _chunks(
    Uint8List bytes, {
    required bool cut,
  }) async* {
    final quarter = bytes.length ~/ 4;
    yield Uint8List.sublistView(bytes, 0, quarter);
    yield Uint8List.sublistView(bytes, quarter, 2 * quarter);
    if (cut) throw Exception('connection dropped');
    yield Uint8List.sublistView(bytes, 2 * quarter);
  }
}

/// A fetcher that fails every request, to prove a load used no network.
class _ThrowingFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) =>
      throw StateError('network used for $uri');
}

/// A fetcher that answers every request with 1000 wrong bytes.
class _WrongBytesFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) async => ModelFetchResponse(
    statusCode: 200,
    contentLength: 1000,
    body: Stream.value(List.filled(1000, 7)),
  );
}
