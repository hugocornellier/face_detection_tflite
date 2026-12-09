// Model loading on a device: every FaceModels mode, every error reason an
// app can meet, host fallback, and detection equivalence across modes.
//
// The example app must first bundle its models with
// `dart run face_detection_tflite:download_models` (no flags: --auto, which
// scans lib/ and finds every file the app uses) and list the folder
// `assets/face_detection_tflite/models/` under `flutter: assets:`. CI does
// both.
//
//   flutter test integration_test/model_loading_integration_test.dart -d macos
//
// The web side of the same checks lives in test_harness/model_loading_web.

// The retry delay is set through the core class, which the package does not
// export.
// ignore_for_file: implementation_imports

import 'dart:math' as math;

import 'package:crypto/crypto.dart';
import 'package:face_detection_tflite/face_detection_tflite_native.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_provider.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:integration_test/integration_test.dart';

/// The face embedding model. GitHub only.
const String testFile = 'intel0095_float32.tflite';

/// A model file the standard detection loads, also on Hugging Face.
const String otherFile = 'face_landmark.tflite';

/// Another model file the standard detection loads.
const String irisFile = 'iris_landmark.tflite';

/// A file the standard detection does not load.
const String unusedFile = 'selfie_multiclass.tflite';

/// The models the standard detection (full mode plus one embedding) loads;
/// mode B bundles exactly these.
final Set<String> detectionModels = FaceDetector.modelFilesFor(
  withEmbedding: true,
).toSet();

/// A host nothing listens on (connection refused at once).
const String unreachableHost = 'http://127.0.0.1:9/models';

/// A real host that answers 404 for every model file.
const String missingFolderHost =
    'https://raw.githubusercontent.com/hugocornellier/face_detection_tflite/'
    'models-v1/no-such-folder';

/// The Hugging Face default host of this package.
final String huggingFaceHost = FaceModels.defaultHosts.firstWhere(
  (host) => host.contains('huggingface.co'),
);

const String _sampleImage = 'assets/samples/landmark-ex1.jpg';
const Duration _noHang = Duration(minutes: 3);

/// One detection run: the faces and the embedding of the first face.
typedef DetectionResult = ({List<Face> faces, Float32List embedding});

/// Runs the standard detection (back camera model, full mode, then one
/// embedding, on the CPU) on the sample image with [models] (null: the
/// default, [FaceModels.bundled]).
Future<DetectionResult> runDetection(FaceModels? models) async {
  final detector = FaceDetector();
  await detector.initialize(
    models: models,
    accelerators: const {Accelerator.cpu},
  );
  try {
    final data = await rootBundle.load(_sampleImage);
    final bytes = data.buffer.asUint8List();
    final faces = await detector.detectFacesFromBytes(bytes);
    expect(faces, isNotEmpty, reason: 'sample image: at least one face');
    final embedding = await detector.getFaceEmbedding(faces.first, bytes);
    return (faces: faces, embedding: embedding);
  } finally {
    await detector.dispose();
  }
}

/// Fails unless [actual] and [expected] are the same detection result.
///
/// The same model bytes on the same backend give the same result, so the
/// tolerances only absorb float rounding: 0.5 px for boxes and mesh points,
/// 1e-3 for scores and 1e-4 for the embedding's cosine similarity.
void expectEquivalent(
  DetectionResult actual,
  DetectionResult? expected,
  String mode,
) {
  expect(expected, isNotNull, reason: '$mode: no mode A result');
  final e = expected!;
  expect(actual.faces.length, e.faces.length, reason: '$mode: face count');
  for (var i = 0; i < actual.faces.length; i++) {
    final why = '$mode: face $i';
    final a = actual.faces[i];
    final b = e.faces[i];
    expect(a.score, closeTo(b.score, 1e-3), reason: '$why score');
    expect(
      a.boundingBox.left,
      closeTo(b.boundingBox.left, 0.5),
      reason: '$why left',
    );
    expect(
      a.boundingBox.top,
      closeTo(b.boundingBox.top, 0.5),
      reason: '$why top',
    );
    expect(
      a.boundingBox.right,
      closeTo(b.boundingBox.right, 0.5),
      reason: '$why right',
    );
    expect(
      a.boundingBox.bottom,
      closeTo(b.boundingBox.bottom, 0.5),
      reason: '$why bottom',
    );
    final am = a.mesh?.points ?? const [];
    final bm = b.mesh?.points ?? const [];
    expect(am.length, bm.length, reason: '$why mesh point count');
    for (var k = 0; k < am.length; k++) {
      expect(am[k].x, closeTo(bm[k].x, 0.5), reason: '$why mesh $k x');
      expect(am[k].y, closeTo(bm[k].y, 0.5), reason: '$why mesh $k y');
    }
  }
  expect(
    FaceDetector.compareFaces(actual.embedding, e.embedding),
    closeTo(1.0, 1e-4),
    reason: '$mode: embedding',
  );
}

/// The expectations face_detection_integration_test.dart holds for the
/// sample image: a face with the 468-point mesh, iris points and a
/// 256-value L2-normalised embedding.
void expectBaseline(DetectionResult result) {
  for (final face in result.faces) {
    expect(face.score, greaterThanOrEqualTo(0.5));
    final box = face.boundingBox;
    expect(box.right, greaterThan(box.left));
    expect(box.bottom, greaterThan(box.top));
    expect(face.mesh, isNotNull);
    expect(face.mesh!.points, hasLength(468));
    expect(face.irisPoints, isNotEmpty);
  }
  expect(result.embedding, hasLength(256));
  var sum = 0.0;
  for (final v in result.embedding) {
    sum += v * v;
  }
  expect(math.sqrt(sum), closeTo(1.0, 1e-3), reason: 'L2-normalised');
}

/// Fails unless [bytes] are exactly the published [name].
void expectVerified(String name, Uint8List bytes) {
  final entry = FaceModels.files.firstWhere((f) => f.name == name);
  expect(bytes.length, entry.sizeBytes, reason: name);
  expect(sha256.convert(bytes).toString(), entry.sha256, reason: name);
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  setUpAll(() => ModelProvider.debugRetryDelay = Duration.zero);

  DetectionResult? bundledResult;

  Future<void> clearDownloads() => FaceModels.download().clearCache();

  group('A: models bundled by download_models --auto', () {
    test('every file the app uses is bundled and verified', () async {
      final models = FaceModels.bundled();
      final names = FaceModels.files.map((f) => f.name).toList();
      // The example uses every detection, segmentation and embedding model,
      // so --auto bundles them all.
      expect(await models.missing(names), isEmpty);
      for (final name in names) {
        expectVerified(name, await models.load(name).timeout(_noHang));
      }
    });

    test('detection works with the bundled models', () async {
      bundledResult = await runDetection(FaceModels.bundled()).timeout(_noHang);
      expectBaseline(bundledResult!);
    });

    test('the default (no models argument) is the bundled mode', () async {
      final result = await runDetection(null).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'default');
    });
  });

  group('B: only the chosen models bundled (--models)', () {
    test('detection works with only its own models bundled', () async {
      final bundle = _SubsetBundle(detectionModels);
      final result = await runDetection(
        FaceModels.bundled(bundle: bundle),
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'B');
      expect(bundle.served.toSet(), detectionModels);
    });

    test('an unbundled model fails with notBundled and the fix', () async {
      final models = FaceModels.bundled(bundle: _SubsetBundle(detectionModels));
      expect(await models.missing([unusedFile, testFile]), [unusedFile]);
      final error = await _failure(models.load(unusedFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(error.file, unusedFile);
      expect(
        error.message,
        contains('dart run face_detection_tflite:download_models --models '),
      );
      expect(error.message, contains('- assets/face_detection_tflite/models/'));
    });

    test('the real asset bundle reports a missing folder clearly', () async {
      final models = FaceModels.bundled(
        directory: 'assets/face_detection_tflite/not_bundled',
      );
      expect(await models.isAvailable(testFile), isFalse);
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.notBundled);
      expect(
        error.message,
        contains('--out assets/face_detection_tflite/not_bundled'),
      );
    });
  });

  group('C: models downloaded at runtime', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('download with progress, cache, remove and clearCache', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = FaceModels.download(httpClient: client);
      final names = [testFile, otherFile];
      expect(await models.missing(names), names);

      final events = <ModelDownloadProgress>[];
      await models.download(names, onProgress: events.add).timeout(_noHang);
      expect(events, isNotEmpty);
      expect(events.last.fraction, 1.0);
      expect(events.last.bytes, events.last.totalBytes);
      for (var i = 1; i < events.length; i++) {
        expect(
          events[i].fraction,
          greaterThanOrEqualTo(events[i - 1].fraction),
          reason: 'progress never goes back',
        );
      }
      expect(events.map((e) => e.file).toSet(), names.toSet());
      expect(await models.missing(names), isEmpty);
      final requests = client.requests;
      expect(requests, 2);

      // Served from the cache: a client that throws is never used.
      final offline = FaceModels.download(httpClient: _ThrowingClient());
      expectVerified(testFile, await offline.load(testFile));
      expectVerified(otherFile, await offline.load(otherFile));

      // Nothing left to download: one final event at 1.0, no request.
      final again = <ModelDownloadProgress>[];
      await models.download(names, onProgress: again.add);
      expect(again.single.fraction, 1.0);
      expect(client.requests, requests);

      await models.remove(testFile);
      expect(await models.isAvailable(testFile), isFalse);
      expect(await models.isAvailable(otherFile), isTrue);
      await models.clearCache();
      expect(await models.isAvailable(otherFile), isFalse);
    });

    test('concurrent loads of one file share one download', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = FaceModels.download(httpClient: client);
      final results = await Future.wait([
        models.load(testFile),
        models.load(testFile),
        models.load(testFile),
      ]).timeout(_noHang);
      expect(client.requests, 1);
      for (final bytes in results) {
        expectVerified(testFile, bytes);
      }
    });

    test('detection works with downloads into a fresh cache', () async {
      final result = await runDetection(FaceModels.download()).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'C');
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('one bundled, one downloaded, one excluded (notAllowed)', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = FaceModels.bundledThenDownload(
        bundle: _SubsetBundle({testFile}),
        allowedModels: {otherFile},
        httpClient: client,
      );

      expectVerified(testFile, await models.load(testFile));
      expect(client.requests, 0, reason: 'bundled: no download');

      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(client.requests, 1, reason: 'downloaded');

      final error = await _failure(models.load(irisFile));
      expect(error.reason, ModelErrorReason.notAllowed);
      expect(error.file, irisFile);
      expect(error.message, contains('excluded'));
      expect(client.requests, 1, reason: 'excluded: no network');

      // The detector needs excluded models, so it fails the same way.
      final detection = await _failure(runDetection(models));
      expect(detection.reason, ModelErrorReason.notAllowed);
      expect(client.requests, 1, reason: 'excluded: still no network');
    });
  });

  group('lazy loading', () {
    test('only the models a call needs are loaded', () async {
      final requested = <String>[];
      final bundled = FaceModels.bundled();
      final models = FaceModels.custom((name) {
        requested.add(name);
        return bundled.load(name);
      });
      final detector = FaceDetector();
      await detector.initialize(
        models: models,
        accelerators: const {Accelerator.cpu},
      );
      try {
        final bytes = (await rootBundle.load(
          _sampleImage,
        )).buffer.asUint8List();
        final faces = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.fast,
        );
        expect(faces, isNotEmpty);
        expect(requested.toSet(), {
          ...FaceDetector.modelFilesFor(mode: FaceDetectionMode.fast),
        });
        await detector.getFaceEmbedding(faces.first, bytes);
        expect(requested.toSet(), {
          ...FaceDetector.modelFilesFor(
            mode: FaceDetectionMode.fast,
            withEmbedding: true,
          ),
        });
        await detector.detectFacesFromBytes(bytes);
        expect(requested.toSet(), detectionModels);
      } finally {
        await detector.dispose();
      }
    });
  });

  group('custom loader', () {
    test('detection uses exactly the bytes the app supplies', () async {
      final requested = <String>[];
      final bundled = FaceModels.bundled();
      final models = FaceModels.custom((name) {
        requested.add(name);
        return bundled.load(name);
      });
      final result = await runDetection(models).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'custom');
      expect(requested.toSet(), detectionModels);
    });

    test('a failing custom loader surfaces its own error', () async {
      final models = FaceModels.custom(
        (name) => Future.error(StateError('custom loader failed for $name')),
      );
      await expectLater(
        runDetection(models).timeout(_noHang),
        throwsA(predicate((Object e) => '$e'.contains('custom loader failed'))),
      );
    });
  });

  group('errors and host fallback', () {
    setUp(clearDownloads);
    tearDown(clearDownloads);

    test('wrong bytes from a custom host fail with checksumMismatch', () async {
      final wrong = MockClient(
        (request) async => http.Response.bytes(List.filled(1000, 7), 200),
      );
      final models = FaceModels.download(
        hosts: const ['https://models.example.com/face'],
        attemptsPerHost: 2,
        httpClient: wrong,
      );
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.checksumMismatch);
      expect(error.file, testFile);
      expect(error.attempts, hasLength(2));
      expect(
        error.attempts.map((a) => a.reason),
        everyElement(ModelErrorReason.checksumMismatch),
      );
      expect(error.message, contains('models.example.com'));
      expect(await models.isAvailable(testFile), isFalse, reason: 'not cached');
    });

    test('an unreachable first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = FaceModels.download(
        hosts: [unreachableHost, huggingFaceHost],
        attemptsPerHost: 1,
        httpClient: client,
      );
      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      expect(client.urls, hasLength(2));
      expect(client.urls.first.host, '127.0.0.1');
      expect(client.urls.last.host, 'huggingface.co');
    });

    test('a 404 on the first host falls back to Hugging Face', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final models = FaceModels.download(
        hosts: [missingFolderHost, huggingFaceHost],
        httpClient: client,
      );
      expectVerified(otherFile, await models.load(otherFile).timeout(_noHang));
      // A 404 is not retried: one request per host.
      expect(client.urls, hasLength(2));
      expect(client.urls.first.host, 'raw.githubusercontent.com');
      expect(client.urls.last.host, 'huggingface.co');
    });

    test('a file no configured host carries fails with notFound', () async {
      // The embedding model is on GitHub only (the pinned Hugging Face commit
      // predates it).
      final models = FaceModels.download(hosts: [huggingFaceHost]);
      final error = await _failure(models.load(testFile));
      expect(error.reason, ModelErrorReason.notFound);
      expect(error.file, testFile);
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

/// The app's real asset bundle, limited to [models] of the default asset
/// folder: other model files behave as if they were not bundled. It has no
/// asset manifest, so the provider checks each file by loading it.
class _SubsetBundle extends CachingAssetBundle {
  _SubsetBundle(this.models);

  static const String _folder = 'assets/face_detection_tflite/models/';

  final Set<String> models;
  final List<String> served = [];

  @override
  Future<ByteData> load(String key) async {
    if (key.startsWith(_folder)) {
      final name = key.substring(_folder.length);
      if (models.contains(name)) {
        served.add(name);
        return rootBundle.load(key);
      }
    }
    throw FlutterError('Unable to load asset: "$key".');
  }
}

/// A real HTTP client that records the URLs it requests.
class _CountingClient extends http.BaseClient {
  final http.Client _inner = http.Client();
  final List<Uri> urls = [];

  int get requests => urls.length;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) {
    urls.add(request.url);
    return _inner.send(request);
  }

  @override
  void close() => _inner.close();
}

/// A client that fails every request, to prove a load used no network.
class _ThrowingClient extends http.BaseClient {
  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) =>
      throw StateError('network used for ${request.url}');
}
