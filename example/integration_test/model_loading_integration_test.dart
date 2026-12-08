// Generated from the shared model-loading core's integration_test_template.dart
// by gen_wrapper.py --integration-test, then adapted by hand: the detection
// hooks below run a real FaceDetector on the standard sample image.
//
// Run it like the package's other integration tests, for example
//   flutter test integration_test/model_loading_integration_test.dart -d macos
// and on the web with flutter drive and a chromedriver matching Chrome (or,
// without one, `flutter run -d chrome --web-browser-flag=--headless=new
// --target integration_test/model_loading_integration_test.dart`, which
// prints the results). The example app must first run
// `dart run face_detection_tflite:download_models --all` and list the folder
// `assets/face_detection_tflite/models/` under `flutter: assets:` (mode A).

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:integration_test/integration_test.dart';
import 'package:face_detection_tflite/face_detection_tflite.dart';

/// The type of every `loadModelBytes` parameter of the package.
typedef LoadModelBytes = Future<Uint8List> Function(String modelFileName);

/// A model file the standard detection loads. Downloaded at runtime in
/// modes C and D, so it must be in the repository (served on the web).
/// The default [FaceDetectionModel.backCamera] detector loads it.
const String testFile = 'face_detection_back.tflite';

/// A second model file, also in the repository.
const String otherFile = 'face_detection_short_range.tflite';

/// A file published only as a release asset ('' when there is none). On the
/// web the default downloader must refuse it with a clear message. Every
/// face_detection_tflite model is in the repository, so there is none.
const String releaseOnlyFile = '';

/// The model files the example app bundles in mode A. Equal to what the CI
/// step `download_models --all` writes.
final List<String> bundledModels = FaceModelDownloader.modelFiles;

/// The standard sample image of the package's integration tests.
const String sampleImage = 'assets/samples/landmark-ex1.jpg';

/// One detected face, reduced to what [expectEquivalent] compares.
typedef FaceSummary = ({
  double x,
  double y,
  double width,
  double height,
  double score,
  int meshPoints,
  double meshX,
  double meshY,
});

/// Runs the package's standard detection (a default [FaceDetector] in
/// [FaceDetectionMode.full]) on [sampleImage] with [loadModelBytes] (null:
/// the package's default, the shared runtime downloader).
Future<Object?> runDetection(LoadModelBytes? loadModelBytes) async {
  final ByteData data = await rootBundle.load(sampleImage);
  final FaceDetector detector = await FaceDetector.create(
    loadModelBytes: loadModelBytes,
  );
  try {
    final List<Face> faces = await detector.detectFacesFromBytes(
      data.buffer.asUint8List(),
      mode: FaceDetectionMode.full,
    );
    return [
      for (final face in faces)
        (
          x: face.boundingBox.topLeft.x,
          y: face.boundingBox.topLeft.y,
          width: face.boundingBox.width,
          height: face.boundingBox.height,
          score: face.score,
          meshPoints: face.mesh?.points.length ?? 0,
          meshX: face.mesh?.points.first.x ?? 0,
          meshY: face.mesh?.points.first.y ?? 0,
        ),
    ];
  } finally {
    await detector.dispose();
  }
}

/// The models [runDetection] loads; mode B bundles exactly these.
const Set<String> detectionModels = {
  testFile,
  'face_landmark.tflite',
  'iris_landmark.tflite',
  'mobilefacenet.tflite',
  'face_blendshapes.tflite',
};

/// Fails unless [actual] and [expected] are the same detection result: the
/// same number of faces, boxes and the first mesh point within 2 pixels and
/// scores within 0.02 (the same model bytes, so only backend noise).
void expectEquivalent(Object? actual, Object? expected, String mode) {
  expect(actual, isA<List<FaceSummary>>(), reason: mode);
  expect(expected, isA<List<FaceSummary>>(), reason: mode);
  final a = actual! as List<FaceSummary>;
  final e = expected! as List<FaceSummary>;
  expect(a.length, e.length, reason: '$mode: face count');
  for (var i = 0; i < a.length; i++) {
    final at = a[i];
    final ex = e[i];
    expect(at.x, closeTo(ex.x, 2), reason: '$mode: face $i x');
    expect(at.y, closeTo(ex.y, 2), reason: '$mode: face $i y');
    expect(at.width, closeTo(ex.width, 2), reason: '$mode: face $i width');
    expect(at.height, closeTo(ex.height, 2), reason: '$mode: face $i height');
    expect(at.score, closeTo(ex.score, 0.02), reason: '$mode: face $i score');
    expect(at.meshPoints, ex.meshPoints, reason: '$mode: face $i mesh');
    expect(at.meshX, closeTo(ex.meshX, 2), reason: '$mode: face $i mesh x');
    expect(at.meshY, closeTo(ex.meshY, 2), reason: '$mode: face $i mesh y');
  }
}

/// Fails unless [result] matches what the package's existing integration
/// tests hold for [sampleImage] in full mode: at least one face, a positive
/// box inside the image, a score in [0.5, 1] and the 468-point mesh.
void expectBaseline(Object? result) {
  expect(result, isA<List<FaceSummary>>());
  final faces = result! as List<FaceSummary>;
  expect(faces, isNotEmpty);
  for (final face in faces) {
    expect(face.x, greaterThanOrEqualTo(0));
    expect(face.y, greaterThanOrEqualTo(0));
    expect(face.width, greaterThan(0));
    expect(face.height, greaterThan(0));
    expect(face.score, inInclusiveRange(0.5, 1.0));
    expect(face.meshPoints, 468);
  }
}

const Duration _noHang = Duration(minutes: 3);

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  Object? bundledResult;

  group('A: every model bundled at build time', () {
    test('each bundled file loads and matches its SHA-256', () async {
      final loader = FaceModelAssetLoader(verifyChecksum: true);
      for (final name in bundledModels) {
        final bytes = await loader(name).timeout(_noHang);
        expect(bytes, isNotEmpty, reason: name);
      }
    });

    test('detection works with the asset loader', () async {
      bundledResult = await runDetection(
        FaceModelAssetLoader().call,
      ).timeout(_noHang);
      expectBaseline(bundledResult);
    });
  });

  group('B: chosen models bundled, the others absent', () {
    test('detection works with only its own models bundled', () async {
      final bundle = _SubsetBundle(detectionModels);
      final result = await runDetection(
        FaceModelAssetLoader(bundle: bundle).call,
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'B');
      expect(bundle.served, isNotEmpty);
    });

    test('an absent model throws the clear exception, no hang', () async {
      final loader = FaceModelAssetLoader(
        bundle: _SubsetBundle(detectionModels),
      );
      final absent = FaceModelDownloader.modelFiles.firstWhere(
        (name) => !detectionModels.contains(name),
      );
      await _expectMessage(loader(absent), [
        'dart run face_detection_tflite:download_models --models $absent',
        '- assets/face_detection_tflite/models/$absent',
      ]);
    });

    test('the real asset bundle reports a missing file clearly', () async {
      final loader = FaceModelAssetLoader(
        directory: 'assets/face_detection_tflite/not_bundled',
      );
      await _expectMessage(loader(testFile), [
        'no asset "assets/face_detection_tflite/not_bundled/$testFile"',
        '--out assets/face_detection_tflite/not_bundled',
      ]);
    });
  });

  group('C: chosen models downloaded at runtime', () {
    setUp(() => FaceModelDownloader().clearCache());
    tearDown(() => FaceModelDownloader().clearCache());

    test('lazy first use, prefetch, cache, remove and clearCache', () async {
      final events = <String, int>{};
      final client = _CountingClient();
      addTearDown(client.close);
      final downloader = FaceModelDownloader(
        httpClient: client,
        onProgress: (name, received, total) =>
            events[name] = (events[name] ?? 0) + 1,
      );
      expect(await downloader.isCached(testFile), isFalse);
      expect(await downloader.isCached(otherFile), isFalse);

      // Lazily, at first use.
      final first = await downloader(testFile).timeout(_noHang);
      expect(first, isNotEmpty);
      expect(events[testFile], greaterThan(0));
      expect(await downloader.isCached(testFile), isTrue);

      // Whenever the app decides.
      await downloader.prefetch([otherFile]).timeout(_noHang);
      expect(events[otherFile], greaterThan(0));
      expect(await downloader.isCached(otherFile), isTrue);
      final requests = client.requests;

      // Served from the cache: a client that throws is never used.
      final offline = FaceModelDownloader(httpClient: _ThrowingClient());
      expect(await offline(testFile), first);
      expect(await offline(otherFile), isNotEmpty);
      expect(client.requests, requests);

      await downloader.remove(testFile);
      expect(await downloader.isCached(testFile), isFalse);
      expect(await downloader.isCached(otherFile), isTrue);
      await downloader.clearCache();
      expect(await downloader.isCached(otherFile), isFalse);
    });

    test('detection works with the downloader into a fresh cache', () async {
      final result = await runDetection(
        FaceModelDownloader().call,
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'C');
    });

    test('detection works with the default (no loadModelBytes)', () async {
      final result = await runDetection(null).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'default');
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(() => FaceModelDownloader().clearCache());
    tearDown(() => FaceModelDownloader().clearCache());

    test('one bundled, one downloaded, one excluded', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final excluded = FaceModelDownloader.modelFiles
          .where((name) => name != testFile && name != otherFile)
          .firstOrNull;
      final bundle = _SubsetBundle({testFile});
      final loader = FaceModelAssetLoader(
        bundle: bundle,
        fallback: FaceModelDownloader(
          httpClient: client,
          allowedModels: {otherFile},
        ).call,
      );

      expect(await loader(testFile), isNotEmpty);
      expect(client.requests, 0, reason: 'bundled: no download');

      expect(await loader(otherFile).timeout(_noHang), isNotEmpty);
      expect(client.requests, greaterThan(0), reason: 'downloaded');

      final before = client.requests;
      if (excluded != null) {
        await _expectMessage(loader(excluded), [
          'excluded by this app\'s configuration',
        ]);
      } else {
        // Only two model files: exclude the first one in a second setup.
        final strict = FaceModelAssetLoader(
          bundle: _SubsetBundle(const {}),
          fallback: FaceModelDownloader(
            httpClient: client,
            allowedModels: {otherFile},
          ).call,
        );
        await _expectMessage(strict(testFile), [
          'excluded by this app\'s configuration',
        ]);
      }
      expect(client.requests, before, reason: 'excluded: no network');
    });
  });

  group('custom loadModelBytes', () {
    test('detection uses exactly the bytes the app supplies', () async {
      final requested = <String>[];
      final assets = FaceModelAssetLoader();
      Future<Uint8List> custom(String name) {
        requested.add(name);
        return assets(name);
      }

      final result = await runDetection(custom).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'custom');
      expect(requested.toSet(), containsAll(detectionModels));
    });

    test('a failing custom loader surfaces its error', () async {
      Future<Uint8List> broken(String name) =>
          Future.error(StateError('custom loader failed for $name'));
      await expectLater(
        runDetection(broken).timeout(_noHang),
        throwsA(predicate((Object e) => '$e'.contains('custom loader failed'))),
      );
    });
  });

  group('web', () {
    test('a release-only file fails with the clear web message', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      await _expectMessage(
        FaceModelDownloader(httpClient: client)(releaseOnlyFile),
        ['CORS', '--models $releaseOnlyFile'],
      );
      expect(client.requests, 0);
    }, skip: !kIsWeb || releaseOnlyFile.isEmpty);
  });
}

/// Expects [future] to throw a [FaceModelDownloadException] whose
/// text contains every string in [fragments], without hanging.
Future<void> _expectMessage(
  Future<Object?> future,
  List<String> fragments,
) async {
  final Object? error = await future
      .timeout(_noHang)
      .then<Object?>((_) => null, onError: (Object e) => e);
  expect(error, isA<FaceModelDownloadException>());
  for (final fragment in fragments) {
    expect('$error', contains(fragment));
  }
}

/// The app's real asset bundle, limited to [models] of the default asset
/// folder: other model files behave as if they were not bundled.
class _SubsetBundle extends CachingAssetBundle {
  _SubsetBundle(this.models);

  final Set<String> models;
  final List<String> served = [];

  @override
  Future<ByteData> load(String key) {
    const folder = 'assets/face_detection_tflite/models/';
    final name = key.startsWith(folder) ? key.substring(folder.length) : '';
    if (!models.contains(name)) {
      return Future.error(FlutterError('Unable to load asset: "$key".'));
    }
    served.add(name);
    return rootBundle.load(key);
  }
}

/// A real HTTP client that counts the requests it sends.
class _CountingClient extends http.BaseClient {
  final http.Client _inner = http.Client();
  int requests = 0;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) {
    requests++;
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
