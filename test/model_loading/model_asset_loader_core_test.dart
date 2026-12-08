import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:face_detection_tflite/src/model_loading/model_asset_loader_core.dart';
import 'package:face_detection_tflite/src/model_loading/model_release.dart';

/// Generic tests of the shared asset loader. Identical in every package;
/// they run on the VM and in Chrome.
void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const packageName = 'model_loading_core_test';
  final modelA = _bytes(4096, 3);
  final modelB = _bytes(2048, 5);
  final release = ModelRelease(
    packageName: packageName,
    classPrefix: 'Test',
    releaseTag: 'models-test',
    releaseBaseUrl: 'https://example.com/releases/download/models-test',
    webBaseUrl: 'https://example.com/raw/models-test/assets/models',
    sha256Sums: {
      'a.tflite': sha256.convert(modelA).toString(),
      'b.tflite': sha256.convert(modelB).toString(),
    },
  );

  late _FakeAssetBundle bundle;
  late List<String> fallbackCalls;

  ModelAssetLoaderCore loader({
    String? directory,
    bool verifyChecksum = false,
    bool withFallback = false,
    AssetBundle? customBundle,
  }) => ModelAssetLoaderCore(
    release,
    exceptionFactory: _TestDownloadException.new,
    directory: directory,
    bundle: customBundle ?? bundle,
    verifyChecksum: verifyChecksum,
    fallback: withFallback
        ? (name) async {
            fallbackCalls.add(name);
            return modelB;
          }
        : null,
  );

  setUp(() {
    bundle = _FakeAssetBundle();
    fallbackCalls = [];
  });

  test('reads <default directory>/<file> from the bundle', () async {
    bundle.assets['assets/$packageName/models/a.tflite'] = modelA;
    final assets = loader();
    expect(assets.directory, 'assets/$packageName/models');
    expect(await assets.load('a.tflite'), modelA);
    expect(bundle.requested, ['assets/$packageName/models/a.tflite']);
  });

  test('a custom directory is used, trailing slash or not', () async {
    bundle.assets['assets/ml/a.tflite'] = modelA;
    expect(await loader(directory: 'assets/ml/').load('a.tflite'), modelA);
    expect(await loader(directory: 'assets/ml').load('a.tflite'), modelA);
  });

  test('a missing file without fallback gives the fixing steps', () async {
    final error = await _failure(loader().load('a.tflite'));
    expect(error.modelFileName, 'a.tflite');
    expect(error.isChecksumMismatch, isFalse);
    expect(error.message, contains('a.tflite'));
    expect(error.message, contains('assets/$packageName/models'));
    expect(
      error.message,
      contains('dart run $packageName:download_models --models a.tflite'),
    );
    expect(error.message, contains('- assets/$packageName/models/a.tflite'));
    expect(error.message, contains('pubspec.yaml'));
    expect(error.message, contains('fallback: TestModelDownloader().call'));
    expect(error.toString(), contains('a.tflite'));
  });

  test('the missing-file command names a custom directory', () async {
    final error = await _failure(
      loader(directory: 'assets/ml').load('b.tflite'),
    );
    expect(
      error.message,
      contains(
        'dart run $packageName:download_models --models b.tflite '
        '--out assets/ml',
      ),
    );
    expect(error.message, contains('- assets/ml/b.tflite'));
  });

  test('a file outside the release explains where to put it', () async {
    final error = await _failure(loader().load('custom.tflite'));
    expect(error.message, contains('assets/$packageName/models/custom.tflite'));
    expect(error.message, isNot(contains('download_models')));
  });

  test('a missing file goes to the fallback', () async {
    bundle.assets['assets/$packageName/models/a.tflite'] = modelA;
    final assets = loader(withFallback: true);
    expect(await assets.load('a.tflite'), modelA);
    expect(await assets.load('b.tflite'), modelB);
    expect(fallbackCalls, ['b.tflite']);
  });

  test('fallback errors reach the caller unchanged', () async {
    final assets = ModelAssetLoaderCore(
      release,
      exceptionFactory: _TestDownloadException.new,
      bundle: bundle,
      fallback: (name) async => throw StateError('offline: $name'),
    );
    await expectLater(assets.load('a.tflite'), throwsStateError);
  });

  test('checksums are not checked by default', () async {
    bundle.assets['assets/$packageName/models/a.tflite'] = modelB;
    expect(await loader().load('a.tflite'), modelB);
  });

  test('verifyChecksum rejects a wrong bundled file', () async {
    bundle.assets['assets/$packageName/models/a.tflite'] = modelB;
    final error = await _failure(loader(verifyChecksum: true).load('a.tflite'));
    expect(error.isChecksumMismatch, isTrue);
    expect(error.message, contains('--force'));
    bundle.assets['assets/$packageName/models/a.tflite'] = modelA;
    expect(await loader(verifyChecksum: true).load('a.tflite'), modelA);
  });

  test('verifyChecksum rejects names outside the release', () async {
    await expectLater(
      loader(verifyChecksum: true).load('custom.tflite'),
      throwsArgumentError,
    );
  });

  test('paths are rejected before the bundle is read', () async {
    for (final name in ['', '.', '..', '../a.tflite', r'x\a.tflite']) {
      await expectLater(loader().load(name), throwsArgumentError, reason: name);
    }
    expect(bundle.requested, isEmpty);
  });

  test('without a bundle, rootBundle is read', () async {
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    final keys = <String>[];
    messenger.setMockMessageHandler('flutter/assets', (message) async {
      keys.add(String.fromCharCodes(message!.buffer.asUint8List()));
      return ByteData.sublistView(modelA);
    });
    addTearDown(() => messenger.setMockMessageHandler('flutter/assets', null));
    final assets = ModelAssetLoaderCore(
      release,
      exceptionFactory: _TestDownloadException.new,
    );
    expect(await assets.load('a.tflite'), modelA);
    expect(keys.single, endsWith('assets/$packageName/models/a.tflite'));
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

/// An in-memory asset bundle that throws like rootBundle for a missing key.
class _FakeAssetBundle extends CachingAssetBundle {
  final Map<String, Uint8List> assets = {};
  final List<String> requested = [];

  @override
  Future<ByteData> load(String key) async {
    requested.add(key);
    final bytes = assets[key];
    if (bytes == null) throw FlutterError('Unable to load asset: "$key".');
    return ByteData.sublistView(bytes);
  }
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
