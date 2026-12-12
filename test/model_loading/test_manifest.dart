import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_loading_core.dart';

/// A fake [ModelFetcher]: [handler] answers every GET.
class FakeFetcher extends ModelFetcher {
  FakeFetcher(this.handler);

  final Future<ModelFetchResponse> Function(Uri uri) handler;

  @override
  Future<ModelFetchResponse> get(Uri uri) => handler(uri);
}

/// A response with [status] whose body is [bytes], in chunks of [chunkSize]
/// bytes.
ModelFetchResponse fakeResponse(
  List<int> bytes,
  int status, {
  int chunkSize = 1000,
}) => ModelFetchResponse(
  statusCode: status,
  contentLength: bytes.length,
  body: Stream.fromIterable([
    for (var i = 0; i < bytes.length; i += chunkSize)
      bytes.sublist(
        i,
        i + chunkSize > bytes.length ? bytes.length : i + chunkSize,
      ),
  ]),
);

/// What a fetcher throws when there is no response (a refused connection).
class FakeNetworkException implements Exception {
  const FakeNetworkException(this.message, this.uri);

  final String message;
  final Uri? uri;

  @override
  String toString() => 'FakeNetworkException: $message, uri=$uri';
}

/// Deterministic fake model bytes.
Uint8List testBytes(int length, int seed) =>
    Uint8List.fromList(List.generate(length, (i) => (i * seed + 1) & 0xff));

/// The bytes of every test model file.
final Map<String, Uint8List> testFiles = {
  'a.tflite': testBytes(4096, 3),
  'b.tflite': testBytes(2048, 5),
  'gh_only.tflite': testBytes(1024, 7),
  'other.tflite': testBytes(3000, 11),
};

const githubA = 'https://github.example/pkg_a/releases/download/models-test';
const rawA = 'https://raw.example/pkg_a/models-test/assets/models';
const hfA = 'https://hf.example/pkg_a-models/resolve/abc123';
const githubOther =
    'https://github.example/pkg_other/releases/download/models-test';
const rawOther = 'https://raw.example/pkg_other/models-test/assets/models';
const hfOther = 'https://hf.example/pkg_other-models/resolve/def456';

ModelFile _file(
  String name,
  String package,
  List<ModelHost> native,
  List<ModelHost> web, {
  String? bundledDirectory,
}) => ModelFile(
  name: name,
  sizeBytes: testFiles[name]!.length,
  sha256: sha256Hex(testFiles[name]!),
  description: 'Test file $name.',
  package: package,
  version: 'models-test',
  nativeHosts: native,
  webHosts: web,
  bundledDirectory: bundledDirectory,
);

const _ghA = ModelHost(id: 'github', label: 'GitHub', base: githubA);
const _rawA = ModelHost(id: 'github', label: 'GitHub', base: rawA);
const _hfA = ModelHost(id: 'huggingface', label: 'Hugging Face', base: hfA);
const _ghO = ModelHost(id: 'github', label: 'GitHub', base: githubOther);
const _rawO = ModelHost(id: 'github', label: 'GitHub', base: rawOther);
const _hfO = ModelHost(id: 'huggingface', label: 'Hugging Face', base: hfOther);

/// A manifest of package `pkg_a` with three own files (gh_only.tflite is
/// not on Hugging Face) and one file included from `pkg_other`, which is
/// bundled in pkg_other's folder (as the generator writes it).
final ModelManifest testManifest = ModelManifest(
  package: 'pkg_a',
  modelsClass: 'TestModels',
  bundledDirectory: 'assets/pkg_a/models',
  files: [
    _file('a.tflite', 'pkg_a', [_ghA, _hfA], [_rawA, _hfA]),
    _file('b.tflite', 'pkg_a', [_ghA, _hfA], [_rawA, _hfA]),
    _file('gh_only.tflite', 'pkg_a', [_ghA], [_rawA]),
    _file(
      'other.tflite',
      'pkg_other',
      [_ghO, _hfO],
      [_rawO, _hfO],
      bundledDirectory: 'assets/pkg_other/models',
    ),
  ],
  usage: const ModelUsage(
    triggers: ['TestDetector'],
    baseFiles: ['a.tflite'],
    options: [
      ModelOption(
        parameter: 'enableVariant',
        defaultValue: 'true',
        values: {'true': [], 'false': []},
      ),
      ModelOption(
        parameter: 'variant',
        enumType: 'TestVariant',
        defaultValue: 'standard',
        values: {
          'standard': ['b.tflite'],
          'large': ['gh_only.tflite'],
        },
        enabledBy: 'enableVariant',
      ),
    ],
    tokens: {
      'embed': ['other.tflite'],
      'TestVariant.large': ['gh_only.tflite'],
      'TestVariant.values': ['b.tflite', 'gh_only.tflite'],
    },
  ),
);

/// The manifest of `pkg_other` itself, whose own file other.tflite is
/// (the package testManifest borrows it from).
final ModelManifest otherManifest = ModelManifest(
  package: 'pkg_other',
  modelsClass: 'OtherModels',
  bundledDirectory: 'assets/pkg_other/models',
  files: [
    _file('other.tflite', 'pkg_other', [_ghO, _hfO], [_rawO, _hfO]),
  ],
  usage: const ModelUsage(triggers: ['OtherDetector'], baseFiles: []),
);

/// The test package's exception type.
class TestModelException extends ModelException {
  const TestModelException({
    required super.reason,
    required super.file,
    required super.message,
    super.attempts,
  });
}

/// The test package's models class.
class TestModels extends ModelProvider {
  TestModels.bundled({String? directory, AssetBundle? bundle})
    : super.bundled(testManifest, directory: directory, bundle: bundle);

  TestModels.download({
    super.hosts,
    super.allowedModels,
    super.cacheDirectory,
    super.attemptsPerHost,
    super.timeout,
    super.fetcher,
  }) : super.download(testManifest);

  TestModels.bundledThenDownload({
    super.directory,
    super.bundle,
    super.hosts,
    super.allowedModels,
    super.cacheDirectory,
    super.attemptsPerHost,
    super.timeout,
    super.fetcher,
  }) : super.bundledThenDownload(testManifest);

  TestModels.custom(Future<Uint8List> Function(String file) load)
    : super.custom(testManifest, load);

  @override
  TestModelException createException({
    required ModelErrorReason reason,
    required String file,
    required List<ModelAttempt> attempts,
    required String message,
  }) => TestModelException(
    reason: reason,
    file: file,
    attempts: attempts,
    message: message,
  );
}

/// pkg_other's own models class, to check that both packages share one
/// cached copy of other.tflite.
class OtherModels extends ModelProvider {
  OtherModels.download({
    super.hosts,
    super.allowedModels,
    super.cacheDirectory,
    super.attemptsPerHost,
    super.timeout,
    super.fetcher,
  }) : super.download(otherManifest);

  @override
  TestModelException createException({
    required ModelErrorReason reason,
    required String file,
    required List<ModelAttempt> attempts,
    required String message,
  }) => TestModelException(
    reason: reason,
    file: file,
    attempts: attempts,
    message: message,
  );
}

/// An asset bundle holding [assets] (asset key to bytes).
///
/// With [withManifest], it also serves the asset manifest listing them, as a
/// built app does (`AssetManifest.bin`, or `AssetManifest.bin.json` on the
/// web).
class MapAssetBundle extends CachingAssetBundle {
  MapAssetBundle(this.assets, {this.withManifest = true});

  final Map<String, Uint8List> assets;
  final bool withManifest;
  final List<String> loads = [];

  @override
  Future<ByteData> load(String key) async {
    loads.add(key);
    if ((key == 'AssetManifest.bin' || key == 'AssetManifest.bin.json') &&
        withManifest) {
      final manifest = <String, Object>{
        for (final asset in assets.keys)
          asset: [
            {'asset': asset},
          ],
      };
      final binary = const StandardMessageCodec().encodeMessage(manifest)!;
      if (key == 'AssetManifest.bin') return binary;
      final text = json.encode(base64.encode(binary.buffer.asUint8List()));
      return ByteData.sublistView(Uint8List.fromList(utf8.encode(text)));
    }
    final bytes = assets[key];
    if (bytes == null) throw FlutterError('Unable to load asset: "$key".');
    return ByteData.sublistView(bytes);
  }
}
