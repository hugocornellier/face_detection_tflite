import 'package:flutter/services.dart';

import 'model_downloader_core.dart';
import 'model_fetch.dart';
import 'model_release.dart';

/// Package-agnostic engine behind each package's public model asset loader.
///
/// Loads model files that the app bundled in its own assets, for example
/// with the package's `download_models` command.
class ModelAssetLoaderCore {
  /// Creates a loader that reads `<directory>/<file>` from [bundle].
  ///
  /// A null [directory] selects [ModelRelease.defaultAssetDirectory]; a
  /// null [bundle] selects `rootBundle` at load time. A file missing from
  /// the bundle is passed to [fallback] when set. With [verifyChecksum],
  /// files are checked against [ModelRelease.sha256Sums].
  ModelAssetLoaderCore(
    this.release, {
    required this.exceptionFactory,
    String? directory,
    AssetBundle? bundle,
    this.fallback,
    this.verifyChecksum = false,
  }) : directory = _withoutTrailingSlash(
         directory ?? release.defaultAssetDirectory,
       ),
       _bundle = bundle;

  /// The package's model release.
  final ModelRelease release;

  /// Creates the exception thrown when a file is missing or invalid.
  final ModelDownloadExceptionFactory exceptionFactory;

  /// The asset folder the files are read from, without a trailing slash.
  final String directory;

  /// Loads files that are not in the bundle, or null to throw instead.
  final Future<Uint8List> Function(String modelFileName)? fallback;

  /// Whether bundled files are checked against [ModelRelease.sha256Sums].
  final bool verifyChecksum;

  final AssetBundle? _bundle;

  /// Returns the bytes of [modelFileName].
  Future<Uint8List> load(String modelFileName) async {
    checkModelFileName(modelFileName);
    final String? expected;
    if (verifyChecksum) {
      expected = release.sha256Sums[modelFileName];
      if (expected == null) {
        throw ArgumentError.value(
          modelFileName,
          'modelFileName',
          'Not a model file of the ${release.releaseTag} release of '
              '${release.packageName}, so it cannot be verified. Pass '
              'verifyChecksum: false to load other files',
        );
      }
    } else {
      expected = null;
    }

    final key = '$directory/$modelFileName';
    final ByteData data;
    try {
      data = await (_bundle ?? rootBundle).load(key);
    } catch (_) {
      // Flutter reports a missing asset with a FlutterError (an Error, not
      // an Exception), so every failure counts as "not bundled".
      final fallback = this.fallback;
      if (fallback != null) return fallback(modelFileName);
      throw exceptionFactory(
        modelFileName: modelFileName,
        message: _missingMessage(modelFileName, key),
      );
    }
    final bytes = data.buffer.asUint8List(
      data.offsetInBytes,
      data.lengthInBytes,
    );
    if (expected != null) {
      final actual = sha256Hex(bytes);
      if (actual != expected.toLowerCase()) {
        throw exceptionFactory(
          modelFileName: modelFileName,
          isChecksumMismatch: true,
          message:
              'The bundled asset $key does not match the '
              '${release.releaseTag} release: SHA-256 is $actual, expected '
              '$expected. Download it again with '
              '`${release.downloadCommand([modelFileName], directory: directory)} '
              '--force`.',
        );
      }
    }
    return bytes;
  }

  String _missingMessage(String modelFileName, String key) {
    final inRelease = release.sha256Sums.containsKey(modelFileName);
    final bundle = inRelease
        ? 'run `${release.downloadCommand([modelFileName], directory: directory)}` '
              'in the app\'s root folder, then '
        : 'put the file at $key in the app\'s root folder, then ';
    return 'The model $modelFileName is not in the app\'s assets: no asset '
        '"$key" (asset folder $directory). To bundle it, ${bundle}list it in '
        'the app\'s pubspec.yaml under `flutter: assets:` as '
        '`- $key` (or the whole folder: `- $directory/`) and rebuild the '
        'app. To download missing models at runtime instead, pass '
        '`fallback: ${release.downloaderClassName}().call` to '
        '${release.assetLoaderClassName}.';
  }

  static String _withoutTrailingSlash(String path) =>
      path.endsWith('/') ? path.substring(0, path.length - 1) : path;
}
