import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

import 'model_cache.dart';
import 'model_fetch.dart';
import 'model_release.dart';

/// Builds the package-specific exception that the shared loaders throw.
///
/// Each package passes the constructor tear-off of its public exception
/// class, so callers only ever see that package's exception type.
typedef ModelDownloadExceptionFactory =
    Exception Function({
      required String modelFileName,
      required String message,
      Uri? uri,
      int? statusCode,
      bool isChecksumMismatch,
    });

/// Package-agnostic engine behind each package's public model downloader.
///
/// Resolves a model file's bytes from the download cache, or else from the
/// network. Downloads are retried, verified against
/// [ModelRelease.sha256Sums] and written to the cache atomically before the
/// bytes are returned.
class ModelDownloaderCore {
  /// Creates a downloader for the package described by [release].
  ///
  /// A null [baseUrl] selects [ModelRelease.releaseBaseUrl] on native
  /// platforms and [ModelRelease.webBaseUrl] on the web. [cacheDirectory] is
  /// ignored on the web. An injected [httpClient] is never closed.
  /// [allowedModels] (null: every file) limits which files may be loaded;
  /// with [verifyChecksum] each of them must be in [ModelRelease.sha256Sums].
  ModelDownloaderCore(
    this.release, {
    required this.exceptionFactory,
    String? baseUrl,
    this.verifyChecksum = true,
    ModelDownloadProgressCallback? onProgress,
    http.Client? httpClient,
    String? cacheDirectory,
    int maxAttempts = 3,
    Duration timeout = const Duration(seconds: 30),
    Duration retryDelay = const Duration(seconds: 1),
    Set<String>? allowedModels,
  }) : baseUrl = _withoutTrailingSlash(
         baseUrl ?? (kIsWeb ? release.webBaseUrl : release.releaseBaseUrl),
       ),
       allowedModels = allowedModels == null
           ? null
           : Set.unmodifiable(allowedModels),
       _fetcher = ModelFetcher(
         httpClient: httpClient,
         maxAttempts: maxAttempts,
         timeout: timeout,
         retryDelay: retryDelay,
         onProgress: onProgress,
       ),
       _cache = ModelCache(
         packageName: release.packageName,
         releaseTag: release.releaseTag,
         directory: cacheDirectory,
       ) {
    for (final name in this.allowedModels ?? const <String>{}) {
      checkModelFileName(name);
      if (verifyChecksum && !release.sha256Sums.containsKey(name)) {
        throw ArgumentError.value(
          name,
          'allowedModels',
          'Not a model file of the ${release.releaseTag} release of '
              '${release.packageName}',
        );
      }
    }
  }

  /// The package's model release.
  final ModelRelease release;

  /// Creates the exception thrown for every download or cache failure.
  final ModelDownloadExceptionFactory exceptionFactory;

  /// The URL that model files are downloaded from, without a trailing slash.
  final String baseUrl;

  /// Whether downloads and cache hits are checked against
  /// [ModelRelease.sha256Sums].
  final bool verifyChecksum;

  /// The files this downloader may load, or null for every file.
  final Set<String>? allowedModels;

  final ModelFetcher _fetcher;
  final ModelCache _cache;
  final Map<String, Future<Uint8List>> _inFlight = {};

  /// The files that [prefetch] fetches by default: [allowedModels], or else
  /// every file of the release, sorted. On the web with the default base
  /// URL, files that exist only as release assets are left out.
  List<String> get defaultPrefetchFiles {
    final names = (allowedModels ?? release.sha256Sums.keys).toList()..sort();
    if (!_onWebDefaultUrl) return names;
    return [
      for (final name in names)
        if (!release.releaseOnlyFiles.contains(name)) name,
    ];
  }

  bool get _onWebDefaultUrl =>
      kIsWeb && baseUrl == _withoutTrailingSlash(release.webBaseUrl);

  /// Returns the bytes of [modelFileName].
  ///
  /// Concurrent calls for the same file share one result.
  Future<Uint8List> load(String modelFileName) {
    final pending = _inFlight[modelFileName];
    if (pending != null) return pending;
    final future = _resolve(modelFileName);
    _inFlight[modelFileName] = future;
    // A block body on purpose: returning the removed future from the
    // callback would make whenComplete wait for itself forever.
    future.whenComplete(() {
      _inFlight.remove(modelFileName);
    }).ignore();
    return future;
  }

  /// Whether [modelFileName] is in the download cache with valid content.
  ///
  /// A cache entry that fails verification is deleted and reported as not
  /// cached.
  Future<bool> isCached(String modelFileName) async {
    final expected = _expectedSha256(modelFileName);
    return await _readCache(modelFileName, expected) != null;
  }

  /// Makes every file in [modelFileNames] (default: [defaultPrefetchFiles])
  /// available without network access.
  ///
  /// Files are fetched one after another. All names are checked before any
  /// work starts.
  Future<void> prefetch([Iterable<String>? modelFileNames]) async {
    final names = modelFileNames?.toList() ?? defaultPrefetchFiles;
    for (final name in names) {
      _expectedSha256(name);
      _checkAllowed(name);
    }
    for (final name in names) {
      await load(name);
    }
  }

  /// Deletes [modelFileName] from the download cache, if present.
  Future<void> remove(String modelFileName) async {
    _expectedSha256(modelFileName);
    await _cache.delete(modelFileName);
  }

  /// Deletes every file in the download cache.
  Future<void> clearCache() => _cache.clear();

  Future<Uint8List> _resolve(String modelFileName) async {
    final expected = _expectedSha256(modelFileName);
    _checkAllowed(modelFileName);
    final cached = await _readCache(modelFileName, expected);
    if (cached != null) return cached;
    final bytes = await _download(modelFileName, expected);
    try {
      await _cache.write(modelFileName, bytes);
    } on Exception catch (e) {
      throw exceptionFactory(
        modelFileName: modelFileName,
        message:
            'The download was verified but could not be written to the '
            'cache: $e',
      );
    }
    return bytes;
  }

  /// Validates [modelFileName] and returns its expected SHA-256, or null
  /// when it is not to be verified.
  String? _expectedSha256(String modelFileName) {
    checkModelFileName(modelFileName);
    if (!verifyChecksum) return null;
    final expected = release.sha256Sums[modelFileName];
    if (expected == null) {
      throw ArgumentError.value(
        modelFileName,
        'modelFileName',
        'Not a model file of the ${release.releaseTag} release of '
            '${release.packageName}. To load other files from a custom '
            'host, pass verifyChecksum: false',
      );
    }
    return expected.toLowerCase();
  }

  void _checkAllowed(String modelFileName) {
    final allowed = allowedModels;
    if (allowed == null || allowed.contains(modelFileName)) return;
    throw exceptionFactory(
      modelFileName: modelFileName,
      message:
          '$modelFileName is excluded by this app\'s configuration: it is not '
          'in the allowedModels of this ${release.downloaderClassName}, so it '
          'is never downloaded. Add it to allowedModels, bundle it with '
          '`${release.downloadCommand([modelFileName])}`, or use a model '
          'option that does not need it.',
    );
  }

  Future<Uint8List?> _readCache(String modelFileName, String? expected) async {
    final Uint8List? bytes;
    try {
      bytes = await _cache.read(modelFileName);
    } on Exception {
      return null;
    }
    if (bytes == null) return null;
    if (bytes.isEmpty || (expected != null && sha256Hex(bytes) != expected)) {
      try {
        await _cache.delete(modelFileName);
      } on Exception {
        // The next successful download overwrites the entry anyway.
      }
      return null;
    }
    return bytes;
  }

  Future<Uint8List> _download(String modelFileName, String? expected) async {
    final uri = Uri.parse('$baseUrl/${Uri.encodeComponent(modelFileName)}');
    if (_onWebDefaultUrl && release.releaseOnlyFiles.contains(modelFileName)) {
      throw exceptionFactory(
        modelFileName: modelFileName,
        uri: uri,
        message:
            '$modelFileName is published only as an asset of the '
            '${release.releaseTag} GitHub release, and browsers cannot '
            'download GitHub release assets (they are served without CORS '
            'headers). Host the file on a server that allows cross-origin '
            'requests and pass that folder as baseUrl, or bundle it with '
            '`${release.downloadCommand([modelFileName])}` and load it with '
            '`loadModelBytes: ${release.assetLoaderClassName}().call`.',
      );
    }
    try {
      return await _fetcher.fetch(modelFileName, uri, expectedSha256: expected);
    } on ModelFetchFailure catch (failure) {
      throw exceptionFactory(
        modelFileName: modelFileName,
        uri: failure.uri,
        statusCode: failure.statusCode,
        isChecksumMismatch: failure.isChecksumMismatch,
        message: failure.isNetworkError
            ? '${failure.message} ${_networkAdvice(modelFileName)}'
            : failure.message,
      );
    }
  }

  String _networkAdvice(String modelFileName) {
    final offline =
        'To work offline instead, bundle the model at build time with '
        '`${release.downloadCommand([modelFileName])}` and load it with '
        '`loadModelBytes: ${release.assetLoaderClassName}().call`.';
    if (kIsWeb) {
      return 'Check that the browser is online and that $baseUrl allows '
          'cross-origin requests (CORS). $offline';
    }
    return 'Check that the device is online. The app also needs network '
        'access: on Android, <uses-permission '
        'android:name="android.permission.INTERNET"/> in '
        'android/app/src/main/AndroidManifest.xml (release builds); on macOS, '
        'the com.apple.security.network.client entitlement in both '
        'macos/Runner/DebugProfile.entitlements and '
        'macos/Runner/Release.entitlements. $offline';
  }

  static String _withoutTrailingSlash(String url) =>
      url.endsWith('/') ? url.substring(0, url.length - 1) : url;
}
