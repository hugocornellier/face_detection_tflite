/// Where a package gets its model files: the app's bundled assets, a
/// download, both, or the app's own loader.
///
/// Each package exposes a subclass (such as `MyModels`) with the four
/// constructors; its detectors call [ModelProvider.load].
library;

import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'model_cache.dart';
import 'model_errors.dart';
import 'model_fetch.dart';
import 'model_http.dart';
import 'model_manifest.dart';
import 'model_progress.dart';

enum _Mode { bundled, download, bundledThenDownload, custom }

/// Loads a package's model files in one of four modes.
///
/// Subclasses add the package's manifest and exception type.
abstract class ModelProvider {
  /// Reads files from the app's assets only; never uses the network.
  ///
  /// Without [directory], each file comes from its default folder
  /// ([ModelManifest.bundledDirectoryOf]; a file of another package from
  /// that package's folder, then from [ModelManifest.bundledDirectory]).
  /// With [directory], every file comes from that one folder.
  ModelProvider.bundled(this.manifest, {String? directory, AssetBundle? bundle})
    : _mode = _Mode.bundled,
      _directory = directory == null ? null : _trimSlash(directory),
      _bundle = bundle,
      _hosts = null,
      allowedModels = null,
      _cacheDirectory = null,
      _downloader = null,
      _custom = null;

  /// Downloads files on first use and caches them.
  ///
  /// [hosts] replace the default hosts (spread the package's `defaultHosts`
  /// to keep them as fallbacks). [allowedModels], when given, is the only
  /// set of files this provider ever downloads; any other file fails with
  /// [ModelErrorReason.notAllowed] without touching the network. [fetcher]
  /// performs every HTTP GET (default: [ModelFetcher.platform], `dart:io`
  /// natively and the browser's `fetch` on the web).
  ModelProvider.download(
    this.manifest, {
    List<String>? hosts,
    Set<String>? allowedModels,
    String? cacheDirectory,
    int attemptsPerHost = 3,
    Duration timeout = const Duration(seconds: 30),
    ModelFetcher? fetcher,
  }) : _mode = _Mode.download,
       _directory = null,
       _bundle = null,
       _hosts = hosts == null ? null : List.unmodifiable(hosts),
       allowedModels = _checkAllowed(manifest, allowedModels),
       _cacheDirectory = cacheDirectory,
       _downloader = ModelDownloader(
         fetcher: fetcher,
         attemptsPerHost: attemptsPerHost,
         timeout: timeout,
         retryDelay: debugRetryDelay,
       ),
       _custom = null;

  /// Uses the bundled copy of a file when the app has one, and downloads
  /// the others (only those in [allowedModels], when given). [directory]
  /// works as in [ModelProvider.bundled].
  ModelProvider.bundledThenDownload(
    this.manifest, {
    String? directory,
    AssetBundle? bundle,
    List<String>? hosts,
    Set<String>? allowedModels,
    String? cacheDirectory,
    int attemptsPerHost = 3,
    Duration timeout = const Duration(seconds: 30),
    ModelFetcher? fetcher,
  }) : _mode = _Mode.bundledThenDownload,
       _directory = directory == null ? null : _trimSlash(directory),
       _bundle = bundle,
       _hosts = hosts == null ? null : List.unmodifiable(hosts),
       allowedModels = _checkAllowed(manifest, allowedModels),
       _cacheDirectory = cacheDirectory,
       _downloader = ModelDownloader(
         fetcher: fetcher,
         attemptsPerHost: attemptsPerHost,
         timeout: timeout,
         retryDelay: debugRetryDelay,
       ),
       _custom = null;

  /// Gets every file from [load] (the app's own storage, authentication or
  /// server). The bytes are used as returned.
  ModelProvider.custom(
    this.manifest,
    Future<Uint8List> Function(String file) load,
  ) : _mode = _Mode.custom,
      _directory = null,
      _bundle = null,
      _hosts = null,
      allowedModels = null,
      _cacheDirectory = null,
      _downloader = null,
      _custom = load;

  /// The wait before the first retry at a host (then doubled). Tests may
  /// shorten it before creating a provider.
  @visibleForTesting
  static Duration debugRetryDelay = const Duration(seconds: 1);

  /// The package's files and hosts.
  final ModelManifest manifest;

  /// The only files this provider downloads, or null for all of them.
  final Set<String>? allowedModels;

  final _Mode _mode;

  /// The one folder every bundled file comes from, or null for each file's
  /// default folder.
  final String? _directory;
  final AssetBundle? _bundle;
  final List<String>? _hosts;
  final String? _cacheDirectory;
  final ModelDownloader? _downloader;
  final Future<Uint8List> Function(String file)? _custom;

  final Map<String, ModelCache> _caches = {};
  final Map<String, Future<Uint8List>> _inFlight = {};

  AssetBundle get _assets => _bundle ?? rootBundle;

  bool get _downloads =>
      _mode == _Mode.download || _mode == _Mode.bundledThenDownload;

  bool get _hasBundle =>
      _mode == _Mode.bundled || _mode == _Mode.bundledThenDownload;

  /// Creates the package's exception type.
  @protected
  ModelException createException({
    required ModelErrorReason reason,
    required String file,
    required List<ModelAttempt> attempts,
    required String message,
  });

  /// The URLs this provider tries for [file], in order (none for the
  /// bundled and custom modes).
  List<ModelSource> sourcesFor(String file) => _downloads
      ? manifest.sources(file, web: kIsWeb, hosts: _hosts)
      : const [];

  /// Returns the bytes of [file]. Called by the package's detectors.
  ///
  /// Throws the package's model exception when the file cannot be loaded,
  /// and [ArgumentError] for a file the package does not have.
  Future<Uint8List> load(String file) async {
    final entry = manifest.require(file);
    switch (_mode) {
      case _Mode.custom:
        return _custom!(file);
      case _Mode.bundled:
        final bytes = await _loadBundled(file);
        if (bytes != null) return bytes;
        throw _notBundled(file);
      case _Mode.bundledThenDownload:
        final bytes = await _loadBundled(file);
        if (bytes != null) return bytes;
        return _loadDownloaded(entry, bundledFirst: true);
      case _Mode.download:
        return _loadDownloaded(entry, bundledFirst: false);
    }
  }

  /// The files among [files] that are neither bundled nor cached, so
  /// [load] would download them (or fail, in the bundled mode). Always
  /// empty in the custom mode. Never uses the network.
  Future<List<String>> missing(Iterable<String> files) async {
    final names = _checkNames(files);
    final result = <String>[];
    for (final name in names) {
      if (!await isAvailable(name)) result.add(name);
    }
    return result;
  }

  /// Makes [files] available without loading them into a detector:
  /// downloads and caches those that are [missing], reporting the overall
  /// progress to [onProgress].
  ///
  /// Every file is checked first: an excluded file fails with
  /// [ModelErrorReason.notAllowed] and, in the bundled mode, a missing file
  /// with [ModelErrorReason.notBundled], before anything is downloaded.
  /// [onProgress] always receives a last event with a fraction of 1.0 on
  /// success.
  Future<void> download(
    Iterable<String> files, {
    ModelDownloadProgressCallback? onProgress,
  }) async {
    final names = _checkNames(files);
    final todo = await missing(names);
    for (final name in todo) {
      if (_mode == _Mode.bundled) throw _notBundled(name);
      if (!_isAllowed(name)) throw _notAllowed(name, bundledFirst: _hasBundle);
    }
    final total = todo.fold<int>(
      0,
      (sum, name) => sum + manifest.require(name).sizeBytes,
    );
    if (todo.isEmpty) {
      onProgress?.call(
        ModelDownloadProgress(
          file: names.isEmpty ? '' : names.last,
          fileIndex: 0,
          fileCount: 0,
          fileBytes: 0,
          fileTotal: 0,
          bytes: 0,
          totalBytes: 0,
        ),
      );
      return;
    }
    var done = 0;
    for (var i = 0; i < todo.length; i++) {
      final entry = manifest.require(todo[i]);
      final size = entry.sizeBytes;
      void report(int received) {
        final fileBytes = received > size ? size : received;
        onProgress?.call(
          ModelDownloadProgress(
            file: entry.name,
            fileIndex: i,
            fileCount: todo.length,
            fileBytes: fileBytes,
            fileTotal: size,
            bytes: done + fileBytes,
            totalBytes: total,
          ),
        );
      }

      await _loadDownloaded(
        entry,
        bundledFirst: _hasBundle,
        onBytes: onProgress == null ? null : report,
      );
      report(size);
      done += size;
    }
  }

  /// Whether [file] is available without the network: bundled (bundled
  /// modes) or in the cache with the right SHA-256 (download modes).
  /// Always true in the custom mode.
  Future<bool> isAvailable(String file) async {
    final entry = manifest.require(file);
    if (_mode == _Mode.custom) return true;
    if (_hasBundle && await _isBundled(file)) return true;
    if (!_downloads) return false;
    return await _readCache(entry) != null;
  }

  /// Removes the cached copy of [file], if any. Bundled files are never
  /// removed.
  Future<void> remove(String file) async {
    final entry = manifest.require(file);
    if (!_downloads) return;
    await _cacheOf(entry).delete(file);
  }

  /// Removes the cached copies of this package's own model files, and any
  /// partial download of them left by a crash.
  ///
  /// Nothing else is ever deleted: not the other files of a folder passed
  /// as `cacheDirectory:` (it may be the app's own folder), not the files
  /// this package uses from another package (that package and the app may
  /// still need them; [remove] deletes one by name), and never a bundled
  /// file.
  Future<void> clearCache() async {
    if (!_downloads) return;
    final own = <ModelCache, List<String>>{};
    for (final entry in manifest.files) {
      if (entry.package != manifest.package) continue;
      own.putIfAbsent(_cacheOf(entry), () => []).add(entry.name);
    }
    for (final MapEntry(key: cache, value: names) in own.entries) {
      await cache.clear(names);
    }
  }

  /// The folder [file] is cached in (null on the web, which uses Cache
  /// Storage, and in the bundled and custom modes).
  @visibleForTesting
  Future<String?> debugCacheDirectory(String file) async {
    final entry = manifest.require(file);
    if (!_downloads) return null;
    return _cacheOf(entry).directoryPath();
  }

  Future<Uint8List> _loadDownloaded(
    ModelFile entry, {
    required bool bundledFirst,
    void Function(int received)? onBytes,
  }) {
    final name = entry.name;
    if (!_isAllowed(name)) {
      return Future.error(_notAllowed(name, bundledFirst: bundledFirst));
    }
    final pending = _inFlight[name];
    if (pending != null) return pending;
    final future = _fetchAndCache(entry, bundledFirst, onBytes);
    _inFlight[name] = future;
    // A block body on purpose: returning the removed future from the
    // callback would make whenComplete wait for itself forever.
    future.whenComplete(() {
      _inFlight.remove(name);
    }).ignore();
    return future;
  }

  Future<Uint8List> _fetchAndCache(
    ModelFile entry,
    bool bundledFirst,
    void Function(int received)? onBytes,
  ) async {
    final name = entry.name;
    final cached = await _readCache(entry);
    if (cached != null) return cached;
    final prefix = [if (bundledFirst) ..._bundleAttempts(name)];
    final Uint8List bytes;
    try {
      bytes = await _downloader!.fetch(
        entry,
        sourcesFor(name),
        onBytes: onBytes,
      );
    } on ModelFetchFailure catch (failure) {
      final attempts = List<ModelAttempt>.unmodifiable([
        ...prefix,
        ...failure.attempts,
      ]);
      final reason = failure.reason;
      throw createException(
        reason: reason,
        file: name,
        attempts: attempts,
        message: _downloadMessage(name, reason, attempts),
      );
    }
    try {
      await _cacheOf(entry).write(name, bytes);
    } catch (e) {
      final attempts = List<ModelAttempt>.unmodifiable([
        ...prefix,
        ModelAttempt(
          host: 'cache',
          reason: ModelErrorReason.cacheWriteFailed,
          detail: '$e',
        ),
      ]);
      throw createException(
        reason: ModelErrorReason.cacheWriteFailed,
        file: name,
        attempts: attempts,
        message:
            '$name: downloaded and verified, but it could not be stored in '
            'the cache: $e\n'
            'Free some storage, or pass a writable folder as cacheDirectory: '
            'to ${manifest.modelsClass}.download() or '
            '${manifest.modelsClass}.bundledThenDownload().',
      );
    }
    return bytes;
  }

  Future<Uint8List?> _readCache(ModelFile entry) async {
    final cache = _cacheOf(entry);
    final Uint8List? bytes;
    try {
      bytes = await cache.read(entry.name);
    } catch (_) {
      return null;
    }
    if (bytes == null) return null;
    if (bytes.length != entry.sizeBytes ||
        sha256Hex(bytes) != entry.sha256.toLowerCase()) {
      try {
        await cache.delete(entry.name);
      } catch (_) {
        // The next successful download overwrites the entry anyway.
      }
      return null;
    }
    return bytes;
  }

  ModelCache _cacheOf(ModelFile entry) {
    final custom = _cacheDirectory;
    final key = custom ?? '${entry.package}/${entry.version}';
    return _caches.putIfAbsent(
      key,
      () => ModelCache(
        packageName: entry.package,
        releaseTag: entry.version,
        directory: custom,
      ),
    );
  }

  /// The folders a bundled [file] is looked for in, in order: [_directory]
  /// alone when set, else the file's default folder and then the package's
  /// own folder.
  List<String> _bundleFolders(String file) {
    final directory = _directory;
    if (directory != null) return [directory];
    final primary = manifest.bundledDirectoryOf(file);
    return [
      primary,
      if (primary != manifest.bundledDirectory) manifest.bundledDirectory,
    ];
  }

  List<ModelAttempt> _bundleAttempts(String file) => [
    for (final folder in _bundleFolders(file))
      ModelAttempt(
        host: 'bundle',
        reason: ModelErrorReason.notBundled,
        detail: '$folder/$file is not in the app bundle.',
      ),
  ];

  Future<Uint8List?> _loadBundled(String file) async {
    for (final folder in _bundleFolders(file)) {
      final bytes = await _loadAsset('$folder/$file');
      if (bytes != null) return bytes;
    }
    return null;
  }

  Future<Uint8List?> _loadAsset(String path) async {
    final ByteData data;
    try {
      data = await _assets.load(path);
    } catch (_) {
      return null;
    }
    if (data.lengthInBytes == 0) return null;
    return data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
  }

  Set<String>? _bundledAssets;
  bool _bundledAssetsLoaded = false;

  Future<bool> _isBundled(String file) async {
    if (!_bundledAssetsLoaded) {
      _bundledAssetsLoaded = true;
      try {
        final assetManifest = await AssetManifest.loadFromAssetBundle(_assets);
        _bundledAssets = assetManifest.listAssets().toSet();
      } catch (_) {
        _bundledAssets = null;
      }
    }
    final listed = _bundledAssets;
    if (listed != null) {
      return _bundleFolders(file).any((f) => listed.contains('$f/$file'));
    }
    return await _loadBundled(file) != null;
  }

  bool _isAllowed(String file) => allowedModels?.contains(file) ?? true;

  List<String> _checkNames(Iterable<String> files) {
    final names = <String>[];
    for (final name in files) {
      manifest.require(name);
      if (!names.contains(name)) names.add(name);
    }
    return names;
  }

  ModelException _notBundled(String file) {
    final folders = _bundleFolders(file);
    final folder = folders.first;
    // download_models writes the file to its default folder unless told
    // otherwise with --out.
    final defaultDirectory = folder == manifest.bundledDirectoryOf(file);
    final owner = manifest.require(file).package;
    final shared = defaultDirectory && owner != manifest.package
        ? '\n$file is a file of $owner, so $folder/ is shared with that '
              'package: an app that uses both bundles the file once.'
        : '';
    final where = folders.length == 1
        ? '$folder/$file is not'
        : 'neither ${folders.map((f) => '$f/$file').join(' nor ')} is';
    return createException(
      reason: ModelErrorReason.notBundled,
      file: file,
      attempts: List.unmodifiable(_bundleAttempts(file)),
      message:
          '$file: no bundled copy ($where an asset of this app).\n'
          'Bundle it: run `${manifest.downloadCommand([file])}'
          '${defaultDirectory ? '' : ' --out $folder'}` in the app '
          'folder (or `dart run ${manifest.package}:download_models` to '
          'bundle every file your code uses), make sure pubspec.yaml lists '
          'the folder under flutter: assets:\n'
          '    - $folder/\n'
          'then rebuild the app (a hot reload does not add assets). Or '
          'download it at run time with ${manifest.modelsClass}.download() '
          'or ${manifest.modelsClass}.bundledThenDownload().$shared',
    );
  }

  ModelException _notAllowed(String file, {required bool bundledFirst}) {
    final attempts = [
      if (bundledFirst) ..._bundleAttempts(file),
      ModelAttempt(
        host: 'allowedModels',
        reason: ModelErrorReason.notAllowed,
        detail: '$file is not in allowedModels.',
      ),
    ];
    return createException(
      reason: ModelErrorReason.notAllowed,
      file: file,
      attempts: List.unmodifiable(attempts),
      message:
          '$file: ${bundledFirst ? 'no bundled copy, and it is ' : ''}'
          'excluded by this app (not in allowedModels), so it is never '
          'downloaded.\n'
          'Add it to allowedModels, bundle it with '
          '`${manifest.downloadCommand([file])}`, or use an option that '
          'does not need it.',
    );
  }

  String _downloadMessage(
    String file,
    ModelErrorReason reason,
    List<ModelAttempt> attempts,
  ) {
    final summary = summarizeAttempts(attempts);
    final bundle =
        'To avoid the network, bundle it: `${manifest.downloadCommand([file])}` '
        'and use ${manifest.modelsClass}.bundled().';
    final String fix;
    switch (reason) {
      case ModelErrorReason.offline || ModelErrorReason.timeout:
        fix = kIsWeb
            ? 'Check that the browser is online and that every host sends '
                  'CORS headers (GitHub release downloads do not; '
                  '${manifest.modelsClass}.defaultHosts on the web do). '
                  '$bundle'
            : 'Check that the device is online. Android release builds '
                  'need <uses-permission '
                  'android:name="android.permission.INTERNET"/> in '
                  'AndroidManifest.xml; macOS apps need the '
                  'com.apple.security.network.client entitlement in '
                  'DebugProfile.entitlements and Release.entitlements. '
                  '$bundle';
      case ModelErrorReason.checksumMismatch:
        fix =
            'A host served bytes whose SHA-256 differs from the one this '
            'version of ${manifest.package} expects (a wrong, stale or '
            'corrupted mirror, or a captive portal). Check your hosts. '
            '$bundle';
      case ModelErrorReason.notFound:
        fix =
            'No host has the file. If you set hosts, check that each one '
            'serves <host>/$file, or keep the defaults by spreading '
            '${manifest.modelsClass}.defaultHosts. $bundle';
      default:
        fix = 'The hosts answered with errors; try again later. $bundle';
    }
    return '$file: $summary.\n$fix';
  }

  static String _trimSlash(String directory) =>
      directory.replaceFirst(RegExp(r'/+$'), '');

  static Set<String>? _checkAllowed(
    ModelManifest manifest,
    Set<String>? allowed,
  ) {
    if (allowed == null) return null;
    for (final name in allowed) {
      if (manifest.file(name) == null) {
        throw ArgumentError.value(
          name,
          'allowedModels',
          'Not a model file of ${manifest.package}. Known files: '
              '${manifest.files.map((f) => f.name).join(', ')}',
        );
      }
    }
    return Set.unmodifiable(allowed);
  }
}
