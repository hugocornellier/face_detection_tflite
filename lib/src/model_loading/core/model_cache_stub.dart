import 'dart:typed_data';

/// Model cache for platforms that have neither `dart:io` nor
/// `dart:js_interop`. No Flutter platform selects it; it exists so the
/// conditional export in `model_cache.dart` has a default.
class ModelCache {
  /// Always throws [UnsupportedError].
  ModelCache({
    required String packageName,
    required String releaseTag,
    String? directory,
  }) {
    _unsupported();
  }

  /// Returns the cached bytes of [fileName], or null when not cached.
  Future<Uint8List?> read(String fileName) => _unsupported();

  /// Stores [bytes] as [fileName].
  Future<void> write(String fileName, Uint8List bytes) => _unsupported();

  /// Removes [fileName] from the cache, if present.
  Future<void> delete(String fileName) => _unsupported();

  /// The folder the files are stored in.
  Future<String?> directoryPath() => _unsupported();

  /// Removes the files named [fileNames]; every other file stays.
  Future<void> clear(Iterable<String> fileNames) => _unsupported();
}

Never _unsupported() =>
    throw UnsupportedError('No model cache is available on this platform.');
