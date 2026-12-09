import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:path_provider/path_provider.dart';

/// File-system model cache for Android, iOS, macOS, Linux and Windows.
///
/// Files live in [directory] when given, otherwise in
/// `<application support directory>/<packageName>/<releaseTag>/`.
class ModelCache {
  /// Creates a cache. Nothing touches the disk until the first operation.
  ModelCache({
    required this.packageName,
    required this.releaseTag,
    String? directory,
  }) : _customDirectory = directory;

  /// The Dart package whose models are cached.
  final String packageName;

  /// The release tag the cached files belong to.
  final String releaseTag;

  final String? _customDirectory;
  Future<Directory>? _directory;

  static final Random _random = Random();

  /// Returns the cached bytes of [fileName], or null when not cached.
  Future<Uint8List?> read(String fileName) async {
    try {
      return await (await _file(fileName)).readAsBytes();
    } on PathNotFoundException {
      return null;
    }
  }

  /// Stores [bytes] as [fileName].
  ///
  /// The bytes go to a uniquely named `.part` file that is then renamed into
  /// place, so a crash never leaves a truncated file under the final name and
  /// two processes writing the same file never share a `.part` file.
  Future<void> write(String fileName, Uint8List bytes) async {
    final directory = await _resolveDirectory();
    await directory.create(recursive: true);
    final target = await _file(fileName);
    final suffix = _random.nextInt(1 << 32).toRadixString(16);
    final part = File('${target.path}.$pid.$suffix.part');
    try {
      await part.writeAsBytes(bytes, flush: true);
      await part.rename(target.path);
    } on FileSystemException {
      if (await part.exists()) await part.delete();
      // Another writer may have renamed its copy into place first.
      if (!await target.exists()) rethrow;
    }
  }

  /// Removes [fileName] from the cache, if present.
  Future<void> delete(String fileName) async {
    try {
      await (await _file(fileName)).delete();
    } on PathNotFoundException {
      // Already gone.
    }
  }

  /// Removes every file (including leftover `.part` files) from the cache
  /// directory. Subdirectories are left alone.
  Future<void> clear() async {
    final directory = await _resolveDirectory();
    try {
      await for (final entity in directory.list(followLinks: false)) {
        if (entity is File) await entity.delete();
      }
    } on PathNotFoundException {
      // Nothing cached yet.
    }
  }

  Future<File> _file(String fileName) async => File(
    '${(await _resolveDirectory()).path}${Platform.pathSeparator}$fileName',
  );

  Future<Directory> _resolveDirectory() => _directory ??= _createDirectory();

  Future<Directory> _createDirectory() async {
    final custom = _customDirectory;
    if (custom != null) return Directory(custom);
    final support = await getApplicationSupportDirectory();
    final separator = Platform.pathSeparator;
    return Directory(
      '${support.path}$separator$packageName$separator$releaseTag',
    );
  }
}
