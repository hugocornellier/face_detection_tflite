import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'model_app_folder.dart';

/// File-system model cache for Android, iOS, macOS, Linux and Windows.
///
/// Files live in [directory] when given, otherwise in
/// `<app folder>/<packageName>/<releaseTag>/`, where the app folder is the
/// one [resolveModelAppFolder] finds (on Android and iOS, the folder
/// `path_provider`'s `getApplicationSupportDirectory()` returns).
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

  /// Removes the files named [fileNames] and the `.part` files a write of
  /// one of them left behind (`<name>.<pid>.<suffix>.part`, after a crash).
  ///
  /// Nothing else in the folder is touched: it may be the app's own folder
  /// (passed as `cacheDirectory:`) or hold another package's files.
  Future<void> clear(Iterable<String> fileNames) async {
    final names = fileNames.toSet();
    if (names.isEmpty) return;
    final directory = await _resolveDirectory();
    final separator = Platform.pathSeparator;
    try {
      await for (final entity in directory.list(followLinks: false)) {
        if (entity is! File) continue;
        final path = entity.path;
        final name = path.substring(path.lastIndexOf(separator) + 1);
        if (names.contains(name) || _isPartOf(name, names)) {
          try {
            await entity.delete();
          } on PathNotFoundException {
            // Removed by another process meanwhile.
          }
        }
      }
    } on PathNotFoundException {
      // Nothing cached yet.
    }
  }

  /// The shape of the `.part` files [write] creates: `.<pid>.<hex>.part`.
  static final RegExp _partSuffix = RegExp(r'\.[0-9]+\.[0-9a-f]+\.part$');

  /// Whether [name] is a `.part` file [write] made for one of [names].
  static bool _isPartOf(String name, Set<String> names) {
    final match = _partSuffix.firstMatch(name);
    return match != null && names.contains(name.substring(0, match.start));
  }

  /// The folder the files are stored in.
  Future<String> directoryPath() async => (await _resolveDirectory()).path;

  Future<File> _file(String fileName) async => File(
    '${(await _resolveDirectory()).path}${Platform.pathSeparator}$fileName',
  );

  Future<Directory> _resolveDirectory() => _directory ??= _createDirectory();

  Future<Directory> _createDirectory() async {
    final custom = _customDirectory;
    if (custom != null) return Directory(custom);
    final folder = appFolder();
    final note = folder.note;
    if (note != null && _reported.add(note)) {
      // A fallback folder: say so once, in the app's log.
      // ignore: avoid_print
      print('Model cache: ${folder.path} is used because $note.');
    }
    final separator = Platform.pathSeparator;
    return Directory(
      '${folder.path}$separator$packageName$separator$releaseTag',
    );
  }

  static final Set<String> _reported = {};

  /// The app folder of this device (see [resolveModelAppFolder]).
  static ModelAppFolder appFolder() => resolveModelAppFolder(
    operatingSystem: Platform.operatingSystem,
    environment: Platform.environment,
    systemTemp: Directory.systemTemp.path,
    executable: Platform.resolvedExecutable,
    readText: (path) {
      final file = File(path);
      return file.existsSync() ? file.readAsStringSync() : null;
    },
  );
}
