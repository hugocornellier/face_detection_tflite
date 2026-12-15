import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:typed_data';

import 'package:web/web.dart' as web;

/// Browser model cache backed by Cache Storage (`window.caches`).
///
/// Entries live in the cache named `<packageName>-<releaseTag>`. Where Cache
/// Storage is unavailable (insecure origins, some private browsing modes) or
/// rejects a write (quota), files are kept in memory for the lifetime of the
/// page instead, shared by every cache with the same name.
class ModelCache {
  /// Creates a cache. [directory] is ignored on the web.
  ModelCache({
    required String packageName,
    required String releaseTag,
    String? directory,
  }) : _cacheName = '$packageName-$releaseTag';

  final String _cacheName;

  static final Map<String, Map<String, Uint8List>> _memoryCaches = {};

  Map<String, Uint8List> get _memory =>
      _memoryCaches.putIfAbsent(_cacheName, () => {});

  /// Returns the cached bytes of [fileName], or null when not cached.
  Future<Uint8List?> read(String fileName) async {
    final cache = await _open();
    if (cache != null) {
      try {
        final response = await cache.match(_key(fileName)).toDart;
        if (response != null) {
          final buffer = await response.arrayBuffer().toDart;
          return buffer.toDart.asUint8List();
        }
      } catch (_) {
        // Fall back to the in-memory copy, if any.
      }
    }
    return _memory[fileName];
  }

  /// Stores [bytes] as [fileName].
  Future<void> write(String fileName, Uint8List bytes) async {
    final cache = await _open();
    if (cache != null) {
      try {
        await cache.put(_key(fileName), web.Response(bytes.toJS)).toDart;
        _memory.remove(fileName);
        return;
      } catch (_) {
        // Quota exceeded or storage disabled: keep the bytes in memory.
      }
    }
    _memory[fileName] = bytes;
  }

  /// Removes [fileName] from the cache, if present.
  Future<void> delete(String fileName) async {
    _memory.remove(fileName);
    final cache = await _open();
    if (cache == null) return;
    try {
      await cache.delete(_key(fileName)).toDart;
    } catch (_) {
      // Storage became unavailable; nothing left to delete.
    }
  }

  /// Null: the web cache has no folder (it is the Cache Storage cache
  /// `<packageName>-<releaseTag>`).
  Future<String?> directoryPath() async => null;

  /// Removes the files named [fileNames]; every other entry stays.
  ///
  /// The Cache Storage cache itself is deleted once it holds nothing more.
  Future<void> clear(Iterable<String> fileNames) async {
    final names = fileNames.toSet();
    if (names.isEmpty) return;
    for (final name in names) {
      _memory.remove(name);
    }
    final storage = _storage();
    if (storage == null) return;
    try {
      if (!(await storage.has(_cacheName).toDart).toDart) return;
      final cache = await storage.open(_cacheName).toDart;
      for (final name in names) {
        await cache.delete(_key(name)).toDart;
      }
      if ((await cache.keys().toDart).toDart.isEmpty) {
        await storage.delete(_cacheName).toDart;
      }
    } catch (_) {
      // Storage became unavailable; nothing left to delete.
    }
  }

  Future<web.Cache?> _open() async {
    final storage = _storage();
    if (storage == null) return null;
    try {
      return await storage.open(_cacheName).toDart;
    } catch (_) {
      return null;
    }
  }

  /// The Cache Storage of this page, or null where the browser hides it.
  static web.CacheStorage? _storage() {
    final caches = web.window.getProperty<JSAny?>('caches'.toJS);
    return caches.isUndefinedOrNull ? null : caches as web.CacheStorage;
  }

  /// A synthetic, never-fetched URL that identifies [fileName] in the cache.
  static JSString _key(String fileName) =>
      'https://model-cache.invalid/${Uri.encodeComponent(fileName)}'.toJS;
}
