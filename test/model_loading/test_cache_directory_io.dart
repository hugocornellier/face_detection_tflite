import 'dart:io';

/// Creates an empty temporary directory for a test's model cache.
Future<String?> createTestCacheDirectory() async =>
    (await Directory.systemTemp.createTemp('model_cache_test_')).path;

/// Deletes a directory made by [createTestCacheDirectory].
Future<void> deleteTestCacheDirectory(String? path) async {
  if (path != null) await Directory(path).delete(recursive: true);
}

/// A cache directory that cannot be created (a path under a regular file).
Future<String?> createUnwritableCacheDirectory() async {
  final directory = await Directory.systemTemp.createTemp('model_cache_ro_');
  final file = File('${directory.path}${Platform.pathSeparator}file')
    ..writeAsStringSync('not a directory');
  return '${file.path}${Platform.pathSeparator}cache';
}
