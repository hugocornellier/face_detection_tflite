/// Returns null: the web cache has no directory.
Future<String?> createTestCacheDirectory() async => null;

/// Nothing to delete on the web.
Future<void> deleteTestCacheDirectory(String? path) async {}

/// Null: the web cache cannot fail to write (it falls back to memory).
Future<String?> createUnwritableCacheDirectory() async => null;
