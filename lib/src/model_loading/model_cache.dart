/// Persistent storage for downloaded model files, chosen per platform.
///
/// Every implementation exposes the same `ModelCache` class:
/// - `model_cache_io.dart`: files under the application support directory
///   (or a caller-chosen directory) on Android, iOS, macOS, Linux and Windows.
/// - `model_cache_web.dart`: the browser's Cache Storage, with an in-memory
///   fallback where Cache Storage is unavailable.
/// - `model_cache_stub.dart`: fallback for platforms with neither; it throws.
library;

export 'model_cache_stub.dart'
    if (dart.library.io) 'model_cache_io.dart'
    if (dart.library.js_interop) 'model_cache_web.dart';
