/// The package-agnostic model loading core: manifest, provider (four
/// modes), fetcher, cache, progress, errors. The `download_models` command
/// lives in `model_cli.dart` (it needs `dart:io`, so it is not exported
/// here).
///
/// No dependency beyond Flutter and `package:web`: SHA-256, HTTP and the
/// app folder are built in.
library;

export 'model_errors.dart';
export 'model_http.dart' show ModelFetchResponse, ModelFetcher;
export 'model_manifest.dart';
export 'model_progress.dart';
export 'model_provider.dart';
export 'model_sha256.dart' show ModelSha256, sha256Hex;

/// The version of this core (the same in every package that copies it).
const String modelLoadingCoreVersion = '3.2.0';
