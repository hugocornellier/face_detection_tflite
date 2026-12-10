/// Why loading a model file failed, and the record of every attempt.
///
/// Pure Dart, shared by the runtime loader and the `download_models`
/// command.
library;

/// Why a model file could not be loaded.
enum ModelErrorReason {
  /// The file is not among the app's bundled assets.
  notBundled,

  /// The app's configuration excludes the file (`allowedModels`), so it is
  /// never downloaded.
  notAllowed,

  /// No host could be reached: no connection, a blocked request (a missing
  /// permission or entitlement, a sandbox, CORS on the web) or a reset.
  offline,

  /// A host accepted the connection but sent nothing for too long.
  timeout,

  /// Every host answered that the file does not exist (HTTP 404), or no
  /// configured host carries the file.
  notFound,

  /// A host answered with another HTTP error status.
  httpError,

  /// A host sent bytes whose SHA-256 differs from the expected one.
  checksumMismatch,

  /// The file was downloaded and verified but could not be stored in the
  /// cache.
  cacheWriteFailed,
}

/// One attempt to get a model file from one source.
class ModelAttempt {
  /// Creates a record of one attempt.
  const ModelAttempt({
    required this.host,
    required this.reason,
    required this.detail,
    this.uri,
    this.statusCode,
  });

  /// A short name of the source: `GitHub`, `Hugging Face`, the host name of
  /// a custom URL, or `bundle` for the app's assets.
  final String host;

  /// The URL that was requested, or null for a bundled asset.
  final Uri? uri;

  /// Why the attempt failed.
  final ModelErrorReason reason;

  /// The HTTP status the host answered with, if any.
  final int? statusCode;

  /// What went wrong, in English.
  final String detail;

  /// A few words for the summary line: `503`, `404`, `offline`, `timeout`,
  /// `wrong SHA-256`, `no bundled copy`.
  String get outcome => switch (reason) {
    ModelErrorReason.notBundled => 'no bundled copy',
    ModelErrorReason.notAllowed => 'not allowed',
    ModelErrorReason.offline => 'offline',
    ModelErrorReason.timeout => 'timeout',
    ModelErrorReason.checksumMismatch => 'wrong SHA-256',
    ModelErrorReason.cacheWriteFailed => 'cache write failed',
    ModelErrorReason.notFound || ModelErrorReason.httpError =>
      statusCode == null ? 'HTTP error' : '$statusCode',
  };

  @override
  String toString() => uri == null ? '$host: $detail' : '$host ($uri): $detail';
}

/// Base class of every package's model exception (`<Package>ModelException`).
///
/// Catch this type to handle the model errors of any package that uses this
/// core.
class ModelException implements Exception {
  /// Creates an exception.
  const ModelException({
    required this.reason,
    required this.file,
    required this.message,
    this.attempts = const [],
  });

  /// Why the file could not be loaded.
  final ModelErrorReason reason;

  /// The model file name, such as `face_landmark.tflite`.
  final String file;

  /// Every attempt, in order: the bundle check (when the mode has one), the
  /// `allowedModels` check, then each download attempt.
  final List<ModelAttempt> attempts;

  /// The first line summarises what happened across all attempts; the rest
  /// says how to fix it.
  final String message;

  @override
  String toString() => 'ModelException: $message';
}

/// The overall reason of a failed download, from its attempts.
ModelErrorReason overallReason(List<ModelAttempt> attempts) {
  final network = attempts.where(
    (a) =>
        a.reason != ModelErrorReason.notBundled &&
        a.reason != ModelErrorReason.notAllowed,
  );
  if (network.isEmpty) return ModelErrorReason.notFound;
  if (network.any((a) => a.reason == ModelErrorReason.checksumMismatch)) {
    return ModelErrorReason.checksumMismatch;
  }
  if (network.every((a) => a.reason == ModelErrorReason.offline)) {
    return ModelErrorReason.offline;
  }
  if (network.every(
    (a) =>
        a.reason == ModelErrorReason.offline ||
        a.reason == ModelErrorReason.timeout,
  )) {
    return ModelErrorReason.timeout;
  }
  if (network.every((a) => a.reason == ModelErrorReason.notFound)) {
    return ModelErrorReason.notFound;
  }
  return ModelErrorReason.httpError;
}

/// One line over all attempts, such as
/// `no bundled copy; GitHub 3x 503; Hugging Face 3x offline`.
///
/// Consecutive attempts at the same host with the same outcome are counted
/// together.
String summarizeAttempts(List<ModelAttempt> attempts) {
  final parts = <String>[];
  ModelAttempt? last;
  var count = 0;
  void flush() {
    final attempt = last;
    if (attempt == null) return;
    if (attempt.reason == ModelErrorReason.notBundled ||
        attempt.reason == ModelErrorReason.notAllowed) {
      parts.add(attempt.outcome);
    } else {
      final times = count == 1 ? '' : '${count}x ';
      parts.add('${attempt.host} $times${attempt.outcome}');
    }
  }

  for (final attempt in attempts) {
    if (last != null &&
        attempt.host == last.host &&
        attempt.outcome == last.outcome) {
      count++;
    } else {
      flush();
      last = attempt;
      count = 1;
    }
  }
  flush();
  return parts.join('; ');
}
