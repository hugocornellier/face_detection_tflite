/// Downloading one model file from an ordered list of hosts, with retries,
/// timeouts, progress and SHA-256 verification.
///
/// Pure Dart (no Flutter), so the runtime loader (native and web) and the
/// build-time `download_models` command share it. The HTTP GET itself is a
/// [ModelFetcher] (the platform's built-in one by default).
library;

import 'dart:async';
import 'dart:typed_data';

import 'model_errors.dart';
import 'model_http.dart';
import 'model_manifest.dart';
import 'model_sha256.dart';

export 'model_sha256.dart' show sha256Hex;

/// Thrown by [ModelDownloader.fetch] when every source failed.
class ModelFetchFailure implements Exception {
  /// Creates a failure.
  const ModelFetchFailure(this.attempts);

  /// Every attempt, in order (never empty).
  final List<ModelAttempt> attempts;

  /// The overall reason.
  ModelErrorReason get reason => overallReason(attempts);

  @override
  String toString() => 'ModelFetchFailure: ${summarizeAttempts(attempts)}';
}

/// Downloads single files over HTTP from ordered sources.
class ModelDownloader {
  /// Creates a downloader.
  ///
  /// Each source gets up to [attemptsPerHost] attempts. Failures that may go
  /// away (network errors, timeouts, HTTP 408, 429 and 5xx, a wrong SHA-256)
  /// are retried after [retryDelay], then twice as long, and so on (1 s, 2 s,
  /// 4 s by default). Any other HTTP status (403, 404, ...) moves to the next
  /// source at once. [timeout] is the longest silence allowed while
  /// connecting or between two chunks. Every GET goes through [fetcher]
  /// (default: [ModelFetcher.platform] with [timeout]).
  ModelDownloader({
    ModelFetcher? fetcher,
    this.attemptsPerHost = 3,
    this.timeout = const Duration(seconds: 30),
    this.retryDelay = const Duration(seconds: 1),
  }) : _fetcher = fetcher {
    if (attemptsPerHost < 1) {
      throw ArgumentError.value(
        attemptsPerHost,
        'attemptsPerHost',
        'must be >= 1',
      );
    }
    if (timeout <= Duration.zero) {
      throw ArgumentError.value(timeout, 'timeout', 'must be positive');
    }
  }

  /// Attempts per source, including the first.
  final int attemptsPerHost;

  /// Longest silence allowed while connecting or between two chunks.
  final Duration timeout;

  /// Wait before the first retry at a source; doubled for every further
  /// retry.
  final Duration retryDelay;

  final ModelFetcher? _fetcher;

  /// Downloads [file] from [sources] in order and returns its verified
  /// bytes.
  ///
  /// [onBytes] receives the bytes received so far of the current attempt.
  /// Throws a [ModelFetchFailure] with every attempt when no source served
  /// the right bytes, or with no attempt when [sources] is empty.
  Future<Uint8List> fetch(
    ModelFile file,
    List<ModelSource> sources, {
    void Function(int received)? onBytes,
  }) async {
    final attempts = <ModelAttempt>[];
    if (sources.isEmpty) {
      throw ModelFetchFailure([
        ModelAttempt(
          host: 'hosts',
          reason: ModelErrorReason.notFound,
          detail: 'None of the configured hosts carries ${file.name}.',
        ),
      ]);
    }
    final expected = file.sha256.toLowerCase();
    final fetcher = _fetcher ?? ModelFetcher.platform(timeout: timeout);
    for (final source in sources) {
      for (var attempt = 1; attempt <= attemptsPerHost; attempt++) {
        if (attempt > 1) {
          await Future<void>.delayed(retryDelay * (1 << (attempt - 2)));
        }
        try {
          final (bytes, actual) = await _attempt(fetcher, source, onBytes);
          if (actual == expected) return bytes;
          attempts.add(
            ModelAttempt(
              host: source.label,
              uri: source.uri,
              reason: ModelErrorReason.checksumMismatch,
              detail:
                  'SHA-256 mismatch: expected $expected, got $actual '
                  '(${bytes.length} bytes, expected ${file.sizeBytes}).',
            ),
          );
        } on _Failed catch (failed) {
          attempts.add(failed.attempt);
          if (!failed.retryable) break;
        }
      }
    }
    throw ModelFetchFailure(List.unmodifiable(attempts));
  }

  /// One GET of [source]: the body and its SHA-256, hashed while it
  /// streams in.
  Future<(Uint8List, String)> _attempt(
    ModelFetcher fetcher,
    ModelSource source,
    void Function(int received)? onBytes,
  ) async {
    final uri = source.uri;
    ModelAttempt failure(
      ModelErrorReason reason,
      String detail, [
      int? status,
    ]) => ModelAttempt(
      host: source.label,
      uri: uri,
      reason: reason,
      detail: detail,
      statusCode: status,
    );

    final ModelFetchResponse response;
    try {
      response = await fetcher.get(uri).timeout(timeout);
    } on TimeoutException {
      throw _Failed(
        failure(
          ModelErrorReason.timeout,
          'No response within ${_seconds(timeout)}.',
        ),
      );
    } on Exception catch (e) {
      throw _Failed(failure(ModelErrorReason.offline, 'Network error: $e'));
    }

    final status = response.statusCode;
    if (status != 200) {
      unawaited(response.body.listen(null).cancel().catchError((_) {}));
      final retryable = status == 408 || status == 429 || status >= 500;
      throw _Failed(
        failure(
          status == 404
              ? ModelErrorReason.notFound
              : ModelErrorReason.httpError,
          status == 404 ? 'HTTP 404: no such file.' : 'HTTP $status.',
          status,
        ),
        retryable: retryable,
      );
    }

    final builder = BytesBuilder(copy: false);
    final hash = ModelSha256();
    try {
      await for (final chunk in response.body.timeout(timeout)) {
        builder.add(chunk);
        hash.add(chunk);
        onBytes?.call(builder.length);
      }
    } on TimeoutException {
      throw _Failed(
        failure(
          ModelErrorReason.timeout,
          'The download stalled for more than ${_seconds(timeout)}.',
        ),
      );
    } on Exception catch (e) {
      throw _Failed(
        failure(
          ModelErrorReason.offline,
          'Network error while downloading: $e',
        ),
      );
    }
    return (builder.takeBytes(), hash.closeHex());
  }

  static String _seconds(Duration d) => d.inMilliseconds % 1000 == 0
      ? '${d.inSeconds} s'
      : '${d.inMilliseconds} ms';
}

class _Failed implements Exception {
  const _Failed(this.attempt, {this.retryable = true});

  final ModelAttempt attempt;
  final bool retryable;
}
