/// Downloading one model file from an ordered list of hosts, with retries,
/// timeouts, progress and SHA-256 verification.
///
/// Pure Dart (no Flutter, no `dart:io`), so the runtime loader (native and
/// web) and the build-time `download_models` command share it.
library;

import 'dart:async';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:http/http.dart' as http;

import 'model_errors.dart';
import 'model_manifest.dart';

/// Thrown by [ModelFetcher.fetch] when every source failed.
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
class ModelFetcher {
  /// Creates a fetcher.
  ///
  /// Each source gets up to [attemptsPerHost] attempts. Failures that may go
  /// away (network errors, timeouts, HTTP 408, 429 and 5xx, a wrong SHA-256)
  /// are retried after [retryDelay], then twice as long, and so on (1 s, 2 s,
  /// 4 s by default). Any other HTTP status (403, 404, ...) moves to the next
  /// source at once. [timeout] is the longest silence allowed while
  /// connecting or between two chunks. An injected [httpClient] is never
  /// closed; without one, each fetch creates and closes its own client.
  ModelFetcher({
    http.Client? httpClient,
    this.attemptsPerHost = 3,
    this.timeout = const Duration(seconds: 30),
    this.retryDelay = const Duration(seconds: 1),
  }) : _httpClient = httpClient {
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

  final http.Client? _httpClient;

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
    final client = _httpClient ?? http.Client();
    try {
      for (final source in sources) {
        for (var attempt = 1; attempt <= attemptsPerHost; attempt++) {
          if (attempt > 1) {
            await Future<void>.delayed(retryDelay * (1 << (attempt - 2)));
          }
          try {
            final bytes = await _attempt(client, source, onBytes);
            final actual = sha256Hex(bytes);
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
    } finally {
      if (_httpClient == null) client.close();
    }
    throw ModelFetchFailure(List.unmodifiable(attempts));
  }

  Future<Uint8List> _attempt(
    http.Client client,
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

    final http.StreamedResponse response;
    try {
      response = await client.send(http.Request('GET', uri)).timeout(timeout);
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
      unawaited(response.stream.listen(null).cancel().catchError((_) {}));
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
    try {
      await for (final chunk in response.stream.timeout(timeout)) {
        builder.add(chunk);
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
    return builder.takeBytes();
  }

  static String _seconds(Duration d) => d.inMilliseconds % 1000 == 0
      ? '${d.inSeconds} s'
      : '${d.inMilliseconds} ms';
}

/// Lowercase hex SHA-256 of [bytes].
String sha256Hex(List<int> bytes) => sha256.convert(bytes).toString();

class _Failed implements Exception {
  const _Failed(this.attempt, {this.retryable = true});

  final ModelAttempt attempt;
  final bool retryable;
}
