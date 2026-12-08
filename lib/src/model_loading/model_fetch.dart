/// Downloading one model file with retries, timeouts, progress and SHA-256
/// verification.
///
/// Pure Dart (no Flutter, no `dart:io`), so the runtime downloader (native
/// and web) and the build-time `download_models` command share it.
library;

import 'dart:async';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:http/http.dart' as http;

/// Reports download progress for one model file.
///
/// [totalBytes] is null when the server does not announce the size.
typedef ModelDownloadProgressCallback =
    void Function(String modelFileName, int receivedBytes, int? totalBytes);

/// Why a download failed, before a caller turns it into its own exception.
class ModelFetchFailure implements Exception {
  /// Creates a failure.
  const ModelFetchFailure(
    this.message, {
    required this.uri,
    this.statusCode,
    this.isChecksumMismatch = false,
    this.isNetworkError = false,
  });

  /// What went wrong, in English, without advice on how to fix it.
  final String message;

  /// The URL of the last attempt.
  final Uri uri;

  /// The HTTP status of the last attempt, if the server answered with an
  /// error status.
  final int? statusCode;

  /// Whether the downloaded bytes did not match their expected SHA-256.
  final bool isChecksumMismatch;

  /// Whether the last attempt never got an answer from the server: no
  /// connection, a blocked request (permissions, sandbox, CORS) or a
  /// timeout.
  final bool isNetworkError;

  @override
  String toString() => 'ModelFetchFailure: $message';
}

/// Downloads single files over HTTP with retries and verification.
class ModelFetcher {
  /// Creates a fetcher.
  ///
  /// An injected [httpClient] is never closed; without one, each download
  /// creates and closes its own client. Failed attempts that may succeed
  /// later (network errors, timeouts, HTTP 408, 429 and 5xx, checksum
  /// mismatches) are retried up to [maxAttempts] attempts in total, waiting
  /// [retryDelay], then twice as long, and so on. [timeout] is the longest
  /// silence allowed while connecting or between two chunks.
  ModelFetcher({
    http.Client? httpClient,
    this.maxAttempts = 3,
    this.timeout = const Duration(seconds: 30),
    this.retryDelay = const Duration(seconds: 1),
    this.onProgress,
  }) : _httpClient = httpClient {
    if (maxAttempts < 1) {
      throw ArgumentError.value(maxAttempts, 'maxAttempts', 'must be >= 1');
    }
    if (timeout <= Duration.zero) {
      throw ArgumentError.value(timeout, 'timeout', 'must be positive');
    }
  }

  /// Total number of attempts per file, including the first.
  final int maxAttempts;

  /// Longest silence allowed while connecting or between two chunks.
  final Duration timeout;

  /// Wait before the first retry; doubled for every further retry.
  final Duration retryDelay;

  /// Called for every chunk received.
  final ModelDownloadProgressCallback? onProgress;

  final http.Client? _httpClient;

  /// Downloads [uri] as [modelFileName] and returns its bytes.
  ///
  /// When [expectedSha256] is given, bytes with another SHA-256 count as a
  /// failed attempt. Throws a [ModelFetchFailure] once every attempt failed
  /// or the failure cannot be fixed by retrying (an HTTP 4xx other than 408
  /// and 429).
  Future<Uint8List> fetch(
    String modelFileName,
    Uri uri, {
    String? expectedSha256,
  }) async {
    final expected = expectedSha256?.toLowerCase();
    final client = _httpClient ?? http.Client();
    try {
      for (var attempt = 1; ; attempt++) {
        try {
          final bytes = await _attempt(client, modelFileName, uri);
          if (expected != null) {
            final actual = sha256Hex(bytes);
            if (actual != expected) {
              throw _Retryable(
                ModelFetchFailure(
                  'SHA-256 mismatch: expected $expected, got $actual.',
                  uri: uri,
                  isChecksumMismatch: true,
                ),
              );
            }
          }
          return bytes;
        } on _Retryable catch (retryable) {
          if (attempt >= maxAttempts) {
            throw _withAttempts(retryable.failure, attempt);
          }
        }
        await Future<void>.delayed(retryDelay * (1 << (attempt - 1)));
      }
    } finally {
      if (_httpClient == null) client.close();
    }
  }

  Future<Uint8List> _attempt(
    http.Client client,
    String modelFileName,
    Uri uri,
  ) async {
    final http.StreamedResponse response;
    try {
      response = await client.send(http.Request('GET', uri)).timeout(timeout);
    } on TimeoutException {
      throw _Retryable(
        ModelFetchFailure(
          'No response from $uri within ${_seconds(timeout)}.',
          uri: uri,
          isNetworkError: true,
        ),
      );
    } on Exception catch (e) {
      throw _Retryable(
        ModelFetchFailure(
          'Network error while requesting $uri: $e',
          uri: uri,
          isNetworkError: true,
        ),
      );
    }

    final status = response.statusCode;
    if (status != 200) {
      unawaited(response.stream.listen(null).cancel());
      if (status == 408 || status == 429 || status >= 500) {
        throw _Retryable(
          ModelFetchFailure(
            'HTTP $status from $uri.',
            uri: uri,
            statusCode: status,
          ),
        );
      }
      throw ModelFetchFailure(
        status == 404
            ? 'HTTP 404: $uri does not exist. Check the file name, the base '
                  'URL and the release tag.'
            : 'HTTP $status from $uri.',
        uri: uri,
        statusCode: status,
      );
    }

    final total = response.contentLength;
    final builder = BytesBuilder(copy: false);
    try {
      await for (final chunk in response.stream.timeout(timeout)) {
        builder.add(chunk);
        onProgress?.call(modelFileName, builder.length, total);
      }
    } on TimeoutException {
      throw _Retryable(
        ModelFetchFailure(
          'The download from $uri stalled for more than ${_seconds(timeout)}.',
          uri: uri,
          isNetworkError: true,
        ),
      );
    } on Exception catch (e) {
      throw _Retryable(
        ModelFetchFailure(
          'Network error while downloading $uri: $e',
          uri: uri,
          isNetworkError: true,
        ),
      );
    }
    if (builder.isEmpty) {
      throw _Retryable(
        ModelFetchFailure('$uri returned an empty body.', uri: uri),
      );
    }
    return builder.takeBytes();
  }

  static ModelFetchFailure _withAttempts(ModelFetchFailure f, int attempts) =>
      attempts == 1
      ? f
      : ModelFetchFailure(
          '${f.message} Gave up after $attempts attempts.',
          uri: f.uri,
          statusCode: f.statusCode,
          isChecksumMismatch: f.isChecksumMismatch,
          isNetworkError: f.isNetworkError,
        );

  static String _seconds(Duration d) => d.inMilliseconds % 1000 == 0
      ? '${d.inSeconds} s'
      : '${d.inMilliseconds} ms';
}

/// Lowercase hex SHA-256 of [bytes].
String sha256Hex(List<int> bytes) => sha256.convert(bytes).toString();

/// A failed attempt that a later attempt may fix.
class _Retryable implements Exception {
  const _Retryable(this.failure);

  final ModelFetchFailure failure;
}
