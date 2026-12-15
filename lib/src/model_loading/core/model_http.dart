/// The one HTTP GET the model loading core needs, as a hook.
///
/// [ModelFetcher.platform] is the built-in one: `dart:io`'s `HttpClient` on
/// Android, iOS, macOS, Linux, Windows and in the `download_models` command,
/// and the browser's `fetch` on the web. An app or a test passes its own
/// [ModelFetcher] to replace it.
library;

import 'model_http_stub.dart'
    if (dart.library.io) 'model_http_io.dart'
    if (dart.library.js_interop) 'model_http_web.dart'
    as platform;

/// The answer to one [ModelFetcher.get]: the status, the length when the
/// server sent one, and the body.
class ModelFetchResponse {
  /// Creates a response.
  const ModelFetchResponse({
    required this.statusCode,
    required this.body,
    this.contentLength,
  });

  /// The HTTP status code after redirects (200 when the file follows).
  final int statusCode;

  /// The body length the server announced, or null when it sent none.
  final int? contentLength;

  /// The body, chunk by chunk. It is listened to once; cancelling the
  /// subscription ends the request.
  final Stream<List<int>> body;
}

/// Performs the HTTP GET of a model file.
///
/// Implement [get] to download through the app's own HTTP stack, proxy or
/// authentication, or to serve bytes in tests. [get] follows redirects
/// itself and returns the final response with any status; it throws an
/// [Exception] when there is no response at all (no network, DNS, TLS, a
/// refused connection). The caller retries, enforces its timeout and checks
/// the SHA-256.
abstract class ModelFetcher {
  /// Lets subclasses be constant.
  const ModelFetcher();

  /// The built-in fetcher of this platform. [timeout] bounds connecting and
  /// each silence between two chunks.
  factory ModelFetcher.platform({
    Duration timeout = const Duration(seconds: 30),
  }) => platform.createPlatformFetcher(timeout);

  /// Starts a GET of [uri] and completes when the response headers arrive.
  Future<ModelFetchResponse> get(Uri uri);
}

/// A network failure reported by a built-in [ModelFetcher].
class ModelNetworkException implements Exception {
  /// Creates an exception.
  const ModelNetworkException(this.message, this.uri);

  /// What failed.
  final String message;

  /// The URL that was requested.
  final Uri uri;

  @override
  String toString() => '$message (${uri.toString()})';
}
