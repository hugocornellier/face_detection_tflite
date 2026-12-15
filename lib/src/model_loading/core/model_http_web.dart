import 'dart:async';
import 'dart:js_interop';
import 'dart:typed_data';

import 'package:web/web.dart' as web;

import 'model_http.dart';

/// The built-in fetcher on the web: the browser's `fetch`.
ModelFetcher createPlatformFetcher(Duration timeout) => _WebFetcher(timeout);

/// A GET with the browser's `fetch`. The body is read chunk by chunk with a
/// stream reader, so progress updates while it arrives. An AbortController
/// ends the request when the server is silent for longer than [timeout] or
/// the body subscription is cancelled. The browser follows redirects.
///
/// A request the browser refuses (offline, DNS, TLS, a host without CORS
/// headers) fails with a [ModelNetworkException]: the browser does not say
/// which, by design.
class _WebFetcher extends ModelFetcher {
  const _WebFetcher(this.timeout);

  final Duration timeout;

  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    final abort = web.AbortController();
    var timedOut = false;
    Timer? timer;
    void arm() {
      timer?.cancel();
      timer = Timer(timeout, () {
        timedOut = true;
        abort.abort();
      });
    }

    arm();
    final web.Response response;
    try {
      response = await web.window
          .fetch(uri.toString().toJS, web.RequestInit(signal: abort.signal))
          .toDart;
    } catch (e) {
      timer?.cancel();
      if (timedOut) {
        throw TimeoutException('$uri: no response', timeout);
      }
      throw ModelNetworkException('fetch failed: $e', uri);
    }
    timer?.cancel();
    final length = int.tryParse(response.headers.get('content-length') ?? '');
    final body = response.body;

    late final StreamController<List<int>> controller;
    var cancelled = false;
    Completer<void>? resumed;

    Future<void> pump(web.ReadableStreamDefaultReader reader) async {
      try {
        while (true) {
          arm();
          final result = await reader.read().toDart;
          if (cancelled) return;
          if (result.done) break;
          final value = result.value;
          if (value != null) {
            final Uint8List chunk = (value as JSUint8Array).toDart;
            controller.add(chunk);
          }
          if (controller.isPaused) {
            await (resumed = Completer<void>()).future;
            if (cancelled) return;
          }
        }
        timer?.cancel();
        await controller.close();
      } catch (e) {
        timer?.cancel();
        if (cancelled) return;
        controller.addError(
          timedOut
              ? TimeoutException('$uri: the body stalled', timeout)
              : ModelNetworkException('fetch body failed: $e', uri),
        );
        await controller.close();
      }
    }

    controller = StreamController<List<int>>(
      onListen: () {
        if (body == null) {
          controller.close();
          return;
        }
        pump(web.ReadableStreamDefaultReader(body));
      },
      onResume: () {
        final waiting = resumed;
        resumed = null;
        if (waiting != null && !waiting.isCompleted) waiting.complete();
      },
      onCancel: () {
        cancelled = true;
        timer?.cancel();
        abort.abort();
        final waiting = resumed;
        if (waiting != null && !waiting.isCompleted) waiting.complete();
      },
    );
    return ModelFetchResponse(
      statusCode: response.status,
      contentLength: length,
      body: controller.stream,
    );
  }
}
