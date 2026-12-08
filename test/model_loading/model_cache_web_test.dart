@TestOn('browser')
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:face_detection_tflite/src/model_loading/model_cache_web.dart';
import 'package:face_detection_tflite/src/model_loading/model_downloader_core.dart';
import 'package:face_detection_tflite/src/model_loading/model_release.dart';
import 'package:web/web.dart' as web;

/// Browser specifics of the web model cache: Cache Storage and the in-memory
/// fallback used where Cache Storage is unavailable.
void main() {
  const packageName = 'model_cache_web_test';
  const releaseTag = 'models-test';
  const cacheName = '$packageName-$releaseTag';
  final bytes = Uint8List.fromList(List.generate(3000, (i) => i * 7 & 0xff));

  ModelCache newCache() =>
      ModelCache(packageName: packageName, releaseTag: releaseTag);

  Future<bool> inCacheStorage() async {
    final storage = web.window.caches;
    if (!(await storage.has(cacheName).toDart).toDart) return false;
    final cache = await storage.open(cacheName).toDart;
    return (await cache.keys().toDart).toDart.isNotEmpty;
  }

  final object = globalContext.getProperty<JSObject>('Object'.toJS);

  /// The own property descriptor of `window.caches`, kept to restore it.
  JSAny? savedDescriptor;

  /// Hides `window.caches`, as an insecure origin does.
  void hideCacheStorage() {
    savedDescriptor ??= object.callMethod<JSAny?>(
      'getOwnPropertyDescriptor'.toJS,
      web.window,
      'caches'.toJS,
    );
    object.callMethod<JSAny?>(
      'defineProperty'.toJS,
      web.window,
      'caches'.toJS,
      JSObject()
        ..setProperty('value'.toJS, null)
        ..setProperty('configurable'.toJS, true.toJS),
    );
  }

  /// Puts back the `window.caches` that [hideCacheStorage] replaced.
  void restoreCacheStorage() {
    final descriptor = savedDescriptor;
    if (descriptor == null) return;
    object.callMethod<JSAny?>(
      'defineProperty'.toJS,
      web.window,
      'caches'.toJS,
      descriptor,
    );
    savedDescriptor = null;
  }

  setUp(() => newCache().clear());

  tearDown(() async {
    restoreCacheStorage();
    await newCache().clear();
  });

  test('Cache Storage: miss, write, hit, delete', () async {
    final cache = newCache();
    expect(await cache.read('a.tflite'), isNull);
    await cache.write('a.tflite', bytes);
    expect(await inCacheStorage(), isTrue);
    expect(await newCache().read('a.tflite'), bytes);
    await cache.delete('a.tflite');
    expect(await cache.read('a.tflite'), isNull);
  });

  test('Cache Storage: clear deletes the named cache', () async {
    await newCache().write('a.tflite', bytes);
    await newCache().clear();
    expect((await web.window.caches.has(cacheName).toDart).toDart, isFalse);
  });

  test('without Cache Storage, files are kept in memory', () async {
    hideCacheStorage();
    expect(web.window.getProperty<JSAny?>('caches'.toJS), isNull);
    final cache = newCache();
    expect(await cache.read('a.tflite'), isNull);
    await cache.write('a.tflite', bytes);
    expect(await newCache().read('a.tflite'), bytes);
    await cache.delete('a.tflite');
    expect(await cache.read('a.tflite'), isNull);
    await cache.write('a.tflite', bytes);
    await cache.clear();
    expect(await cache.read('a.tflite'), isNull);
    restoreCacheStorage();
    expect(await inCacheStorage(), isFalse);
  });

  test('the downloader works on the memory fallback', () async {
    hideCacheStorage();
    final release = ModelRelease(
      packageName: packageName,
      classPrefix: 'Test',
      releaseTag: releaseTag,
      releaseBaseUrl: 'https://example.com/release',
      webBaseUrl: 'https://example.com/raw',
      sha256Sums: {'a.tflite': sha256.convert(bytes).toString()},
    );
    var requests = 0;
    final online = ModelDownloaderCore(
      release,
      exceptionFactory: _TestException.new,
      httpClient: MockClient((r) async {
        requests++;
        return http.Response.bytes(bytes, 200);
      }),
    );
    expect(await online.load('a.tflite'), bytes);
    final offline = ModelDownloaderCore(
      release,
      exceptionFactory: _TestException.new,
      httpClient: MockClient((r) async => fail('Unexpected request')),
    );
    expect(await offline.isCached('a.tflite'), isTrue);
    expect(await offline.load('a.tflite'), bytes);
    expect(requests, 1);
  });
}

class _TestException implements Exception {
  _TestException({
    required this.modelFileName,
    required this.message,
    this.uri,
    this.statusCode,
    this.isChecksumMismatch = false,
  });

  final String modelFileName;
  final String message;
  final Uri? uri;
  final int? statusCode;
  final bool isChecksumMismatch;

  @override
  String toString() => '_TestException($modelFileName): $message';
}
