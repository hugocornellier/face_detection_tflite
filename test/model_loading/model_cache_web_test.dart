@TestOn('browser')
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_cache_web.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_loading_core.dart';
import 'package:web/web.dart' as web;

import 'test_manifest.dart';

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

  Future<void> clearAll() async {
    await newCache().clear(['a.tflite', 'b.tflite']);
    await web.window.caches.delete(cacheName).toDart;
  }

  setUp(clearAll);

  tearDown(() async {
    restoreCacheStorage();
    await clearAll();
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

  test('Cache Storage: clear removes only the named entries', () async {
    await newCache().write('a.tflite', bytes);
    await newCache().write('b.tflite', bytes);
    await newCache().clear(['a.tflite']);
    expect(await newCache().read('a.tflite'), isNull);
    expect(await newCache().read('b.tflite'), bytes);
    expect((await web.window.caches.has(cacheName).toDart).toDart, isTrue);
    // The cache itself goes once it is empty.
    await newCache().clear(['b.tflite']);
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
    await cache.write('b.tflite', bytes);
    await cache.clear(['a.tflite']);
    expect(await cache.read('a.tflite'), isNull);
    expect(await newCache().read('b.tflite'), bytes);
    await cache.clear(['b.tflite']);
    expect(await cache.read('b.tflite'), isNull);
    restoreCacheStorage();
    expect(await inCacheStorage(), isFalse);
  });

  test('a download provider works on the memory fallback', () async {
    hideCacheStorage();
    ModelProvider.debugRetryDelay = const Duration(milliseconds: 1);
    var requests = 0;
    final online = TestModels.download(
      fetcher: FakeFetcher((r) async {
        requests++;
        return fakeResponse(testFiles['a.tflite']!, 200);
      }),
    );
    expect(await online.load('a.tflite'), testFiles['a.tflite']);
    final offline = TestModels.download(
      fetcher: FakeFetcher((r) async => fail('Unexpected request')),
    );
    expect(await offline.isAvailable('a.tflite'), isTrue);
    expect(await offline.load('a.tflite'), testFiles['a.tflite']);
    expect(requests, 1);
    await offline.clearCache();
    expect(await offline.isAvailable('a.tflite'), isFalse);
  });
}
