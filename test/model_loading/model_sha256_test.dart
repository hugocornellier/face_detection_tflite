import 'dart:convert';
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_sha256.dart';

/// The built-in SHA-256 against the FIPS 180-4 / NIST test vectors, one
/// shot and chunked. Identical in every package; runs on the VM and in
/// Chrome (dart2js and dart2wasm).
void main() {
  String ofText(String text) => sha256Hex(utf8.encode(text));

  test('NIST: the empty message', () {
    expect(
      ofText(''),
      'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    );
  });

  test('NIST: "abc"', () {
    expect(
      ofText('abc'),
      'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
    );
  });

  test('NIST: the 448-bit message', () {
    expect(
      ofText('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq'),
      '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1',
    );
  });

  test('NIST: the 896-bit message', () {
    expect(
      ofText(
        'abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmn'
        'hijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu',
      ),
      'cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1',
    );
  });

  test('NIST: one million "a"', () {
    final hash = ModelSha256();
    final chunk = Uint8List(1000)..fillRange(0, 1000, 0x61);
    for (var i = 0; i < 1000; i++) {
      hash.add(chunk);
    }
    expect(hash.length, 1000000);
    expect(
      hash.closeHex(),
      'cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0',
    );
  });

  test('every length around the block and padding edges', () {
    // 55, 56 and 64 bytes are where the padding needs a second block.
    const expected = {
      55: '9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318',
      56: 'b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a',
      63: '7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34',
      64: 'ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb',
      65: '635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0',
    };
    for (final MapEntry(key: n, value: hex) in expected.entries) {
      expect(ofText('a' * n), hex, reason: '$n bytes');
    }
  });

  test('random chunk splits equal the one-shot digest', () {
    final random = Random(7);
    for (var round = 0; round < 40; round++) {
      final length = random.nextInt(5000);
      final bytes = Uint8List.fromList([
        for (var i = 0; i < length; i++) random.nextInt(256),
      ]);
      final oneShot = sha256Hex(bytes);
      final hash = ModelSha256();
      var at = 0;
      while (at < length) {
        final end = min(length, at + random.nextInt(200));
        // Plain lists and typed views both work.
        hash.add(
          round.isEven
              ? bytes.sublist(at, end).toList()
              : Uint8List.sublistView(bytes, at, end),
        );
        at = end;
      }
      expect(hash.closeHex(), oneShot, reason: 'round $round, $length bytes');
    }
  });

  test('message lengths past 512 MB: the bit-length words', () {
    // 2^29 bytes is 2^32 bits: the first length whose bit count does not
    // fit in one 32-bit word.
    expect(ModelSha256.bitLengthWords(0), (0, 0));
    expect(ModelSha256.bitLengthWords(3), (0, 24));
    expect(ModelSha256.bitLengthWords(0x1FFFFFFF), (0, 0xFFFFFFF8));
    expect(ModelSha256.bitLengthWords(0x20000000), (1, 0));
    expect(ModelSha256.bitLengthWords(0x20000001), (1, 8));
    // 6 GB: 48,000,000,000 bits = 11 * 2^32 + 0x2D05E000.
    expect(ModelSha256.bitLengthWords(6000000000), (11, 0x2D05E000));
  });

  test('a 513 MiB message hashes correctly', () {
    final chunk = Uint8List(1 << 20);
    for (var i = 0; i < chunk.length; i++) {
      chunk[i] = i & 0xff;
    }
    final hash = ModelSha256();
    final clock = Stopwatch()..start();
    for (var i = 0; i < 513; i++) {
      hash.add(chunk);
    }
    expect(hash.length, 537919488);
    expect(
      hash.closeHex(),
      '099be0a986c59c84e1f003edab074a30969079f00c8cf557a023b82074e4e8e1',
    );
    // ignore: avoid_print
    print('SHA-256 timing: 513 MiB in ${clock.elapsedMilliseconds} ms');
  }, timeout: const Timeout(Duration(minutes: 10)));

  test('no add after close', () {
    final hash = ModelSha256()..add([1]);
    hash.close();
    expect(() => hash.add([2]), throwsStateError);
    expect(hash.close, throwsStateError);
  });
}
