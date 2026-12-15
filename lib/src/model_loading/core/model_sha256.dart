/// SHA-256 (FIPS 180-4) in plain Dart, one shot or chunk by chunk.
///
/// Every word operation is masked to 32 bits (`& 0xFFFFFFFF`, `>>>`), so
/// the digest is the same on the Dart VM, dart2js and dart2wasm. The
/// message length is kept as a Dart integer and split into two 32-bit
/// words without bit shifts, so files over 512 MB (more than 2^32 bits)
/// hash correctly on the web too.
library;

import 'dart:typed_data';

/// Lowercase hex SHA-256 of [bytes].
String sha256Hex(List<int> bytes) => (ModelSha256()..add(bytes)).closeHex();

/// An incremental SHA-256: [add] the message in chunks of any size, then
/// [close] (or [closeHex]) once.
class ModelSha256 {
  /// Starts a new digest.
  ModelSha256() {
    _state.setAll(0, _initial);
  }

  static const List<int> _initial = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, //
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
  ];

  static final Uint32List _k = Uint32List.fromList(const [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, //
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  ]);

  static const int _mask = 0xFFFFFFFF;

  final Uint32List _state = Uint32List(8);
  final Uint32List _w = Uint32List(64);
  final Uint8List _block = Uint8List(64);
  int _blockLength = 0;
  int _length = 0;
  bool _closed = false;

  /// The number of message bytes added so far.
  int get length => _length;

  /// Adds the next [chunk] of the message.
  void add(List<int> chunk) {
    if (_closed) throw StateError('ModelSha256 is already closed.');
    final bytes = chunk is Uint8List ? chunk : Uint8List.fromList(chunk);
    final n = bytes.length;
    _length += n;
    var i = 0;
    if (_blockLength > 0) {
      final take = n < 64 - _blockLength ? n : 64 - _blockLength;
      _block.setRange(_blockLength, _blockLength + take, bytes);
      _blockLength += take;
      i = take;
      if (_blockLength < 64) return;
      _compress(_block, 0);
      _blockLength = 0;
    }
    while (n - i >= 64) {
      _compress(bytes, i);
      i += 64;
    }
    if (i < n) {
      _block.setRange(0, n - i, bytes, i);
      _blockLength = n - i;
    }
  }

  /// Finishes the digest and returns its 32 bytes.
  Uint8List close() {
    if (_closed) throw StateError('ModelSha256 is already closed.');
    _closed = true;
    final (high, low) = bitLengthWords(_length);
    _block[_blockLength++] = 0x80;
    if (_blockLength > 56) {
      _block.fillRange(_blockLength, 64, 0);
      _compress(_block, 0);
      _blockLength = 0;
    }
    _block.fillRange(_blockLength, 56, 0);
    _putWord(_block, 56, high);
    _putWord(_block, 60, low);
    _compress(_block, 0);
    final digest = Uint8List(32);
    for (var i = 0; i < 8; i++) {
      _putWord(digest, i * 4, _state[i]);
    }
    return digest;
  }

  /// Finishes the digest and returns it as 64 lowercase hex digits.
  String closeHex() {
    final digest = close();
    final out = StringBuffer();
    for (final byte in digest) {
      out.write(byte.toRadixString(16).padLeft(2, '0'));
    }
    return out.toString();
  }

  /// The message length in bits of [byteLength] bytes as the two 32-bit
  /// words SHA-256 appends, high word first. Computed by division, which is
  /// exact on every platform up to 2^53 bytes (a shift by 32 or more is not
  /// on the web).
  static (int, int) bitLengthWords(int byteLength) =>
      (byteLength ~/ 0x20000000, (byteLength % 0x20000000) * 8);

  static void _putWord(Uint8List out, int at, int word) {
    out[at] = (word >>> 24) & 0xff;
    out[at + 1] = (word >>> 16) & 0xff;
    out[at + 2] = (word >>> 8) & 0xff;
    out[at + 3] = word & 0xff;
  }

  static int _rotr(int x, int n) => ((x >>> n) | (x << (32 - n))) & _mask;

  void _compress(Uint8List bytes, int at) {
    final w = _w;
    for (var t = 0; t < 16; t++) {
      final j = at + t * 4;
      w[t] =
          (bytes[j] << 24) |
          (bytes[j + 1] << 16) |
          (bytes[j + 2] << 8) |
          bytes[j + 3];
    }
    for (var t = 16; t < 64; t++) {
      final x = w[t - 15];
      final y = w[t - 2];
      final s0 = _rotr(x, 7) ^ _rotr(x, 18) ^ (x >>> 3);
      final s1 = _rotr(y, 17) ^ _rotr(y, 19) ^ (y >>> 10);
      w[t] = (w[t - 16] + s0 + w[t - 7] + s1) & _mask;
    }
    final s = _state;
    var a = s[0], b = s[1], c = s[2], d = s[3];
    var e = s[4], f = s[5], g = s[6], h = s[7];
    final k = _k;
    for (var t = 0; t < 64; t++) {
      final s1 = _rotr(e, 6) ^ _rotr(e, 11) ^ _rotr(e, 25);
      final ch = (e & f) ^ ((~e & _mask) & g);
      final t1 = (h + s1 + ch + k[t] + w[t]) & _mask;
      final s0 = _rotr(a, 2) ^ _rotr(a, 13) ^ _rotr(a, 22);
      final maj = (a & b) ^ (a & c) ^ (b & c);
      final t2 = (s0 + maj) & _mask;
      h = g;
      g = f;
      f = e;
      e = (d + t1) & _mask;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) & _mask;
    }
    s[0] = (s[0] + a) & _mask;
    s[1] = (s[1] + b) & _mask;
    s[2] = (s[2] + c) & _mask;
    s[3] = (s[3] + d) & _mask;
    s[4] = (s[4] + e) & _mask;
    s[5] = (s[5] + f) & _mask;
    s[6] = (s[6] + g) & _mask;
    s[7] = (s[7] + h) & _mask;
  }
}
