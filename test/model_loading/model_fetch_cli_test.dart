@TestOn('vm')
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:face_detection_tflite/src/model_loading/model_fetch_cli.dart';
import 'package:face_detection_tflite/src/model_loading/model_release.dart';

/// Generic tests of the build-time `download_models` command. Identical in
/// every package; VM only.
void main() {
  const packageName = 'model_loading_core_test';
  const releaseBase = 'https://example.com/releases/download/models-test';
  const assetDir = 'assets/$packageName/models';
  final modelA = _bytes(4096, 3);
  final modelB = _bytes(2048, 5);
  final release = ModelRelease(
    packageName: packageName,
    classPrefix: 'Test',
    releaseTag: 'models-test',
    releaseBaseUrl: releaseBase,
    webBaseUrl: 'https://example.com/raw/models-test/assets/models',
    sha256Sums: {
      'a.tflite': sha256.convert(modelA).toString(),
      'b.tflite': sha256.convert(modelB).toString(),
    },
    sizes: {'a.tflite': modelA.length, 'b.tflite': modelB.length},
    descriptions: {'a.tflite': 'Detects things.', 'b.tflite': 'Marks points.'},
  );
  final served = {'a.tflite': modelA, 'b.tflite': modelB};

  late Directory app;
  late List<Uri> requests;
  late StringBuffer out;
  late StringBuffer err;

  http.Client serving([Map<String, Uint8List>? files]) => MockClient((r) async {
    requests.add(r.url);
    final body = (files ?? served)[r.url.pathSegments.last];
    return body == null
        ? http.Response('missing', 404)
        : http.Response.bytes(body, 200);
  });

  Future<int> run(List<String> arguments, {http.Client? client}) =>
      runModelFetchCli(
        arguments,
        release,
        httpClient: client ?? serving(),
        out: out,
        err: err,
        workingDirectory: app.path,
        retryDelay: const Duration(milliseconds: 1),
      );

  File asset(String name, [String directory = assetDir]) =>
      File('${app.path}/$directory/$name');

  List<String> leftovers() => app
      .listSync(recursive: true)
      .whereType<File>()
      .map((f) => f.path)
      .where((p) => p.endsWith('.part'))
      .toList();

  setUp(() async {
    app = await Directory.systemTemp.createTemp('model_fetch_cli_test_');
    requests = [];
    out = StringBuffer();
    err = StringBuffer();
  });

  tearDown(() => app.delete(recursive: true));

  group('arguments', () {
    test('--help prints usage and exits 0', () async {
      expect(await run(['--help']), cliExitOk);
      expect(out.toString(), contains('dart run $packageName:download_models'));
      expect(out.toString(), contains('--models'));
      expect(requests, isEmpty);
    });

    for (final arguments in [
      <String>[],
      ['--bogus'],
      ['--models'],
      ['--models', ''],
      ['--models', 'other.tflite'],
      ['--models', 'a.tflite', '--all'],
      ['--all', '--out'],
    ]) {
      test('$arguments is a usage error (exit 64)', () async {
        expect(await run(arguments), cliExitUsage);
        expect(err.toString(), startsWith('Error: '));
        expect(err.toString(), contains('Usage:'));
        expect(requests, isEmpty);
        expect(Directory('${app.path}/assets').existsSync(), isFalse);
      });
    }

    test('an unknown model name lists the known ones', () async {
      await run(['--models', 'a.tflite,other.tflite']);
      expect(err.toString(), contains('other.tflite'));
      expect(err.toString(), contains('a.tflite, b.tflite'));
    });
  });

  test('--list shows name, size, SHA-256 and use of every file', () async {
    expect(await run(['--list']), cliExitOk);
    final text = out.toString();
    for (final name in ['a.tflite', 'b.tflite']) {
      expect(text, contains(name));
      expect(text, contains(release.sha256Sums[name]));
    }
    expect(text, contains('4.1 kB'));
    expect(text, contains('2.0 kB'));
    expect(text, contains('Detects things.'));
    expect(text, contains('Marks points.'));
    expect(requests, isEmpty);
  });

  test('--models downloads, verifies and prints the snippet', () async {
    expect(await run(['--models', 'b.tflite']), cliExitOk, reason: '$err');
    expect(asset('b.tflite').readAsBytesSync(), modelB);
    expect(asset('a.tflite').existsSync(), isFalse);
    expect(requests, [Uri.parse('$releaseBase/b.tflite')]);
    final text = out.toString();
    expect(text, contains('flutter:\n  assets:\n    - $assetDir/b.tflite\n'));
    expect(text, contains('loadModelBytes: TestModelAssetLoader().call,'));
    expect(text, isNot(contains('whole folder')));
    expect(err.toString(), isEmpty);
    expect(leftovers(), isEmpty);
  });

  test('--models takes a comma list and --models=value', () async {
    expect(await run(['--models=a.tflite,b.tflite']), cliExitOk);
    expect(asset('a.tflite').readAsBytesSync(), modelA);
    expect(asset('b.tflite').readAsBytesSync(), modelB);
  });

  test('--all downloads every file', () async {
    expect(await run(['--all']), cliExitOk);
    expect(requests.map((u) => u.pathSegments.last), ['a.tflite', 'b.tflite']);
    expect(out.toString(), contains('- $assetDir/a.tflite'));
    expect(out.toString(), contains('- $assetDir/b.tflite'));
    expect(out.toString(), contains('whole folder: `    - $assetDir/`'));
  });

  test('a rerun skips verified files without a request', () async {
    await run(['--all']);
    requests.clear();
    out.clear();
    expect(await run(['--all']), cliExitOk);
    expect(requests, isEmpty);
    expect(out.toString(), contains('already present'));
    expect(out.toString(), contains('- $assetDir/a.tflite'));
  });

  test('--force downloads again', () async {
    await run(['--models', 'a.tflite']);
    requests.clear();
    expect(await run(['--models', 'a.tflite', '--force']), cliExitOk);
    expect(requests, hasLength(1));
    expect(asset('a.tflite').readAsBytesSync(), modelA);
  });

  test('a present file with the wrong SHA-256 is replaced', () async {
    asset('a.tflite')
      ..parent.createSync(recursive: true)
      ..writeAsBytesSync([1, 2, 3]);
    expect(await run(['--models', 'a.tflite']), cliExitOk);
    expect(requests, hasLength(1));
    expect(asset('a.tflite').readAsBytesSync(), modelA);
  });

  test('a bad SHA-256 from the server fails with exit 1', () async {
    final code = await run([
      '--models',
      'a.tflite',
    ], client: serving({'a.tflite': modelB}));
    expect(code, cliExitFailure);
    expect(requests, hasLength(3));
    expect(err.toString(), contains('SHA-256 mismatch'));
    expect(asset('a.tflite').existsSync(), isFalse);
    expect(leftovers(), isEmpty);
    expect(out.toString(), isNot(contains('flutter:')));
  });

  test('a bad download never replaces a good file under --force', () async {
    await run(['--models', 'a.tflite']);
    final code = await run([
      '--models',
      'a.tflite',
      '--force',
    ], client: serving({'a.tflite': modelB}));
    expect(code, cliExitFailure);
    expect(asset('a.tflite').readAsBytesSync(), modelA);
  });

  test('HTTP 404 fails at once', () async {
    expect(
      await run(['--models', 'a.tflite'], client: serving({})),
      cliExitFailure,
    );
    expect(requests, hasLength(1));
    expect(err.toString(), contains('404'));
  });

  test('HTTP 503 then 200 succeeds on the retry', () async {
    var calls = 0;
    final client = MockClient((r) async {
      requests.add(r.url);
      return ++calls == 1
          ? http.Response('busy', 503)
          : http.Response.bytes(modelA, 200);
    });
    expect(await run(['--models', 'a.tflite'], client: client), cliExitOk);
    expect(requests, hasLength(2));
  });

  test('one failure does not stop the other files', () async {
    final code = await run(['--all'], client: serving({'b.tflite': modelB}));
    expect(code, cliExitFailure);
    expect(asset('b.tflite').readAsBytesSync(), modelB);
    expect(out.toString(), contains('- $assetDir/b.tflite'));
    expect(out.toString(), isNot(contains('- $assetDir/a.tflite')));
    expect(err.toString(), contains('1 of 2 model file(s) failed: a.tflite'));
  });

  test('--out writes elsewhere and names the directory', () async {
    expect(await run(['--models', 'a.tflite', '--out', 'assets/ml/']), 0);
    expect(asset('a.tflite', 'assets/ml').readAsBytesSync(), modelA);
    expect(out.toString(), contains('- assets/ml/a.tflite'));
    expect(
      out.toString(),
      contains("TestModelAssetLoader(directory: 'assets/ml').call"),
    );
  });

  test(
    'an absolute --out inside the app becomes a relative asset path',
    () async {
      expect(
        await run(['--models', 'a.tflite', '--out', '${app.path}/$assetDir']),
        cliExitOk,
      );
      expect(out.toString(), contains('- $assetDir/a.tflite'));
      expect(out.toString(), contains('TestModelAssetLoader().call'));
    },
  );

  test('an --out outside the app works and warns', () async {
    final other = await Directory.systemTemp.createTemp('model_fetch_out_');
    addTearDown(() => other.delete(recursive: true));
    expect(await run(['--models', 'a.tflite', '--out', other.path]), 0);
    expect(File('${other.path}/a.tflite').readAsBytesSync(), modelA);
    expect(out.toString(), contains('outside the current folder'));
    final absolute = other.path.replaceAll(r'\', '/');
    expect(out.toString(), contains('    - $absolute/a.tflite\n'));
    expect(out.toString(), contains("directory: '$absolute'"));
  });

  test('--out naming the app root folder is refused', () async {
    for (final root in ['.', app.path]) {
      err.clear();
      expect(await run(['--models', 'a.tflite', '--out', root]), cliExitUsage);
      expect(err.toString(), contains('not the app\'s root folder'));
    }
    expect(requests, isEmpty);
    expect(asset('a.tflite', '.').existsSync(), isFalse);
  });

  test('an unwritable --out fails with exit 1', () async {
    File('${app.path}/blocked').writeAsStringSync('a file, not a folder');
    expect(
      await run(['--models', 'a.tflite', '--out', 'blocked/models']),
      cliExitFailure,
    );
    expect(err.toString(), contains('blocked'));
  });

  test('downloads over real HTTP from --base-url', () async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    addTearDown(() => server.close(force: true));
    server.listen((request) {
      final body = served[request.uri.pathSegments.last];
      request.response.statusCode = body == null ? 404 : 200;
      if (body != null) request.response.add(body);
      request.response.close();
    });
    final code = await runModelFetchCli(
      [
        '--all',
        '--base-url',
        'http://${server.address.host}:${server.port}/m/',
      ],
      release,
      out: out,
      err: err,
      workingDirectory: app.path,
      retryDelay: const Duration(milliseconds: 1),
    );
    expect(code, cliExitOk, reason: '$err');
    expect(asset('a.tflite').readAsBytesSync(), modelA);
    expect(asset('b.tflite').readAsBytesSync(), modelB);
  });
}

Uint8List _bytes(int length, int seed) =>
    Uint8List.fromList(List.generate(length, (i) => (i * seed + 11) & 0xff));
