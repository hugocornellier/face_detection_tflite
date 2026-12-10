@TestOn('vm')
library;

import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_cli.dart';

import 'test_manifest.dart';

/// The `download_models` command on the test manifest, in a temporary app
/// folder, with a fake network.
void main() {
  late Directory app;
  late List<Uri> requests;
  late StringBuffer out;
  late StringBuffer err;

  setUp(() async {
    app = await Directory.systemTemp.createTemp('download_models_test_');
    requests = [];
    out = StringBuffer();
    err = StringBuffer();
  });

  tearDown(() async {
    await app.delete(recursive: true);
  });

  http.Client serving({int? status, Uint8List? body}) => MockClient((r) async {
    requests.add(r.url);
    if (status != null) return http.Response('error', status);
    final bytes = body ?? testFiles[r.url.pathSegments.last];
    return bytes == null
        ? http.Response('missing', 404)
        : http.Response.bytes(bytes, 200);
  });

  Future<int> run(List<String> args, {http.Client? client}) => runModelCli(
    args,
    testManifest,
    httpClient: client ?? serving(),
    out: out,
    err: err,
    workingDirectory: app.path,
    retryDelay: const Duration(milliseconds: 1),
  );

  String sep(String path) => path.replaceAll('/', Platform.pathSeparator);
  File modelFile(String name, [String dir = 'assets/pkg_a/models']) =>
      File(sep('${app.path}/$dir/$name'));
  File pubspec() => File(sep('${app.path}/pubspec.yaml'));
  void writeLib(String code) {
    File(sep('${app.path}/lib/main.dart'))
      ..createSync(recursive: true)
      ..writeAsStringSync(code);
  }

  group('arguments', () {
    test('--help and --list', () async {
      expect(await run(['--help']), cliExitOk);
      expect(out.toString(), contains('dart run pkg_a:download_models'));
      out.clear();
      expect(await run(['--list']), cliExitOk);
      expect(out.toString(), contains('gh_only.tflite'));
      expect(out.toString(), contains('from pkg_other'));
      expect(requests, isEmpty);
    });

    for (final args in [
      ['--bogus'],
      ['--models', 'nope.tflite'],
      ['--models'],
      ['--models='],
      ['--auto', '--all'],
      ['--all', '--models', 'a.tflite'],
      ['--host', 'ftp://x.example'],
      ['--out', '.', '--all'],
    ]) {
      test('${args.join(' ')} is a usage error', () async {
        expect(await run(args), cliExitUsage);
        expect(err.toString(), startsWith('Error: '));
        expect(err.toString(), contains('Usage:'));
        expect(requests, isEmpty);
      });
    }
  });

  group('--models and --all', () {
    test('downloads, verifies and writes atomically', () async {
      pubspec().writeAsStringSync('name: app\n');
      expect(
        await run(['--models', 'a.tflite,b.tflite', '--no-pubspec']),
        cliExitOk,
      );
      expect(modelFile('a.tflite').readAsBytesSync(), testFiles['a.tflite']);
      expect(modelFile('b.tflite').readAsBytesSync(), testFiles['b.tflite']);
      expect(requests.map((u) => '$u'), [
        '$githubA/a.tflite',
        '$githubA/b.tflite',
      ]);
      final leftovers = modelFile(
        'a.tflite',
      ).parent.listSync().where((e) => e.path.endsWith('.part'));
      expect(leftovers, isEmpty);
      expect(pubspec().readAsStringSync(), 'name: app\n');
      expect(out.toString(), contains('    - assets/pkg_a/models/'));
    });

    test(
      'a verified copy is skipped; a wrong one or --force downloads',
      () async {
        expect(await run(['--models', 'a.tflite']), cliExitOk);
        expect(requests, hasLength(1));
        expect(await run(['--models', 'a.tflite']), cliExitOk);
        expect(requests, hasLength(1));
        expect(out.toString(), contains('already present'));
        modelFile('a.tflite').writeAsBytesSync([1, 2, 3]);
        expect(await run(['--models', 'a.tflite']), cliExitOk);
        expect(requests, hasLength(2));
        expect(modelFile('a.tflite').readAsBytesSync(), testFiles['a.tflite']);
        expect(await run(['--models', 'a.tflite', '--force']), cliExitOk);
        expect(requests, hasLength(3));
      },
    );

    test('--all writes every file, including other packages\' ones', () async {
      expect(await run(['--all']), cliExitOk);
      for (final name in testFiles.keys) {
        expect(
          modelFile(name).readAsBytesSync(),
          testFiles[name],
          reason: name,
        );
      }
      expect(requests.map((u) => '$u'), contains('$githubOther/other.tflite'));
    });

    test('a failure exits 1 with every attempt and writes nothing', () async {
      expect(
        await run(['--models', 'a.tflite'], client: serving(status: 404)),
        cliExitFailure,
      );
      expect(
        err.toString(),
        contains('a.tflite: GitHub 404; Hugging Face 404'),
      );
      expect(modelFile('a.tflite').existsSync(), isFalse);
    });

    test('wrong bytes: checksum failure, retried, nothing written', () async {
      expect(
        await run([
          '--models',
          'gh_only.tflite',
        ], client: serving(body: Uint8List.fromList([9, 9]))),
        cliExitFailure,
      );
      expect(err.toString(), contains('GitHub 3x wrong SHA-256'));
      expect(requests, hasLength(3));
      expect(modelFile('gh_only.tflite').existsSync(), isFalse);
    });

    test('--host replaces the defaults; known bases keep their role', () async {
      expect(
        await run([
          '--models',
          'a.tflite,other.tflite',
          '--host',
          'https://mirror.example/m/',
          '--host=$hfA',
        ], client: serving(status: 503)),
        cliExitFailure,
      );
      expect(requests.map((u) => '$u').toSet(), {
        'https://mirror.example/m/a.tflite',
        '$hfA/a.tflite',
        'https://mirror.example/m/other.tflite',
        '$hfOther/other.tflite',
      });
    });

    test('--out writes elsewhere and names the bundled() directory', () async {
      pubspec().writeAsStringSync(
        'name: app\nflutter:\n  uses-material-design: true\n',
      );
      expect(
        await run(['--models', 'b.tflite', '--out', 'assets/ml']),
        cliExitOk,
      );
      expect(
        modelFile('b.tflite', 'assets/ml').readAsBytesSync(),
        testFiles['b.tflite'],
      );
      expect(pubspec().readAsStringSync(), contains('    - assets/ml/\n'));
      expect(
        out.toString(),
        contains("TestModels.bundled(directory: 'assets/ml')"),
      );
    });
  });

  group('--auto (the default)', () {
    test('bundles what lib/ uses, prints why, adds the pubspec line', () async {
      pubspec().writeAsStringSync('name: app\n');
      writeLib('final d = TestDetector(variant: TestVariant.large);');
      modelFile('b.tflite').createSync(recursive: true);
      expect(await run([]), cliExitOk);
      expect(modelFile('a.tflite').existsSync(), isTrue);
      expect(modelFile('gh_only.tflite').existsSync(), isTrue);
      expect(modelFile('other.tflite').existsSync(), isFalse);
      final text = out.toString();
      expect(text, contains('lib/main.dart:1: TestDetector(...)'));
      expect(text, contains('Bundling 2 file(s): a.tflite, gh_only.tflite'));
      expect(text, contains('not needed by your code'));
      expect(
        pubspec().readAsStringSync(),
        'name: app\n\nflutter:\n  assets:\n    - assets/pkg_a/models/\n',
      );
      out.clear();
      expect(await run(['--auto']), cliExitOk);
      expect(out.toString(), contains('pubspec.yaml already lists'));
    });

    test('no lib/ folder: exit 1', () async {
      expect(await run([]), cliExitFailure);
      expect(err.toString(), contains('no lib/ folder'));
    });

    test('no use of the package: exit 1, nothing downloaded', () async {
      writeLib('void main() {}');
      expect(await run([]), cliExitFailure);
      expect(err.toString(), contains('no use of TestDetector'));
      expect(requests, isEmpty);
    });
  });

  group('addPubspecAsset', () {
    const entry = 'assets/pkg_a/models/';

    test('creates flutter: and assets: when missing', () {
      expect(
        addPubspecAsset('name: app\n', entry),
        'name: app\n\nflutter:\n  assets:\n    - assets/pkg_a/models/\n',
      );
      expect(
        addPubspecAsset(
          'name: app\nflutter:\n  uses-material-design: true\n',
          entry,
        ),
        'name: app\nflutter:\n  assets:\n    - assets/pkg_a/models/\n'
        '  uses-material-design: true\n',
      );
    });

    test('appends to an existing list, keeping its indentation', () {
      expect(
        addPubspecAsset(
          'flutter:\n    assets:\n      - a.png\n      - b/\n    fonts: []\n'
          'dev: x\n',
          entry,
        ),
        'flutter:\n    assets:\n      - a.png\n      - b/\n'
        '      - assets/pkg_a/models/\n    fonts: []\ndev: x\n',
      );
    });

    test('keeps item continuations with the item', () {
      expect(
        addPubspecAsset(
          'flutter:\n  assets:\n    - path: x/\n      flavors: [a]\n',
          entry,
        ),
        'flutter:\n  assets:\n    - path: x/\n      flavors: [a]\n'
        '    - assets/pkg_a/models/\n',
      );
    });

    test('an entry already listed is left alone', () {
      for (final listed in [
        'assets/pkg_a/models/',
        'assets/pkg_a/models',
        '"assets/pkg_a/models/"',
        "'assets/pkg_a/models/' # models",
      ]) {
        expect(
          addPubspecAsset('flutter:\n  assets:\n    - $listed\n', entry),
          isNull,
          reason: listed,
        );
      }
    });

    test('a parent folder does not count (folders are not recursive)', () {
      expect(
        addPubspecAsset('flutter:\n  assets:\n    - assets/\n', entry),
        'flutter:\n  assets:\n    - assets/\n    - assets/pkg_a/models/\n',
      );
    });

    test('keeps CRLF line endings', () {
      expect(
        addPubspecAsset(
          'name: app\r\nflutter:\r\n  assets:\r\n    - a/\r\n',
          entry,
        ),
        'name: app\r\nflutter:\r\n  assets:\r\n    - a/\r\n'
        '    - assets/pkg_a/models/\r\n',
      );
    });
  });
}
