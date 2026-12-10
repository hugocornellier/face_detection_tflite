import 'package:flutter_test/flutter_test.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_usage_scanner.dart';

import 'test_manifest.dart';

/// The `--auto` token scanner, on the test manifest: trigger `TestDetector`,
/// base file a.tflite, `variant: TestVariant.standard` (b.tflite, the
/// default) or `.large` (gh_only.tflite), only when `enableVariant` is true,
/// and the tokens `embed` (other.tflite) and `TestVariant.values`.
void main() {
  List<String> filesOf(String code) =>
      scanModelUsage(testManifest, {'lib/main.dart': code}).files;

  test('no trigger: not used, no files', () {
    final scan = scanModelUsage(testManifest, {
      'lib/main.dart': 'void main() { print(1); }',
    });
    expect(scan.used, isFalse);
    expect(scan.files, isEmpty);
  });

  test('a bare call needs the defaults', () {
    expect(filesOf('final d = TestDetector();'), ['a.tflite', 'b.tflite']);
  });

  test('a constant enum value selects its file', () {
    expect(filesOf('final d = TestDetector(variant: TestVariant.large);'), [
      'a.tflite',
      'gh_only.tflite',
    ]);
    expect(
      filesOf('final d = TestDetector(variant: TestVariant . standard);'),
      ['a.tflite', 'b.tflite'],
    );
  });

  test('dot shorthand is understood', () {
    expect(filesOf('final d = TestDetector(variant: .large);'), [
      'a.tflite',
      'gh_only.tflite',
    ]);
  });

  test('named constructors and static methods count as calls', () {
    expect(filesOf('await TestDetector.create(variant: TestVariant.large);'), [
      'a.tflite',
      'gh_only.tflite',
    ]);
  });

  test('a false gate drops the gated option', () {
    expect(
      filesOf(
        'TestDetector(enableVariant: false, variant: TestVariant.large);',
      ),
      ['a.tflite'],
    );
  });

  test('an option argument is not counted again as a token', () {
    // TestVariant.large is also a token; inside the call, the gate decides.
    expect(
      filesOf(
        'TestDetector(enableVariant: false, variant: TestVariant.large);',
      ),
      ['a.tflite'],
    );
    expect(filesOf('TestDetector(variant: .standard);'), [
      'a.tflite',
      'b.tflite',
    ]);
    // Outside a call's option arguments, the token still counts.
    expect(
      filesOf(
        'TestDetector(enableVariant: false);\n'
        'final v = TestVariant.large;',
      ),
      ['a.tflite', 'gh_only.tflite'],
    );
    expect(
      filesOf(
        'TestDetector(enableVariant: false, onDone: () => '
        'use(TestVariant.large));',
      ),
      ['a.tflite', 'gh_only.tflite'],
    );
  });

  test('a non-constant value takes every value, and says so', () {
    final scan = scanModelUsage(testManifest, {
      'lib/main.dart': 'TestDetector(variant: chosen);',
    });
    expect(scan.files, ['a.tflite', 'b.tflite', 'gh_only.tflite']);
    expect(
      scan.reasons.join('\n'),
      contains('`chosen` is not a constant, so every value'),
    );
  });

  test('a non-constant gate keeps the gated option', () {
    expect(
      filesOf('TestDetector(enableVariant: on, variant: TestVariant.large);'),
      ['a.tflite', 'gh_only.tflite'],
    );
  });

  test('only top-level arguments of the call count', () {
    expect(
      filesOf('''
TestDetector(
  config: Config(variant: TestVariant.large, items: [1, (2)]),
  variant: TestVariant.standard,
);'''),
      // The call's own option is standard (b.tflite); the nested
      // TestVariant.large is not an option of the call, so it only counts
      // as the token (gh_only.tflite), conservatively.
      ['a.tflite', 'b.tflite', 'gh_only.tflite'],
    );
    final scan = scanModelUsage(testManifest, {
      'lib/main.dart':
          'TestDetector(config: Config(variant: TestVariant.large), '
          'variant: TestVariant.standard);',
    });
    expect(
      scan.reasons.any((r) => r.contains('[variant: standard] variant')),
      isTrue,
      reason: scan.reasons.join('\n'),
    );
  });

  test('comments and strings are ignored', () {
    final scan = scanModelUsage(testManifest, {
      'lib/main.dart': '''
// TestDetector(variant: TestVariant.large)
/* TestDetector() /* nested */ embed */
final s = 'TestDetector(variant: TestVariant.large)';
final r = r"embed \\";
final t = """
TestDetector()
""";
''',
    });
    expect(scan.used, isFalse);
  });

  test('similar identifiers do not match', () {
    expect(
      scanModelUsage(testManifest, {
        'lib/main.dart': 'MyTestDetector(); TestDetectorCore(); x.embedded;',
      }).used,
      isFalse,
    );
  });

  test('mentioned but never called: the defaults, with a note', () {
    final scan = scanModelUsage(testManifest, {
      'lib/main.dart': 'TestDetector? detector;',
    });
    expect(scan.used, isTrue);
    expect(scan.files, ['a.tflite', 'b.tflite']);
    expect(scan.reasons.join('\n'), contains('never called'));
  });

  test('tokens add their files anywhere; calls are combined', () {
    final scan = scanModelUsage(testManifest, {
      'lib/a.dart': 'final d = TestDetector();',
      'lib/b.dart': '\n\nfinal v = await d.embed(face);',
      'lib/c.dart': 'TestDetector(variant: TestVariant.large);',
    });
    expect(scan.files, [
      'a.tflite',
      'b.tflite',
      'gh_only.tflite',
      'other.tflite',
    ]);
    expect(scan.reasons, contains('lib/b.dart:3: uses embed -> other.tflite'));
    expect(
      scan.reasons.any((r) => r.startsWith('lib/c.dart:1: TestDetector(...)')),
      isTrue,
    );
  });

  test('an enum type token needs every value', () {
    expect(filesOf('TestDetector(); for (final v in TestVariant.values) {}'), [
      'a.tflite',
      'b.tflite',
      'gh_only.tflite',
    ]);
  });

  test('stripCommentsAndStrings keeps every line break', () {
    const source = "a // x\n/* b\n c */ 'd\\'e' \"\"\"f\ng\"\"\" h";
    final stripped = stripCommentsAndStrings(source);
    expect(stripped.length, source.length);
    expect('\n'.allMatches(stripped).length, 3);
    expect(stripped, isNot(contains('x')));
    expect(stripped, isNot(contains('e')));
    expect(stripped, isNot(contains('g')));
    expect(stripped, contains('h'));
  });
}
