import 'package:flutter_test/flutter_test.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_loading_core.dart';

/// Attempt summaries, overall reasons and progress fractions.
void main() {
  ModelAttempt attempt(String host, ModelErrorReason reason, [int? status]) =>
      ModelAttempt(
        host: host,
        reason: reason,
        detail: 'detail',
        statusCode: status,
      );

  group('summarizeAttempts', () {
    test('counts repeated outcomes per host', () {
      expect(
        summarizeAttempts([
          attempt('bundle', ModelErrorReason.notBundled),
          for (var i = 0; i < 3; i++)
            attempt('GitHub', ModelErrorReason.httpError, 503),
          for (var i = 0; i < 3; i++)
            attempt('Hugging Face', ModelErrorReason.offline),
        ]),
        'no bundled copy; GitHub 3x 503; Hugging Face 3x offline',
      );
    });

    test('a single attempt has no count; changes start a new part', () {
      expect(
        summarizeAttempts([
          attempt('GitHub', ModelErrorReason.notFound, 404),
          attempt('Hugging Face', ModelErrorReason.timeout),
          attempt('Hugging Face', ModelErrorReason.checksumMismatch),
          attempt('Hugging Face', ModelErrorReason.checksumMismatch),
        ]),
        'GitHub 404; Hugging Face timeout; Hugging Face 2x wrong SHA-256',
      );
    });

    test('notAllowed prints its outcome only', () {
      expect(
        summarizeAttempts([
          attempt('bundle', ModelErrorReason.notBundled),
          attempt('allowedModels', ModelErrorReason.notAllowed),
        ]),
        'no bundled copy; not allowed',
      );
    });

    test('an empty list gives an empty line', () {
      expect(summarizeAttempts(const []), '');
    });
  });

  group('overallReason', () {
    ModelErrorReason of(List<ModelErrorReason> reasons) =>
        overallReason([for (final r in reasons) attempt('h', r)]);

    test('rules', () {
      expect(of([]), ModelErrorReason.notFound);
      expect(of([ModelErrorReason.notBundled]), ModelErrorReason.notFound);
      expect(
        of([ModelErrorReason.offline, ModelErrorReason.checksumMismatch]),
        ModelErrorReason.checksumMismatch,
      );
      expect(
        of([ModelErrorReason.notBundled, ModelErrorReason.offline]),
        ModelErrorReason.offline,
      );
      expect(
        of([ModelErrorReason.offline, ModelErrorReason.timeout]),
        ModelErrorReason.timeout,
      );
      expect(
        of([ModelErrorReason.notFound, ModelErrorReason.notFound]),
        ModelErrorReason.notFound,
      );
      expect(
        of([ModelErrorReason.notFound, ModelErrorReason.offline]),
        ModelErrorReason.httpError,
      );
      expect(of([ModelErrorReason.httpError]), ModelErrorReason.httpError);
    });
  });

  test('ModelAttempt.outcome and toString', () {
    expect(attempt('h', ModelErrorReason.httpError).outcome, 'HTTP error');
    expect(attempt('h', ModelErrorReason.httpError, 429).outcome, '429');
    final withUri = ModelAttempt(
      host: 'GitHub',
      uri: Uri.parse('https://x.example/a'),
      reason: ModelErrorReason.offline,
      detail: 'Network error.',
    );
    expect(withUri.toString(), 'GitHub (https://x.example/a): Network error.');
  });

  test('ModelException.toString carries the message', () {
    const e = ModelException(
      reason: ModelErrorReason.notFound,
      file: 'a.tflite',
      message: 'a.tflite: GitHub 404.',
    );
    expect(e.toString(), 'ModelException: a.tflite: GitHub 404.');
    expect(e.attempts, isEmpty);
  });

  test('ModelDownloadProgress.fraction', () {
    ModelDownloadProgress p(int bytes, int total) => ModelDownloadProgress(
      file: 'a',
      fileIndex: 0,
      fileCount: 1,
      fileBytes: bytes,
      fileTotal: total,
      bytes: bytes,
      totalBytes: total,
    );
    expect(p(0, 0).fraction, 1.0);
    expect(p(50, 200).fraction, 0.25);
    expect(p(300, 200).fraction, 1.0);
    expect(p(200, 200).toString(), contains('100.0%'));
  });
}
