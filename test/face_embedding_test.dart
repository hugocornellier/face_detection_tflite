import 'dart:typed_data';
import 'dart:math' as math;
import 'package:flutter_test/flutter_test.dart';
import 'package:face_detection_tflite/src/native/face_native_lib.dart';
import 'test_config.dart';

/// Unit tests for FaceEmbedding static methods and utility functions.
///
/// Tests cover:
/// - cosineSimilarity() - distance metric for face comparison
/// - euclideanDistance() - alternative distance metric
/// - computeEmbeddingTransform() - the face alignment for the embedder
/// - Edge cases and error handling
void main() {
  globalTestSetup();

  group('FaceEmbedding.cosineSimilarity', () {
    test('should return 1.0 for identical vectors', () {
      final embedding = Float32List.fromList([0.5, 0.5, 0.5, 0.5]);
      final similarity = FaceEmbedding.cosineSimilarity(embedding, embedding);
      expect(similarity, closeTo(1.0, 0.0001));
    });

    test(
      'should return 1.0 for parallel vectors with different magnitudes',
      () {
        final a = Float32List.fromList([1.0, 2.0, 3.0]);
        final b = Float32List.fromList([2.0, 4.0, 6.0]);
        final similarity = FaceEmbedding.cosineSimilarity(a, b);
        expect(similarity, closeTo(1.0, 0.0001));
      },
    );

    test('should return -1.0 for opposite vectors', () {
      final a = Float32List.fromList([1.0, 0.0, 0.0]);
      final b = Float32List.fromList([-1.0, 0.0, 0.0]);
      final similarity = FaceEmbedding.cosineSimilarity(a, b);
      expect(similarity, closeTo(-1.0, 0.0001));
    });

    test('should return 0.0 for orthogonal vectors', () {
      final a = Float32List.fromList([1.0, 0.0, 0.0]);
      final b = Float32List.fromList([0.0, 1.0, 0.0]);
      final similarity = FaceEmbedding.cosineSimilarity(a, b);
      expect(similarity, closeTo(0.0, 0.0001));
    });

    test('should handle normalized vectors correctly', () {
      final a = Float32List.fromList([1.0, 0.0]);
      final b = Float32List.fromList([
        math.cos(math.pi / 4),
        math.sin(math.pi / 4),
      ]);

      final similarity = FaceEmbedding.cosineSimilarity(a, b);
      expect(similarity, closeTo(math.cos(math.pi / 4), 0.0001));
    });

    test('should throw ArgumentError for mismatched dimensions', () {
      final a = Float32List.fromList([1.0, 2.0, 3.0]);
      final b = Float32List.fromList([1.0, 2.0]);

      expect(
        () => FaceEmbedding.cosineSimilarity(a, b),
        throwsA(
          isA<ArgumentError>().having(
            (e) => e.message,
            'message',
            contains('dimensions must match'),
          ),
        ),
      );
    });

    test('should return 0.0 for zero vector', () {
      final a = Float32List.fromList([0.0, 0.0, 0.0]);
      final b = Float32List.fromList([1.0, 2.0, 3.0]);

      final similarity = FaceEmbedding.cosineSimilarity(a, b);
      expect(similarity, 0.0);
    });

    test('should handle very small values without precision issues', () {
      final a = Float32List.fromList([1e-10, 1e-10, 1e-10]);
      final b = Float32List.fromList([1e-10, 1e-10, 1e-10]);

      final similarity = FaceEmbedding.cosineSimilarity(a, b);
      expect(similarity, closeTo(1.0, 0.0001));
    });

    test('should handle the face embedding dimension (256)', () {
      final random = math.Random(42);
      final a = Float32List.fromList(
        List.generate(256, (_) => random.nextDouble()),
      );
      final b = Float32List.fromList(
        List.generate(256, (_) => random.nextDouble()),
      );

      final similarity = FaceEmbedding.cosineSimilarity(a, b);

      expect(similarity, greaterThanOrEqualTo(-1.0));
      expect(similarity, lessThanOrEqualTo(1.0));
    });
  });

  group('FaceEmbedding.euclideanDistance', () {
    test('should return 0.0 for identical vectors', () {
      final embedding = Float32List.fromList([0.5, 0.5, 0.5, 0.5]);
      final distance = FaceEmbedding.euclideanDistance(embedding, embedding);
      expect(distance, closeTo(0.0, 0.0001));
    });

    test('should calculate correct distance for simple vectors', () {
      final a = Float32List.fromList([0.0, 0.0, 0.0]);
      final b = Float32List.fromList([3.0, 4.0, 0.0]);

      final distance = FaceEmbedding.euclideanDistance(a, b);
      expect(distance, closeTo(5.0, 0.0001));
    });

    test('should calculate correct distance for unit vectors', () {
      final a = Float32List.fromList([1.0, 0.0]);
      final b = Float32List.fromList([0.0, 1.0]);

      final distance = FaceEmbedding.euclideanDistance(a, b);
      expect(distance, closeTo(math.sqrt(2), 0.0001));
    });

    test('should throw ArgumentError for mismatched dimensions', () {
      final a = Float32List.fromList([1.0, 2.0, 3.0]);
      final b = Float32List.fromList([1.0, 2.0]);

      expect(
        () => FaceEmbedding.euclideanDistance(a, b),
        throwsA(
          isA<ArgumentError>().having(
            (e) => e.message,
            'message',
            contains('dimensions must match'),
          ),
        ),
      );
    });

    test('should handle normalized embeddings correctly', () {
      final a = Float32List.fromList([1.0, 0.0]);
      final angle = math.pi / 3;
      final b = Float32List.fromList([math.cos(angle), math.sin(angle)]);

      final distance = FaceEmbedding.euclideanDistance(a, b);
      final expectedDistance = 2 * math.sin(angle / 2);
      expect(distance, closeTo(expectedDistance, 0.0001));
    });

    test('should be symmetric', () {
      final a = Float32List.fromList([1.0, 2.0, 3.0, 4.0, 5.0]);
      final b = Float32List.fromList([5.0, 4.0, 3.0, 2.0, 1.0]);

      final distAB = FaceEmbedding.euclideanDistance(a, b);
      final distBA = FaceEmbedding.euclideanDistance(b, a);

      expect(distAB, closeTo(distBA, 0.0001));
    });

    test('should handle the face embedding dimension (256)', () {
      final random = math.Random(42);
      List<double> randomUnit(int dim) {
        final v = List.generate(dim, (_) => random.nextDouble() - 0.5);
        final norm = math.sqrt(v.fold(0.0, (sum, x) => sum + x * x));
        return v.map((x) => x / norm).toList();
      }

      final a = Float32List.fromList(randomUnit(256));
      final b = Float32List.fromList(randomUnit(256));

      final distance = FaceEmbedding.euclideanDistance(a, b);

      expect(distance, greaterThanOrEqualTo(0.0));
      expect(distance, lessThanOrEqualTo(2.0));
    });

    test('should handle zero vector', () {
      final a = Float32List.fromList([0.0, 0.0, 0.0]);
      final b = Float32List.fromList([1.0, 1.0, 1.0]);

      final distance = FaceEmbedding.euclideanDistance(a, b);
      expect(distance, closeTo(math.sqrt(3), 0.0001));
    });

    test('should satisfy triangle inequality', () {
      final a = Float32List.fromList([0.0, 0.0]);
      final b = Float32List.fromList([1.0, 0.0]);
      final c = Float32List.fromList([0.5, 0.5]);

      final ab = FaceEmbedding.euclideanDistance(a, b);
      final bc = FaceEmbedding.euclideanDistance(b, c);
      final ac = FaceEmbedding.euclideanDistance(a, c);

      expect(ac, lessThanOrEqualTo(ab + bc + 0.0001));
      expect(ab, lessThanOrEqualTo(ac + bc + 0.0001));
      expect(bc, lessThanOrEqualTo(ab + ac + 0.0001));
    });
  });

  group('FaceDetector.compareFaces and faceDistance consistency', () {
    test(
      'similarity and distance should be inversely related for normalized vectors',
      () {
        final angles = [
          0.0,
          math.pi / 6,
          math.pi / 4,
          math.pi / 3,
          math.pi / 2,
        ];

        for (final angle in angles) {
          final a = Float32List.fromList([1.0, 0.0]);
          final b = Float32List.fromList([math.cos(angle), math.sin(angle)]);

          final similarity = FaceDetector.compareFaces(a, b);
          final distance = FaceDetector.faceDistance(a, b);

          expect(similarity, closeTo(math.cos(angle), 0.001));
          expect(distance, closeTo(2 * math.sin(angle / 2), 0.001));
        }
      },
    );

    test(
      'identical embeddings should have similarity 1.0 and distance 0.0',
      () {
        final embedding = Float32List.fromList(
          List.generate(256, (i) => math.sin(i.toDouble())),
        );

        double norm = 0.0;
        for (final v in embedding) {
          norm += v * v;
        }
        norm = math.sqrt(norm);
        final normalized = Float32List.fromList(
          embedding.map((v) => v / norm).toList(),
        );

        final similarity = FaceDetector.compareFaces(normalized, normalized);
        final distance = FaceDetector.faceDistance(normalized, normalized);

        expect(similarity, closeTo(1.0, 0.0001));
        expect(distance, closeTo(0.0, 0.0001));
      },
    );
  });

  group('computeEmbeddingTransform', () {
    // The ArcFace 5-point template (112x112 crop), and where each point
    // lands in the 128x128 Intel crop: ((x - 8) * 128 / 96, y * 128 / 112).
    const arc = <List<double>>[
      [38.2946, 51.6963],
      [73.5318, 51.5014],
      [56.0252, 71.7366],
      [41.5493, 92.3655],
      [70.7299, 92.2041],
    ];
    List<double> target(List<double> p, [int r = 128]) => [
      (p[0] - 8) * r / 96,
      p[1] * r / 112,
    ];
    final List<double> mouthCentre = [
      (arc[3][0] + arc[4][0]) / 2,
      (arc[3][1] + arc[4][1]) / 2,
    ];
    List<double> apply(List<double> m, double x, double y) => [
      m[0] * x + m[1] * y + m[2],
      m[3] * x + m[4] * y + m[5],
    ];
    void expectPoint(List<double> got, List<double> want) {
      expect(got[0], closeTo(want[0], 1e-6));
      expect(got[1], closeTo(want[1], 1e-6));
    }

    test('eyes already on the template map to the crop targets', () {
      final m = computeEmbeddingTransform(
        leftEye: Point(arc[0][0], arc[0][1]),
        rightEye: Point(arc[1][0], arc[1][1]),
      );
      expect(m, hasLength(6));
      expectPoint(apply(m, arc[0][0], arc[0][1]), target(arc[0]));
      expectPoint(apply(m, arc[1][0], arc[1][1]), target(arc[1]));
    });

    test('the 2-point fit puts both eyes exactly on their targets', () {
      final m = computeEmbeddingTransform(
        leftEye: Point(310.0, 420.0),
        rightEye: Point(402.5, 395.0),
      );
      expectPoint(apply(m, 310.0, 420.0), target(arc[0]));
      expectPoint(apply(m, 402.5, 395.0), target(arc[1]));
    });

    test('the 4-point fit recovers an exact similarity', () {
      // Place the template points in an image with a known similarity
      // (scale 2.3, rotation 25 degrees, shift), then fit them back.
      final double a = 2.3 * math.cos(25 * math.pi / 180);
      final double b = 2.3 * math.sin(25 * math.pi / 180);
      Point place(List<double> p) =>
          Point(a * p[0] - b * p[1] + 140.0, b * p[0] + a * p[1] + 60.0);
      final le = place(arc[0]);
      final re = place(arc[1]);
      final nose = place(arc[2]);
      final mouth = place(mouthCentre);
      final m = computeEmbeddingTransform(
        leftEye: le,
        rightEye: re,
        noseTip: nose,
        mouth: mouth,
      );
      expectPoint(apply(m, le.x, le.y), target(arc[0]));
      expectPoint(apply(m, re.x, re.y), target(arc[1]));
      expectPoint(apply(m, nose.x, nose.y), target(arc[2]));
      expectPoint(apply(m, mouth.x, mouth.y), target(mouthCentre));
    });

    test('without a nose tip or mouth it uses the two eyes', () {
      final twoPoint = computeEmbeddingTransform(
        leftEye: Point(100.0, 100.0),
        rightEye: Point(160.0, 110.0),
      );
      final noMouth = computeEmbeddingTransform(
        leftEye: Point(100.0, 100.0),
        rightEye: Point(160.0, 110.0),
        noseTip: Point(130.0, 140.0),
      );
      for (int i = 0; i < 6; i++) {
        expect(noMouth[i], closeTo(twoPoint[i], 1e-12));
      }
    });

    test('outputSize scales the crop targets', () {
      final m = computeEmbeddingTransform(
        leftEye: Point(50.0, 80.0),
        rightEye: Point(90.0, 80.0),
        outputSize: 256,
      );
      expectPoint(apply(m, 50.0, 80.0), target(arc[0], 256));
      expectPoint(apply(m, 90.0, 80.0), target(arc[1], 256));
    });

    test('the transform keeps a rotated face upright', () {
      // Eyes on a 45 degree line: the fitted rotation undoes it, so the
      // eyes land on the same row of the crop.
      final m = computeEmbeddingTransform(
        leftEye: Point(100.0, 100.0),
        rightEye: Point(170.0, 170.0),
      );
      final l = apply(m, 100.0, 100.0);
      final r = apply(m, 170.0, 170.0);
      expect((l[1] - r[1]).abs(), lessThan(0.5));
      expect(r[0], greaterThan(l[0]));
    });
  });

  group('similarityTransformFit', () {
    test('maps two points exactly', () {
      final s = similarityTransformFit(
        [0.0, 0.0, 10.0, 0.0],
        [5.0, 5.0, 5.0, 25.0],
      );
      expect(s[0] * 10.0 + s[1] * 0.0 + s[2], closeTo(5.0, 1e-9));
      expect(s[3] * 10.0 + s[4] * 0.0 + s[5], closeTo(25.0, 1e-9));
      expect(s[2], closeTo(5.0, 1e-9));
      expect(s[5], closeTo(5.0, 1e-9));
      // Pure similarity: [a, -b, tx, b, a, ty].
      expect(s[1], closeTo(-s[3], 1e-12));
      expect(s[0], closeTo(s[4], 1e-12));
    });

    test('rejects coincident or mismatched points', () {
      expect(
        () =>
            similarityTransformFit([1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]),
        throwsArgumentError,
      );
      expect(
        () => similarityTransformFit([0.0, 0.0, 1.0, 1.0], [0.0, 0.0]),
        throwsArgumentError,
      );
    });
  });

  group('AlignedRoi', () {
    test('should store alignment parameters correctly', () {
      const aligned = AlignedRoi(100.0, 150.0, 200.0, 0.5);

      expect(aligned.cx, 100.0);
      expect(aligned.cy, 150.0);
      expect(aligned.size, 200.0);
      expect(aligned.theta, 0.5);
    });
  });
}
