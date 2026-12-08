// ignore_for_file: avoid_print

/// Concurrency and stress tests for FaceDetector.
///
/// Tests:
/// - Concurrent detection calls on same detector
/// - Multiple detectors running in parallel
/// - Rapid successive detection calls
/// - Memory stability under load
/// - Multiple images processed sequentially
/// - Stress testing with many faces
library;

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:face_detection_tflite/face_detection_tflite_native.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  const stressTimeout = Timeout(Duration(minutes: 5));

  late Map<String, Uint8List> testImages;

  setUpAll(() async {
    testImages = {};

    final imageFiles = [
      'assets/samples/landmark-ex1.jpg',
      'assets/samples/iris-detection-ex1.jpg',
      'assets/samples/iris-detection-ex2.jpg',
      'assets/samples/mesh-ex1.jpeg',
      'assets/samples/group-shot-bounding-box-ex1.jpeg',
    ];

    for (final path in imageFiles) {
      final data = await rootBundle.load(path);
      testImages[path] = data.buffer.asUint8List();
    }
  });

  group('Concurrent Detection Calls', () {
    test('should handle concurrent detectFaces calls safely', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes = testImages['assets/samples/landmark-ex1.jpg']!;

      final futures = List.generate(5, (i) {
        return detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.fast,
        );
      });

      final results = await Future.wait(futures);

      expect(results.length, 5);

      final nonEmpty = results.where((r) => r.isNotEmpty).length;
      expect(
        nonEmpty,
        greaterThan(0),
        reason: 'At least some concurrent calls should succeed',
      );

      print('Concurrent calls: $nonEmpty out of 5 returned faces');

      detector.dispose();
    }, timeout: stressTimeout);

    test('should handle concurrent calls with different modes', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes = testImages['assets/samples/landmark-ex1.jpg']!;

      final futures = [
        detector.detectFacesFromBytes(bytes, mode: FaceDetectionMode.fast),
        detector.detectFacesFromBytes(bytes, mode: FaceDetectionMode.standard),
        detector.detectFacesFromBytes(bytes, mode: FaceDetectionMode.full),
      ];

      final results = await Future.wait(futures);

      expect(results.length, 3);

      final fastResult = results[0];
      final standardResult = results[1];
      final fullResult = results[2];

      if (fastResult.isNotEmpty) {
        expect(fastResult.first.mesh, isNull);
      }
      if (standardResult.isNotEmpty) {
        expect(standardResult.first.mesh, isNotNull);
      }
      if (fullResult.isNotEmpty) {
        expect(fullResult.first.irisPoints, isNotEmpty);
      }

      detector.dispose();
    }, timeout: stressTimeout);

    test('should handle concurrent embedding calls', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes = testImages['assets/samples/landmark-ex1.jpg']!;

      final faces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(faces, isNotEmpty);

      final futures = List.generate(3, (i) {
        return detector.getFaceEmbedding(faces.first, bytes);
      });

      final embeddings = await Future.wait(futures);

      expect(embeddings.length, 3);
      for (int i = 1; i < embeddings.length; i++) {
        final similarity = FaceDetector.compareFaces(
          embeddings[0],
          embeddings[i],
        );
        expect(
          similarity,
          closeTo(1.0, 0.001),
          reason: 'Same face embeddings should be identical',
        );
      }

      detector.dispose();
    }, timeout: stressTimeout);
  });

  group('Multiple Detectors', () {
    test('should support multiple detectors in parallel', () async {
      final detector1 = FaceDetector();
      final detector2 = FaceDetector();
      final detector3 = FaceDetector();

      await Future.wait([
        detector1.initialize(loadModelBytes: FaceModelAssetLoader().call),
        detector2.initialize(loadModelBytes: FaceModelAssetLoader().call),
        detector3.initialize(loadModelBytes: FaceModelAssetLoader().call),
      ]);

      expect(detector1.isReady, true);
      expect(detector2.isReady, true);
      expect(detector3.isReady, true);

      final bytes = testImages['assets/samples/landmark-ex1.jpg']!;

      final futures = [
        detector1.detectFacesFromBytes(bytes, mode: FaceDetectionMode.fast),
        detector2.detectFacesFromBytes(bytes, mode: FaceDetectionMode.standard),
        detector3.detectFacesFromBytes(bytes, mode: FaceDetectionMode.full),
      ];

      final results = await Future.wait(futures);

      for (final result in results) {
        expect(result, isNotEmpty);
      }

      detector1.dispose();
      detector2.dispose();
      detector3.dispose();
    }, timeout: stressTimeout);

    test('should work with multiple detector instances', () async {
      final detector1 = FaceDetector();
      await detector1.initialize(loadModelBytes: FaceModelAssetLoader().call);
      final detector2 = FaceDetector();
      await detector2.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes = testImages['assets/samples/landmark-ex1.jpg']!;

      final futures = [
        detector1.detectFacesFromBytes(bytes, mode: FaceDetectionMode.full),
        detector2.detectFacesFromBytes(bytes, mode: FaceDetectionMode.full),
      ];

      final results = await Future.wait(futures);

      expect(results[0], isNotEmpty);
      expect(results[1], isNotEmpty);
      expect(results[0].length, results[1].length);

      await detector1.dispose();
      await detector2.dispose();
    }, timeout: stressTimeout);
  });

  group('Rapid Successive Calls', () {
    test('should handle rapid fire detection calls', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes = testImages['assets/samples/landmark-ex1.jpg']!;

      const numCalls = 20;
      final results = <List<Face>>[];

      for (int i = 0; i < numCalls; i++) {
        final faces = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.fast,
        );
        results.add(faces);
      }

      expect(results.length, numCalls);

      final counts = results.map((r) => r.length).toSet();
      expect(
        counts.length,
        1,
        reason: 'All rapid calls should return same face count',
      );

      print(
        'Rapid fire: $numCalls calls completed, all returned ${counts.first} face(s)',
      );

      detector.dispose();
    }, timeout: stressTimeout);

    test('should handle rapid mode switching', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes = testImages['assets/samples/landmark-ex1.jpg']!;

      for (int i = 0; i < 10; i++) {
        final mode = FaceDetectionMode.values[i % 3];
        final faces = await detector.detectFacesFromBytes(bytes, mode: mode);
        expect(faces, isNotEmpty, reason: 'Call $i with ${mode.name} failed');
      }

      detector.dispose();
    }, timeout: stressTimeout);

    test('should handle rapid image switching', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final images = testImages.values.toList();

      for (int i = 0; i < 15; i++) {
        final bytes = images[i % images.length];
        final faces = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.fast,
        );
        expect(faces, isNotNull, reason: 'Call $i failed');
      }

      detector.dispose();
    }, timeout: stressTimeout);
  });

  group('Memory Stability', () {
    test('should not leak memory with repeated detection', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes = testImages['assets/samples/landmark-ex1.jpg']!;

      const iterations = 50;

      for (int i = 0; i < iterations; i++) {
        final faces = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.full,
        );
        expect(faces, isNotEmpty);

        if (i % 10 == 0) {
          print('Memory test: ${i + 1}/$iterations iterations complete');
        }
      }

      print('Memory stability test passed: $iterations iterations');

      detector.dispose();
    }, timeout: stressTimeout);

    test('should not leak memory with repeated embedding generation', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes = testImages['assets/samples/landmark-ex1.jpg']!;

      final faces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(faces, isNotEmpty);

      const iterations = 30;

      for (int i = 0; i < iterations; i++) {
        final embedding = await detector.getFaceEmbedding(faces.first, bytes);
        expect(embedding.length, greaterThan(0));
      }

      print('Embedding memory test passed: $iterations iterations');

      detector.dispose();
    }, timeout: stressTimeout);

    test('should handle create/dispose cycles', () async {
      const cycles = 5;

      for (int i = 0; i < cycles; i++) {
        final detector = FaceDetector();
        await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

        final bytes = testImages['assets/samples/landmark-ex1.jpg']!;
        final faces = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.full,
        );
        expect(faces, isNotEmpty);

        detector.dispose();
      }

      print('Create/dispose cycles test passed: $cycles cycles');
    }, timeout: stressTimeout);
  });

  group('Multi-Face Stress Tests', () {
    test('should handle group photo detection repeatedly', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes =
          testImages['assets/samples/group-shot-bounding-box-ex1.jpeg']!;

      const iterations = 10;
      final faceCounts = <int>[];

      for (int i = 0; i < iterations; i++) {
        final faces = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.full,
        );
        faceCounts.add(faces.length);

        for (final face in faces) {
          expect(face.mesh, isNotNull);
          expect(face.mesh!.points.length, 468);
        }
      }

      expect(
        faceCounts.toSet().length,
        1,
        reason: 'Face count should be consistent',
      );

      print(
        'Multi-face stress test: Consistently detected ${faceCounts.first} faces',
      );

      detector.dispose();
    }, timeout: stressTimeout);

    test('should handle batch embeddings for all faces', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes =
          testImages['assets/samples/group-shot-bounding-box-ex1.jpeg']!;

      final faces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(faces.length, greaterThan(1));

      const iterations = 5;

      for (int i = 0; i < iterations; i++) {
        final embeddings = await detector.getFaceEmbeddings(faces, bytes);
        expect(embeddings.length, faces.length);

        final validCount = embeddings.where((e) => e != null).length;
        expect(validCount, greaterThan(0));
      }

      print('Batch embedding stress test passed');

      detector.dispose();
    }, timeout: stressTimeout);
  });

  group('FaceDetector Concurrency (multiple instances)', () {
    test('should handle concurrent calls on two detectors', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes = testImages['assets/samples/landmark-ex1.jpg']!;

      final futures = List.generate(5, (i) {
        return detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.fast,
        );
      });

      final results = await Future.wait(futures);

      expect(results.length, 5);

      final nonEmpty = results.where((r) => r.isNotEmpty).length;
      expect(nonEmpty, greaterThan(0));

      print('Concurrent: $nonEmpty out of 5 succeeded');

      await detector.dispose();
    }, timeout: stressTimeout);

    test('should handle rapid initialize/dispose cycles', () async {
      const cycles = 3;

      for (int i = 0; i < cycles; i++) {
        final detector = FaceDetector();
        await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

        final bytes = testImages['assets/samples/landmark-ex1.jpg']!;
        final faces = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.fast,
        );
        expect(faces, isNotEmpty);

        await detector.dispose();
      }

      print('Initialize/dispose cycles passed: $cycles cycles');
    }, timeout: stressTimeout);
  });

  group('Mixed Workload', () {
    test('should handle mixed detection and embedding workload', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final singleFaceBytes = testImages['assets/samples/landmark-ex1.jpg']!;
      final groupBytes =
          testImages['assets/samples/group-shot-bounding-box-ex1.jpeg']!;

      for (int i = 0; i < 10; i++) {
        final singleFaces = await detector.detectFacesFromBytes(
          singleFaceBytes,
          mode: FaceDetectionMode.fast,
        );
        expect(singleFaces, isNotEmpty);

        final embedding = await detector.getFaceEmbedding(
          singleFaces.first,
          singleFaceBytes,
        );
        expect(embedding.length, greaterThan(0));

        final groupFaces = await detector.detectFacesFromBytes(
          groupBytes,
          mode: FaceDetectionMode.standard,
        );
        expect(groupFaces.length, greaterThan(1));

        final fullFaces = await detector.detectFacesFromBytes(
          singleFaceBytes,
          mode: FaceDetectionMode.full,
        );
        expect(fullFaces.first.irisPoints, isNotEmpty);
      }

      print('Mixed workload test passed');

      detector.dispose();
    }, timeout: stressTimeout);
  });

  group('Error Recovery Under Load', () {
    test('should recover from invalid image during stress test', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final validBytes = testImages['assets/samples/landmark-ex1.jpg']!;
      final invalidBytes = Uint8List.fromList([1, 2, 3, 4, 5]);

      for (int i = 0; i < 10; i++) {
        if (i % 3 == 0) {
          try {
            await detector.detectFacesFromBytes(
              invalidBytes,
              mode: FaceDetectionMode.fast,
            );
          } catch (e) {
            // Expected - invalid bytes should fail; testing recovery
          }
        } else {
          final faces = await detector.detectFacesFromBytes(
            validBytes,
            mode: FaceDetectionMode.fast,
          );
          expect(
            faces,
            isNotEmpty,
            reason: 'Should recover and process valid image after error',
          );
        }
      }

      detector.dispose();
    }, timeout: stressTimeout);
  });

  group('Benchmark', () {
    test('FaceDetector detection latency under load', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final bytes = testImages['assets/samples/landmark-ex1.jpg']!;

      const warmupRuns = 3;
      const benchmarkRuns = 10;

      for (int i = 0; i < warmupRuns; i++) {
        await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.full,
        );
      }

      final times = <int>[];
      for (int i = 0; i < benchmarkRuns; i++) {
        final sw = Stopwatch()..start();
        await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.full,
        );
        sw.stop();
        times.add(sw.elapsedMicroseconds);
      }

      final avg = times.reduce((a, b) => a + b) / benchmarkRuns / 1000;

      print('\nBenchmark Results ($benchmarkRuns runs, full mode):');
      print('  FaceDetector: ${avg.toStringAsFixed(2)} ms');

      await detector.dispose();
    }, timeout: stressTimeout);
  });
}
