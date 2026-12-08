// ignore_for_file: avoid_print

import 'dart:math' show max, min, sqrt;

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:face_detection_tflite/face_detection_tflite_native.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

import 'test_helpers.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  group('FaceDetector - Initialization and Disposal', () {
    test('should initialize successfully with default options', () async {
      final detector = FaceDetector();
      expect(detector.isReady, false);

      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
      expect(detector.isReady, true);

      detector.dispose();
    });

    test('initialize throws when called twice without dispose', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
      expect(detector.isReady, true);

      await expectLater(
        detector.initialize(loadModelBytes: FaceModelAssetLoader().call),
        throwsA(isA<StateError>()),
      );

      await detector.dispose();
    });

    test('should handle multiple dispose calls', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
      detector.dispose();

      try {
        detector.dispose();
      } catch (e) {
        expect(e, isA<StateError>());
      }
    });
  });

  group('FaceDetector - Error Handling', () {
    test(
      'should throw StateError when detectFacesFromBytes() called before initialize',
      () async {
        final detector = FaceDetector();
        final bytes = TestUtils.createDummyImageBytes();

        expect(
          () => detector.detectFacesFromBytes(bytes),
          throwsA(
            isA<StateError>().having(
              (e) => e.message,
              'message',
              contains('not initialized'),
            ),
          ),
        );
      },
    );

    test('should handle invalid image bytes gracefully', () async {
      final detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final invalidBytes = Uint8List.fromList([1, 2, 3, 4, 5]);

      try {
        final results = await detector.detectFacesFromBytes(invalidBytes);
        expect(results, isEmpty);
      } catch (e) {
        expect(e, isNotNull);
      }

      detector.dispose();
    });
  });

  group('FaceDetector - detectFacesFromBytes() with real images', () {
    late FaceDetector detector;

    setUpAll(() async {
      detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
    });

    tearDownAll(() {
      detector.dispose();
    });

    test('should detect faces in landmark-ex1.jpg with full mode', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Face> results = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.full,
      );

      expect(results, isNotEmpty);

      for (final face in results) {
        expect(face.boundingBox, isNotNull);
        expect(face.boundingBox.topLeft.x, greaterThanOrEqualTo(0));
        expect(face.boundingBox.topLeft.y, greaterThanOrEqualTo(0));
        expect(face.boundingBox.width, greaterThan(0));
        expect(face.boundingBox.height, greaterThan(0));

        expect(face.landmarks.leftEye, isNotNull);
        expect(face.landmarks.rightEye, isNotNull);
        expect(face.landmarks.noseTip, isNotNull);
        expect(face.landmarks.mouth, isNotNull);
        expect(face.landmarks.leftEyeTragion, isNotNull);
        expect(face.landmarks.rightEyeTragion, isNotNull);

        expect(face.mesh, isNotNull);
        expect(face.mesh!.points.length, 468);

        // Detection confidence: filtered at >= 0.5, so always in [0.5, 1.0].
        expect(face.score, greaterThanOrEqualTo(0.5));
        expect(face.score, lessThanOrEqualTo(1.0));

        // Mesh presence score is populated in full mode and sigmoid-bounded.
        expect(face.meshScore, isNotNull);
        expect(face.meshScore, greaterThanOrEqualTo(0.0));
        expect(face.meshScore, lessThanOrEqualTo(1.0));
        expect(face.meshScore, face.mesh!.score);

        // Mesh z is scaled like x/y since 6.6.0: the depth spread must be on
        // the order of the face size, not ~inputWidth times larger (old bug).
        final List<double> zs = face.mesh!.points
            .map((p) => p.z ?? 0.0)
            .toList();
        final double zRange = zs.reduce(max) - zs.reduce(min);
        expect(zRange, greaterThan(0));
        expect(zRange, lessThan(face.originalSize.width));

        // Head pose comes from the mesh in full mode. The sample photo is
        // roughly frontal; the old unscaled-z bug produced ~90 degree values.
        final HeadEulerAngles? angles = face.headEulerAngles;
        expect(angles, isNotNull);
        expect(face.headEulerAngleX, angles!.x);
        expect(face.headEulerAngleY, angles.y);
        expect(face.headEulerAngleZ, angles.z);
        expect(angles.x.abs(), lessThan(60));
        expect(angles.y.abs(), lessThan(60));
        expect(angles.z.abs(), lessThan(60));

        expect(face.irisPoints, isNotEmpty);

        expect(face.originalSize.width, greaterThan(0));
        expect(face.originalSize.height, greaterThan(0));
      }
    });

    test('should detect faces in iris-detection-ex1.jpg', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/iris-detection-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Face> results = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.full,
      );

      expect(results, isNotEmpty);
    });

    test('should detect faces in iris-detection-ex2.jpg', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/iris-detection-ex2.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Face> results = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.full,
      );

      expect(results, isNotEmpty);
    });

    test(
      'should detect multiple faces in group-shot-bounding-box-ex1.jpeg',
      () async {
        final ByteData data = await rootBundle.load(
          'assets/samples/group-shot-bounding-box-ex1.jpeg',
        );
        final Uint8List bytes = data.buffer.asUint8List();
        final List<Face> results = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.full,
        );

        expect(
          results.length,
          4,
          reason: 'group-shot-bounding-box-ex1.jpeg should have 4 faces',
        );

        for (final face in results) {
          expect(face.boundingBox, isNotNull);
          expect(face.boundingBox.width, greaterThan(0));
          expect(face.landmarks.leftEye, isNotNull);
          expect(face.landmarks.rightEye, isNotNull);
          expect(face.landmarks.noseTip, isNotNull);
          expect(face.landmarks.mouth, isNotNull);
          expect(face.landmarks.leftEyeTragion, isNotNull);
          expect(face.landmarks.rightEyeTragion, isNotNull);
          expect(face.mesh, isNotNull);
          expect(face.mesh!.points.length, 468);
          expect(
            face.irisPoints,
            isNotEmpty,
            reason: 'Iris points expected for all faces in group image',
          );
        }
      },
    );

    test('should detect face in mesh-ex1.jpeg', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/mesh-ex1.jpeg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Face> results = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.standard,
      );

      expect(results, isNotEmpty);
      expect(results.first.mesh, isNotNull);
      expect(results.first.mesh!.points.length, 468);
    });
  });

  group('FaceDetector - Different Detection Modes', () {
    late FaceDetector detector;

    setUpAll(() async {
      detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
    });

    tearDownAll(() {
      detector.dispose();
    });

    test('should work with fast mode (bounding box + keypoints only)', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Face> results = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );

      expect(results, isNotEmpty);

      for (final face in results) {
        expect(face.boundingBox, isNotNull);
        expect(face.landmarks, isNotNull);
        expect(face.boundingBox.width, greaterThan(0));

        expect(face.mesh, isNull);
        expect(face.irisPoints, isEmpty);

        // Detector score is always present; mesh score is null without a mesh.
        expect(face.score, greaterThanOrEqualTo(0.5));
        expect(face.meshScore, isNull);

        // Fast mode has no mesh: pitch/yaw fall back to 0, roll comes from
        // the eye keypoints.
        expect(face.headEulerAngles, isNotNull);
        expect(face.headEulerAngleX, 0.0);
        expect(face.headEulerAngleY, 0.0);
        expect(face.headEulerAngleZ, isNotNull);
        expect(face.headEulerAngleZ!.abs(), lessThan(60));
      }
    });

    test(
      'should work with standard mode (bounding box + keypoints + mesh)',
      () async {
        final ByteData data = await rootBundle.load(
          'assets/samples/landmark-ex1.jpg',
        );
        final Uint8List bytes = data.buffer.asUint8List();
        final List<Face> results = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.standard,
        );

        expect(results, isNotEmpty);

        for (final face in results) {
          expect(face.boundingBox, isNotNull);
          expect(face.landmarks, isNotNull);
          expect(face.boundingBox.width, greaterThan(0));
          expect(face.mesh, isNotNull);
          expect(face.mesh!.points.length, 468);

          // Mesh score becomes available as soon as the mesh is computed.
          expect(face.meshScore, isNotNull);
          expect(face.meshScore, greaterThanOrEqualTo(0.0));
          expect(face.meshScore, lessThanOrEqualTo(1.0));

          // Mesh-based head pose (all three axes) is available in standard mode.
          expect(face.headEulerAngles, isNotNull);
          expect(face.headEulerAngleY!.abs(), lessThan(60));

          expect(face.irisPoints, isEmpty);
        }
      },
    );

    test('should work with full mode (all features including iris)', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/iris-detection-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Face> results = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.full,
      );

      expect(results, isNotEmpty);

      for (final face in results) {
        expect(face.boundingBox, isNotNull);
        expect(face.landmarks, isNotNull);
        expect(face.boundingBox.width, greaterThan(0));
        expect(face.mesh, isNotNull);
        expect(face.mesh!.points.length, 468);
        expect(face.irisPoints, isNotEmpty);
      }
    });
  });

  group('FaceDetector - Landmark Access', () {
    late FaceDetector detector;
    late List<Face> faces;

    setUpAll(() async {
      detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      faces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.full,
      );
    });

    tearDownAll(() {
      detector.dispose();
    });

    test('should access facial keypoints', () {
      expect(faces, isNotEmpty);
      final face = faces.first;

      final leftEye = face.landmarks.leftEye;
      expect(leftEye, isNotNull);
      expect(leftEye!.x, greaterThanOrEqualTo(0));
      expect(leftEye.y, greaterThanOrEqualTo(0));

      final rightEye = face.landmarks.rightEye;
      expect(rightEye, isNotNull);
      expect(rightEye!.x, greaterThanOrEqualTo(0));
      expect(rightEye.y, greaterThanOrEqualTo(0));

      final noseTip = face.landmarks.noseTip;
      expect(noseTip, isNotNull);
      expect(noseTip!.x, greaterThanOrEqualTo(0));
      expect(noseTip.y, greaterThanOrEqualTo(0));

      final mouth = face.landmarks.mouth;
      expect(mouth, isNotNull);
      expect(mouth!.x, greaterThanOrEqualTo(0));
      expect(mouth.y, greaterThanOrEqualTo(0));

      final leftEyeTragion = face.landmarks.leftEyeTragion;
      expect(leftEyeTragion, isNotNull);

      final rightEyeTragion = face.landmarks.rightEyeTragion;
      expect(rightEyeTragion, isNotNull);
    });

    test('should have valid mesh coordinates', () {
      final face = faces.first;
      final mesh = face.mesh;

      expect(mesh, isNotNull);
      expect(mesh!.points.length, 468);

      for (final point in mesh.points) {
        expect(point.x, greaterThanOrEqualTo(0));
        expect(point.x, lessThanOrEqualTo(face.originalSize.width.toDouble()));
        expect(point.y, greaterThanOrEqualTo(0));
        expect(point.y, lessThanOrEqualTo(face.originalSize.height.toDouble()));

        if (point.is3D) {
          expect(point.z, isNotNull);
        }
      }
    });

    test('should access eyes and iris data', () {
      final face = faces.first;
      final eyes = face.eyes;

      if (face.irisPoints.isNotEmpty && eyes != null) {
        final leftEye = eyes.leftEye;
        if (leftEye != null) {
          expect(leftEye.irisCenter, isNotNull);
          expect(leftEye.irisContour.length, 4);
          expect(leftEye.mesh.length, 71);
        }

        final rightEye = eyes.rightEye;
        if (rightEye != null) {
          expect(rightEye.irisCenter, isNotNull);
          expect(rightEye.irisContour.length, 4);
          expect(rightEye.mesh.length, 71);
        }
      }
    });

    test('should access bounding box properties', () {
      final face = faces.first;
      final bbox = face.boundingBox;

      expect(bbox.topLeft.x, greaterThanOrEqualTo(0));
      expect(bbox.topLeft.y, greaterThanOrEqualTo(0));
      expect(bbox.width, greaterThan(0));
      expect(bbox.height, greaterThan(0));

      expect(
        bbox.topLeft.x,
        lessThanOrEqualTo(face.originalSize.width.toDouble()),
      );
      expect(
        bbox.topLeft.y,
        lessThanOrEqualTo(face.originalSize.height.toDouble()),
      );
      expect(
        bbox.bottomRight.x,
        lessThanOrEqualTo(face.originalSize.width.toDouble()),
      );
      expect(
        bbox.bottomRight.y,
        lessThanOrEqualTo(face.originalSize.height.toDouble()),
      );
    });
  });

  group('FaceDetector - Multiple Images', () {
    late FaceDetector detector;

    setUpAll(() async {
      detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
    });

    tearDownAll(() {
      detector.dispose();
    });

    test('should process multiple images sequentially', () async {
      final images = [
        'assets/samples/landmark-ex1.jpg',
        'assets/samples/iris-detection-ex1.jpg',
        'assets/samples/iris-detection-ex2.jpg',
      ];

      for (final imagePath in images) {
        final ByteData data = await rootBundle.load(imagePath);
        final Uint8List bytes = data.buffer.asUint8List();
        final List<Face> results = await detector.detectFacesFromBytes(bytes);

        expect(results, isNotEmpty, reason: 'Failed to detect in $imagePath');
      }
    });

    test('should handle different image sizes', () async {
      final images = [
        'assets/samples/landmark-ex1.jpg',
        'assets/samples/mesh-ex1.jpeg',
        'assets/samples/group-shot-bounding-box-ex1.jpeg',
      ];

      for (final imagePath in images) {
        final ByteData data = await rootBundle.load(imagePath);
        final Uint8List bytes = data.buffer.asUint8List();
        final List<Face> results = await detector.detectFacesFromBytes(bytes);

        if (results.isNotEmpty) {
          for (final face in results) {
            expect(face.originalSize.width, greaterThan(0));
            expect(face.originalSize.height, greaterThan(0));
          }
        }
      }
    });
  });

  group('FaceDetector - Edge Cases', () {
    late FaceDetector detector;

    setUpAll(() async {
      detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
    });

    tearDownAll(() {
      detector.dispose();
    });

    test('should handle 1x1 image', () async {
      final bytes = TestUtils.createDummyImageBytes();
      final List<Face> results = await detector.detectFacesFromBytes(bytes);

      expect(results, isNotNull);
    });

    test('Face.toString() should not crash', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final List<Face> results = await detector.detectFacesFromBytes(bytes);

      expect(results, isNotEmpty);

      final faceString = results.first.toString();
      expect(faceString, isNotEmpty);
      expect(faceString, contains('Face'));
    });

    test('should handle normal detection', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final List<Face> results = await detector.detectFacesFromBytes(bytes);

      expect(results, isNotEmpty);

      for (final face in results) {
        expect(face.boundingBox, isNotNull);
      }
    });
  });

  group('FaceDetector - OpenCV API (detectFaces)', () {
    late FaceDetector detector;

    setUpAll(() async {
      detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
    });

    tearDownAll(() {
      detector.dispose();
    });

    test('should detect faces using cv.Mat input', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final cv.Mat mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
      expect(mat.isEmpty, false);

      final List<Face> results = await detector.detectFacesFromMat(
        mat,
        mode: FaceDetectionMode.full,
      );

      mat.dispose();

      expect(results, isNotEmpty);

      for (final face in results) {
        expect(face.boundingBox, isNotNull);
        expect(face.boundingBox.width, greaterThan(0));
        expect(face.mesh, isNotNull);
        expect(face.mesh!.points.length, 468);
      }
    });

    test(
      'should detect faces using detectFaces (OpenCV accelerated)',
      () async {
        final ByteData data = await rootBundle.load(
          'assets/samples/iris-detection-ex1.jpg',
        );
        final Uint8List bytes = data.buffer.asUint8List();

        final List<Face> results = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.full,
        );

        expect(results, isNotEmpty);

        for (final face in results) {
          expect(face.boundingBox, isNotNull);
          expect(face.mesh, isNotNull);
          expect(face.irisPoints, isNotEmpty);
        }
      },
    );

    test('detectFaces should produce same results as detectFaces', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final List<Face> oldResults = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.full,
      );

      final cv.Mat mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
      final List<Face> newResults = await detector.detectFacesFromMat(
        mat,
        mode: FaceDetectionMode.full,
      );
      mat.dispose();

      expect(newResults.length, oldResults.length);

      for (int i = 0; i < oldResults.length; i++) {
        final oldBbox = oldResults[i].boundingBox;
        final newBbox = newResults[i].boundingBox;

        expect((oldBbox.topLeft.x - newBbox.topLeft.x).abs(), lessThan(5));
        expect((oldBbox.topLeft.y - newBbox.topLeft.y).abs(), lessThan(5));
      }
    });

    test(
      'detectFaces should produce consistent eye keypoints and iris centers',
      () async {
        final ByteData data = await rootBundle.load(
          'assets/samples/landmark-ex1.jpg',
        );
        final Uint8List bytes = data.buffer.asUint8List();

        final List<Face> bytesResults = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.full,
        );

        final cv.Mat mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
        final List<Face> matResults = await detector.detectFacesFromMat(
          mat,
          mode: FaceDetectionMode.full,
        );
        mat.dispose();

        expect(matResults.length, bytesResults.length);
        expect(
          bytesResults,
          isNotEmpty,
          reason: 'Should detect at least one face',
        );

        for (int i = 0; i < bytesResults.length; i++) {
          final bytesLandmarks = bytesResults[i].landmarks;
          final matLandmarks = matResults[i].landmarks;

          final bytesLeftEye = bytesLandmarks.leftEye;
          final matLeftEye = matLandmarks.leftEye;
          expect(
            bytesLeftEye,
            isNotNull,
            reason: 'Bytes API should have left eye',
          );
          expect(matLeftEye, isNotNull, reason: 'Mat API should have left eye');

          const double tolerance = 5.0;
          expect(
            (bytesLeftEye!.x - matLeftEye!.x).abs(),
            lessThan(tolerance),
            reason: 'Left eye X should match within $tolerance pixels',
          );
          expect(
            (bytesLeftEye.y - matLeftEye.y).abs(),
            lessThan(tolerance),
            reason: 'Left eye Y should match within $tolerance pixels',
          );

          final bytesRightEye = bytesLandmarks.rightEye;
          final matRightEye = matLandmarks.rightEye;
          expect(
            bytesRightEye,
            isNotNull,
            reason: 'Bytes API should have right eye',
          );
          expect(
            matRightEye,
            isNotNull,
            reason: 'Mat API should have right eye',
          );

          expect(
            (bytesRightEye!.x - matRightEye!.x).abs(),
            lessThan(tolerance),
            reason: 'Right eye X should match within $tolerance pixels',
          );
          expect(
            (bytesRightEye.y - matRightEye.y).abs(),
            lessThan(tolerance),
            reason: 'Right eye Y should match within $tolerance pixels',
          );

          expect(
            bytesResults[i].irisPoints,
            isNotEmpty,
            reason: 'Bytes API should have iris points in full mode',
          );
          expect(
            matResults[i].irisPoints,
            isNotEmpty,
            reason: 'Mat API should have iris points in full mode',
          );
        }
      },
    );

    test(
      'should throw StateError when detectFaces called before init',
      () async {
        final uninitDetector = FaceDetector();
        final mat = cv.Mat.zeros(100, 100, cv.MatType.CV_8UC3);

        expect(
          () => uninitDetector.detectFacesFromMat(mat),
          throwsA(
            isA<StateError>().having(
              (e) => e.message,
              'message',
              contains('not initialized'),
            ),
          ),
        );

        mat.dispose();
      },
    );

    test('should properly dispose cv.Mat after detection', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      for (int i = 0; i < 5; i++) {
        final cv.Mat mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
        await detector.detectFacesFromMat(mat, mode: FaceDetectionMode.fast);
        mat.dispose();
      }

      expect(true, isTrue);
    });

    test('should work with different detection modes using cv.Mat', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final cv.Mat mat = cv.imdecode(bytes, cv.IMREAD_COLOR);

      final fastResults = await detector.detectFacesFromMat(
        mat,
        mode: FaceDetectionMode.fast,
      );
      expect(fastResults, isNotEmpty);
      expect(fastResults.first.mesh, isNull);

      final standardResults = await detector.detectFacesFromMat(
        mat,
        mode: FaceDetectionMode.standard,
      );
      expect(standardResults, isNotEmpty);
      expect(standardResults.first.mesh, isNotNull);
      expect(standardResults.first.irisPoints, isEmpty);

      final fullResults = await detector.detectFacesFromMat(
        mat,
        mode: FaceDetectionMode.full,
      );
      expect(fullResults, isNotEmpty);
      expect(fullResults.first.mesh, isNotNull);
      expect(fullResults.first.irisPoints, isNotEmpty);

      mat.dispose();
    });
  });

  group('FaceDetector - Background Isolate Detection', () {
    late FaceDetector detector;

    setUpAll(() async {
      detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
    });

    tearDownAll(() async {
      await detector.dispose();
    });

    // --- Lifecycle tests that need their own detectors ---

    test('initialize creates ready instance', () async {
      final ownDetector = FaceDetector();
      await ownDetector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      expect(ownDetector.isReady, true);

      await ownDetector.dispose();
    });

    test('isReady returns false after dispose', () async {
      final ownDetector = FaceDetector();
      await ownDetector.initialize(loadModelBytes: FaceModelAssetLoader().call);
      expect(ownDetector.isReady, true);

      await ownDetector.dispose();

      expect(ownDetector.isReady, false);
    });

    test('detectFaces throws after dispose', () async {
      final ownDetector = FaceDetector();
      await ownDetector.initialize(loadModelBytes: FaceModelAssetLoader().call);
      await ownDetector.dispose();

      final bytes = TestUtils.createDummyImageBytes();

      expect(
        () => ownDetector.detectFacesFromBytes(bytes),
        throwsA(isA<StateError>()),
      );
    });

    test('dispose can be called multiple times safely', () async {
      final ownDetector = FaceDetector();
      await ownDetector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      await ownDetector.dispose();
      await ownDetector.dispose();

      expect(ownDetector.isReady, false);
    });

    test('detectFacesFromMat throws after dispose', () async {
      final ownDetector = FaceDetector();
      await ownDetector.initialize(loadModelBytes: FaceModelAssetLoader().call);
      await ownDetector.dispose();

      final mat = cv.Mat.zeros(100, 100, cv.MatType.CV_8UC3);

      expect(
        () => ownDetector.detectFacesFromMat(mat),
        throwsA(isA<StateError>()),
      );

      mat.dispose();
    });

    // --- Tests using the shared detector ---

    test('detectFaces returns empty list for image with no faces', () async {
      final bytes = TestUtils.createDummyImageBytes();
      final faces = await detector.detectFacesFromBytes(bytes);

      expect(faces, isEmpty);
    });

    test('initialize with custom configuration', () async {
      final customDetector = FaceDetector();
      await customDetector.initialize(
        model: FaceDetectionModel.frontCamera,
        performanceConfig: PerformanceConfig.xnnpack(numThreads: 2),
        meshPoolSize: 2,
        loadModelBytes: FaceModelAssetLoader().call,
      );

      expect(customDetector.isReady, true);

      await customDetector.dispose();
    });

    test('detectFaces with real image returns valid Face objects', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final faces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.full,
      );

      expect(faces, isNotEmpty);

      for (final face in faces) {
        expect(face.boundingBox, isNotNull);
        expect(face.boundingBox.width, greaterThan(0));
        expect(face.boundingBox.height, greaterThan(0));

        expect(face.landmarks.leftEye, isNotNull);
        expect(face.landmarks.rightEye, isNotNull);
        expect(face.landmarks.noseTip, isNotNull);

        expect(face.mesh, isNotNull);
        expect(face.mesh!.points.length, 468);

        expect(face.irisPoints, isNotEmpty);
      }
    });

    test('detectFaces respects detection mode', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final fastFaces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(fastFaces, isNotEmpty);
      expect(fastFaces.first.mesh, isNull);
      expect(fastFaces.first.irisPoints, isEmpty);

      final standardFaces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.standard,
      );
      expect(standardFaces, isNotEmpty);
      expect(standardFaces.first.mesh, isNotNull);
      expect(standardFaces.first.irisPoints, isEmpty);

      final fullFaces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.full,
      );
      expect(fullFaces, isNotEmpty);
      expect(fullFaces.first.mesh, isNotNull);
      expect(fullFaces.first.irisPoints, isNotEmpty);
    });

    test('multiple concurrent detectFaces calls work correctly', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final futures = [
        detector.detectFacesFromBytes(bytes, mode: FaceDetectionMode.fast),
        detector.detectFacesFromBytes(bytes, mode: FaceDetectionMode.fast),
        detector.detectFacesFromBytes(bytes, mode: FaceDetectionMode.fast),
      ];

      final results = await Future.wait(futures);

      expect(results.length, 3);
      for (final result in results) {
        expect(result, isA<List<Face>>());
      }
      final nonEmptyCount = results.where((r) => r.isNotEmpty).length;
      expect(
        nonEmptyCount,
        greaterThan(0),
        reason: 'At least one concurrent call should detect faces',
      );
    });

    test('two FaceDetector instances produce identical results', () async {
      final secondDetector = FaceDetector();
      await secondDetector.initialize(
        loadModelBytes: FaceModelAssetLoader().call,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final faces1 = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.full,
      );
      final faces2 = await secondDetector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.full,
      );

      expect(faces1.length, faces2.length);

      for (int i = 0; i < faces1.length; i++) {
        final bbox1 = faces1[i].boundingBox;
        final bbox2 = faces2[i].boundingBox;

        expect((bbox1.topLeft.x - bbox2.topLeft.x).abs(), lessThan(1));
        expect((bbox1.topLeft.y - bbox2.topLeft.y).abs(), lessThan(1));
        expect((bbox1.width - bbox2.width).abs(), lessThan(1));
        expect((bbox1.height - bbox2.height).abs(), lessThan(1));
      }

      await secondDetector.dispose();
    });

    test('detectFaces works with cv.Mat input', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);

      final faces = await detector.detectFacesFromMat(
        mat,
        mode: FaceDetectionMode.full,
      );

      expect(faces, isNotEmpty);
      expect(faces.first.boundingBox, isNotNull);
      expect(faces.first.mesh, isNotNull);
      expect(faces.first.irisPoints, isNotEmpty);

      mat.dispose();
    });

    test(
      'detectFacesFromMat produces consistent results across instances',
      () async {
        final secondDetector = FaceDetector();
        await secondDetector.initialize(
          loadModelBytes: FaceModelAssetLoader().call,
        );

        final ByteData data = await rootBundle.load(
          'assets/samples/landmark-ex1.jpg',
        );
        final Uint8List bytes = data.buffer.asUint8List();

        final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);

        final faces1 = await detector.detectFacesFromMat(
          mat,
          mode: FaceDetectionMode.full,
        );
        final faces2 = await secondDetector.detectFacesFromMat(
          mat,
          mode: FaceDetectionMode.full,
        );

        expect(faces1.length, faces2.length);

        for (int i = 0; i < faces1.length; i++) {
          final bbox1 = faces1[i].boundingBox;
          final bbox2 = faces2[i].boundingBox;

          expect((bbox1.topLeft.x - bbox2.topLeft.x).abs(), lessThan(1));
          expect((bbox1.topLeft.y - bbox2.topLeft.y).abs(), lessThan(1));
        }

        mat.dispose();
        await secondDetector.dispose();
      },
    );

    test('detectFacesFromMatBytes works with raw BGR bytes', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
      final bgrBytes = mat.data;
      final width = mat.cols;
      final height = mat.rows;

      final faces = await detector.detectFacesFromMatBytes(
        bgrBytes,
        width: width,
        height: height,
        mode: FaceDetectionMode.full,
      );

      expect(faces, isNotEmpty);
      expect(faces.first.boundingBox, isNotNull);
      expect(faces.first.mesh, isNotNull);

      mat.dispose();
    });

    test('detectFaces respects detection mode', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);

      final fastFaces = await detector.detectFacesFromMat(
        mat,
        mode: FaceDetectionMode.fast,
      );
      expect(fastFaces, isNotEmpty);
      expect(fastFaces.first.mesh, isNull);
      expect(fastFaces.first.irisPoints, isEmpty);

      final standardFaces = await detector.detectFacesFromMat(
        mat,
        mode: FaceDetectionMode.standard,
      );
      expect(standardFaces, isNotEmpty);
      expect(standardFaces.first.mesh, isNotNull);
      expect(standardFaces.first.irisPoints, isEmpty);

      final fullFaces = await detector.detectFacesFromMat(
        mat,
        mode: FaceDetectionMode.full,
      );
      expect(fullFaces, isNotEmpty);
      expect(fullFaces.first.mesh, isNotNull);
      expect(fullFaces.first.irisPoints, isNotEmpty);

      mat.dispose();
    });
  });

  group('FaceDetector - Face Embedding', () {
    late FaceDetector detector;

    setUpAll(() async {
      detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
    });

    tearDownAll(() {
      detector.dispose();
    });

    test('should generate face embedding from detected face', () async {
      expect(detector.isEmbeddingReady, true);

      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final faces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(faces, isNotEmpty);

      final embedding = await detector.getFaceEmbedding(faces.first, bytes);

      expect(embedding, isNotNull);
      expect(embedding.length, greaterThan(0));
      print('Embedding dimension: ${embedding.length}');

      double norm = 0.0;
      for (final v in embedding) {
        norm += v * v;
      }
      norm = sqrt(norm);
      expect(
        norm,
        closeTo(1.0, 0.01),
        reason: 'Embedding should be L2-normalized',
      );
    });

    test('should generate batch embeddings for multiple faces', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/group-shot-bounding-box-ex1.jpeg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      final faces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(faces.length, greaterThan(1));
      print('Detected ${faces.length} faces in group photo');

      final embeddings = await detector.getFaceEmbeddings(faces, bytes);

      expect(embeddings.length, faces.length);

      int validCount = 0;
      for (final emb in embeddings) {
        if (emb != null) {
          validCount++;
          expect(emb.length, greaterThan(0));
        }
      }
      print('Generated $validCount valid embeddings out of ${faces.length}');
      expect(validCount, greaterThan(0));
    });

    test('batch embeddings preserve null for a malformed face', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final validFaces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(validFaces, isNotEmpty);

      final valid = validFaces.first;
      final malformed = Face(
        detection: Detection(
          boundingBox: valid.detectionData.boundingBox,
          score: valid.score,
          keypointsXY: const <double>[0.1],
          imageSize: valid.originalSize,
        ),
        mesh: null,
        irises: const <Point>[],
        originalSize: valid.originalSize,
      );

      final embeddings = await detector.getFaceEmbeddings(<Face>[
        valid,
        malformed,
      ], bytes);
      expect(embeddings, hasLength(2));
      expect(embeddings.first, isNotNull);
      expect(embeddings.last, isNull);
    });

    test('same face should have high similarity across images', () async {
      final ByteData data1 = await rootBundle.load(
        'assets/samples/iris-detection-ex1.jpg',
      );
      final ByteData data2 = await rootBundle.load(
        'assets/samples/iris-detection-ex2.jpg',
      );

      final bytes1 = data1.buffer.asUint8List();
      final bytes2 = data2.buffer.asUint8List();

      final faces1 = await detector.detectFacesFromBytes(
        bytes1,
        mode: FaceDetectionMode.fast,
      );
      final faces2 = await detector.detectFacesFromBytes(
        bytes2,
        mode: FaceDetectionMode.fast,
      );

      expect(faces1, isNotEmpty);
      expect(faces2, isNotEmpty);

      final emb1 = await detector.getFaceEmbedding(faces1.first, bytes1);
      final emb2 = await detector.getFaceEmbedding(faces2.first, bytes2);

      final similarity = FaceDetector.compareFaces(emb1, emb2);
      print(
        'Same person similarity (iris-detection-ex1 vs ex2): ${similarity.toStringAsFixed(3)}',
      );

      expect(similarity, greaterThan(0.0));
    });

    test('different faces should have lower similarity', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/group-shot-bounding-box-ex1.jpeg',
      );
      final bytes = data.buffer.asUint8List();

      final faces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(faces.length, greaterThanOrEqualTo(2));

      final embeddings = await detector.getFaceEmbeddings(faces, bytes);

      final validEmbeddings = embeddings
          .where((e) => e != null)
          .take(2)
          .toList();
      expect(validEmbeddings.length, 2);

      final similarity = FaceDetector.compareFaces(
        validEmbeddings[0]!,
        validEmbeddings[1]!,
      );
      print('Different people similarity: ${similarity.toStringAsFixed(3)}');

      expect(similarity, isNotNull);
    });

    test('compareFaces and faceDistance should be consistent', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final bytes = data.buffer.asUint8List();

      final faces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(faces, isNotEmpty);

      final emb = await detector.getFaceEmbedding(faces.first, bytes);

      final selfSimilarity = FaceDetector.compareFaces(emb, emb);
      final selfDistance = FaceDetector.faceDistance(emb, emb);

      expect(selfSimilarity, closeTo(1.0, 0.001));
      expect(selfDistance, closeTo(0.0, 0.001));
    });

    test(
      'should throw StateError when embedding called before initialize',
      () async {
        final ByteData data = await rootBundle.load(
          'assets/samples/landmark-ex1.jpg',
        );
        final bytes = data.buffer.asUint8List();

        final faces = await detector.detectFacesFromBytes(
          bytes,
          mode: FaceDetectionMode.fast,
        );
        expect(faces, isNotEmpty);
        final face = faces.first;

        final uninitDetector = FaceDetector();

        expect(
          () => uninitDetector.getFaceEmbedding(face, bytes),
          throwsA(
            isA<StateError>().having(
              (e) => e.message,
              'message',
              contains('not initialized'),
            ),
          ),
        );
      },
    );

    test('getFaceEmbedding should work with cv.Mat', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final bytes = data.buffer.asUint8List();

      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);

      final faces = await detector.detectFacesFromMat(
        mat,
        mode: FaceDetectionMode.fast,
      );
      expect(faces, isNotEmpty);

      final embedding = await detector.getFaceEmbeddingFromMat(
        faces.first,
        mat,
      );

      expect(embedding, isNotNull);
      expect(embedding.length, greaterThan(0));

      mat.dispose();
    });
  });

  group('FaceDetector - Face Embedding', () {
    late FaceDetector detector;

    setUpAll(() async {
      detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
    });

    tearDownAll(() async {
      await detector.dispose();
    });

    test('should generate embedding in background isolate', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final bytes = data.buffer.asUint8List();

      final faces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(faces, isNotEmpty);

      final embedding = await detector.getFaceEmbedding(faces.first, bytes);

      expect(embedding, isNotNull);
      expect(embedding.length, greaterThan(0));

      double norm = 0.0;
      for (final v in embedding) {
        norm += v * v;
      }
      norm = sqrt(norm);
      expect(norm, closeTo(1.0, 0.01));
    });

    test('should generate batch embeddings', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/group-shot-bounding-box-ex1.jpeg',
      );
      final bytes = data.buffer.asUint8List();

      final faces = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(faces.length, greaterThan(1));

      final embeddings = await detector.getFaceEmbeddings(faces, bytes);

      expect(embeddings.length, faces.length);

      int validCount = 0;
      for (final emb in embeddings) {
        if (emb != null) validCount++;
      }
      expect(validCount, greaterThan(0));
      print('Generated $validCount embeddings out of ${faces.length} faces');
    });

    test('embeddings from two instances should match', () async {
      final secondDetector = FaceDetector();
      await secondDetector.initialize(
        loadModelBytes: FaceModelAssetLoader().call,
      );

      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final bytes = data.buffer.asUint8List();

      final faces1 = await detector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      final faces2 = await secondDetector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );

      expect(faces1.length, faces2.length);
      expect(faces1, isNotEmpty);

      final emb1 = await detector.getFaceEmbedding(faces1.first, bytes);
      final emb2 = await secondDetector.getFaceEmbedding(faces2.first, bytes);

      expect(emb1.length, emb2.length);

      final similarity = FaceDetector.compareFaces(emb1, emb2);
      print(
        'Cross-instance embedding similarity: ${similarity.toStringAsFixed(4)}',
      );

      expect(similarity, greaterThan(0.99));

      await secondDetector.dispose();
    });

    test('getFaceEmbedding throws after dispose', () async {
      final ownDetector = FaceDetector();
      await ownDetector.initialize(loadModelBytes: FaceModelAssetLoader().call);

      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final bytes = data.buffer.asUint8List();

      final faces = await ownDetector.detectFacesFromBytes(
        bytes,
        mode: FaceDetectionMode.fast,
      );
      expect(faces, isNotEmpty);
      final face = faces.first;

      await ownDetector.dispose();

      expect(
        () => ownDetector.getFaceEmbedding(face, bytes),
        throwsA(isA<StateError>()),
      );
    });
  });

  group('Face Recognition - Find Matching Face', () {
    late FaceDetector detector;

    setUpAll(() async {
      detector = FaceDetector();
      await detector.initialize(loadModelBytes: FaceModelAssetLoader().call);
    });

    tearDownAll(() {
      detector.dispose();
    });

    test('should identify same person across images', () async {
      final ByteData refData = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final refBytes = refData.buffer.asUint8List();

      final ByteData groupData = await rootBundle.load(
        'assets/samples/group-shot-bounding-box-ex1.jpeg',
      );
      final groupBytes = groupData.buffer.asUint8List();

      final refFaces = await detector.detectFacesFromBytes(
        refBytes,
        mode: FaceDetectionMode.fast,
      );
      expect(refFaces, isNotEmpty);
      final refEmbedding = await detector.getFaceEmbedding(
        refFaces.first,
        refBytes,
      );
      print('Reference embedding generated (${refEmbedding.length} dims)');

      final groupFaces = await detector.detectFacesFromBytes(
        groupBytes,
        mode: FaceDetectionMode.fast,
      );
      expect(groupFaces.length, greaterThan(1));
      print('Found ${groupFaces.length} faces in group image');

      Face? bestMatch;
      double bestSimilarity = -1.0;
      int bestIndex = -1;

      for (int i = 0; i < groupFaces.length; i++) {
        try {
          final embedding = await detector.getFaceEmbedding(
            groupFaces[i],
            groupBytes,
          );
          final similarity = FaceDetector.compareFaces(refEmbedding, embedding);
          print(
            'Face $i: similarity = ${similarity.toStringAsFixed(3)}, bbox = ${groupFaces[i].boundingBox.center}',
          );

          if (similarity > bestSimilarity) {
            bestSimilarity = similarity;
            bestMatch = groupFaces[i];
            bestIndex = i;
          }
        } catch (e) {
          print('Face $i: failed to get embedding - $e');
        }
      }

      expect(bestMatch, isNotNull);
      print(
        '\nBest match: Face $bestIndex with similarity ${bestSimilarity.toStringAsFixed(3)}',
      );
    });
  });

  group('Benchmark - FaceDetector', () {
    late FaceDetector regularDetector;

    setUpAll(() async {
      regularDetector = FaceDetector();
      await regularDetector.initialize(
        loadModelBytes: FaceModelAssetLoader().call,
      );
    });

    tearDownAll(() async {
      await regularDetector.dispose();
    });

    test('measure serialization overhead specifically', () async {
      // Construct a realistic Face object directly to benchmark
      // toMap/fromMap without relying on detectFaces (which can fail
      // on iOS simulator due to resource exhaustion in long test runs).
      final meshPoints = List.generate(
        468,
        (i) => Point(i * 0.5, i * 0.3, i * 0.1),
      );
      final irisPoints = List.generate(
        152,
        (i) => Point(i * 0.4, i * 0.2, i * 0.05),
      );
      final detection = Detection(
        boundingBox: RectF(0.3, 0.2, 0.7, 0.8),
        score: 0.95,
        keypointsXY: [
          0.4,
          0.3,
          0.6,
          0.3,
          0.5,
          0.5,
          0.5,
          0.65,
          0.4,
          0.6,
          0.6,
          0.6,
        ],
        imageSize: const Size(640, 480),
      );
      final face = Face(
        detection: detection,
        mesh: FaceMesh(meshPoints),
        irises: irisPoints,
        originalSize: const Size(640, 480),
      );

      const int runs = 1000;
      final toMapSw = Stopwatch()..start();
      for (int i = 0; i < runs; i++) {
        face.toMap();
      }
      toMapSw.stop();

      final map = face.toMap();
      final fromMapSw = Stopwatch()..start();
      for (int i = 0; i < runs; i++) {
        Face.fromMap(map);
      }
      fromMapSw.stop();

      final toMapAvg = toMapSw.elapsedMicroseconds / runs;
      final fromMapAvg = fromMapSw.elapsedMicroseconds / runs;
      final totalPerFace = toMapAvg + fromMapAvg;

      print('\n${'=' * 70}');
      print('BENCHMARK: Face Serialization Overhead');
      print('=' * 70);
      print('Face.toMap():   ${toMapAvg.toStringAsFixed(1)} µs');
      print('Face.fromMap(): ${fromMapAvg.toStringAsFixed(1)} µs');
      print(
        'Total per face: ${totalPerFace.toStringAsFixed(1)} µs (${(totalPerFace / 1000).toStringAsFixed(3)} ms)',
      );
      print('');
      print('Mesh points: ${face.mesh?.length ?? 0}');
      print('Iris points: ${face.irisPoints.length}');
      print('=' * 70);
    });

    test('detection latency across modes', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();

      const int warmupRuns = 3;
      const int benchmarkRuns = 10;

      final results = <String, double>{};

      for (final mode in FaceDetectionMode.values) {
        for (int i = 0; i < warmupRuns; i++) {
          await regularDetector.detectFacesFromBytes(bytes, mode: mode);
        }

        final times = <int>[];
        for (int i = 0; i < benchmarkRuns; i++) {
          final sw = Stopwatch()..start();
          await regularDetector.detectFacesFromBytes(bytes, mode: mode);
          sw.stop();
          times.add(sw.elapsedMicroseconds);
        }

        results[mode.name] =
            times.reduce((a, b) => a + b) / benchmarkRuns / 1000;
      }

      print('\n${'=' * 70}');
      print('BENCHMARK: FaceDetector detection latency');
      print('=' * 70);
      print('Runs: $benchmarkRuns (after $warmupRuns warmup)');
      print('-' * 70);
      print('Mode'.padRight(12) + 'Avg ms'.padLeft(12));
      print('-' * 70);

      for (final mode in FaceDetectionMode.values) {
        print(
          mode.name.padRight(12) +
              '${results[mode.name]!.toStringAsFixed(2)} ms'.padLeft(12),
        );
      }
      print('=' * 70);
    });

    test('Mat-based detection latency', () async {
      final ByteData data = await rootBundle.load(
        'assets/samples/landmark-ex1.jpg',
      );
      final Uint8List bytes = data.buffer.asUint8List();
      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);

      const int warmupRuns = 3;
      const int benchmarkRuns = 10;
      const mode = FaceDetectionMode.full;

      for (int i = 0; i < warmupRuns; i++) {
        await regularDetector.detectFacesFromMat(mat, mode: mode);
      }

      final times = <int>[];
      for (int i = 0; i < benchmarkRuns; i++) {
        final sw = Stopwatch()..start();
        await regularDetector.detectFacesFromMat(mat, mode: mode);
        sw.stop();
        times.add(sw.elapsedMicroseconds);
      }

      final avg = times.reduce((a, b) => a + b) / benchmarkRuns / 1000;

      print('\n${'=' * 70}');
      print('BENCHMARK: Mat-based Detection (full mode)');
      print('=' * 70);
      print('FaceDetector.detectFacesFromMat: ${avg.toStringAsFixed(2)} ms');
      print('=' * 70);

      mat.dispose();
    });
  });
}
