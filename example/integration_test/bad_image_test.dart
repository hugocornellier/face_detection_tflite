// Images OpenCV cannot use must be refused before they reach it. OpenCV reports
// them with a C++ exception, and with the Linux engine of Flutter 3.50 any C++
// exception ends the whole app (flutter/flutter#196402). Each input has its own
// test for each way in, so that such an end points at the input that caused it.

import 'dart:io';

import 'package:face_detection_tflite/face_detection_tflite_native.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  late FaceDetector detector;
  late Uint8List photo;

  setUpAll(() async {
    final file = await rootBundle.load('assets/samples/landmark-ex1.jpg');
    photo = file.buffer.asUint8List();
    detector = await FaceDetector.create(withSegmentation: true);
  });
  tearDownAll(() => detector.dispose());

  cv.Mat blank(int width, int height) =>
      cv.Mat.zeros(height, width, cv.MatType.CV_8UC3);

  Uint8List encoded(String type, int width, int height) {
    final mat = blank(width, height);
    final (_, bytes) = cv.imencode(type, mat);
    mat.dispose();
    return bytes;
  }

  CameraFrame frame(int width, int height) => CameraFrame(
    bytes: Uint8List(width * height * 4),
    width: width,
    height: height,
    strideCols: width,
    conversion: CameraFrameConversion.bgra2bgr,
  );

  final tooThin = throwsA(
    isA<StateError>().having(
      (e) => e.message,
      'message',
      contains('empty or too thin'),
    ),
  );

  final undecodable = <String, Uint8List Function()>{
    'bytes that are no image': () => Uint8List.fromList([0, 1, 2, 3, 4, 5]),
    'half a JPEG': () {
      final jpeg = encoded('.jpg', 640, 480);
      return jpeg.sublist(0, jpeg.length ~/ 2);
    },
    'no bytes at all': () => Uint8List(0),
  };
  for (final MapEntry(key: name, value: bytes) in undecodable.entries) {
    testWidgets('$name: a FormatException', (_) async {
      await expectLater(
        detector.detectFacesFromBytes(bytes()),
        throwsFormatException,
      );
    });
  }

  testWidgets('an empty file: a FormatException', (_) async {
    final dir = await Directory.systemTemp.createTemp('bad_image');
    addTearDown(() => dir.delete(recursive: true));
    final file = await File('${dir.path}/empty.jpg').writeAsBytes(const []);
    await expectLater(
      detector.detectFacesFromFilepath(file.path),
      throwsFormatException,
    );
  });

  // The short side of these would become 0 pixels in the model's input.
  for (final (width, height) in const [(1, 2000), (2000, 1)]) {
    testWidgets('$width x $height as bytes: a clear error', (_) async {
      await expectLater(
        detector.detectFacesFromBytes(encoded('.png', width, height)),
        tooThin,
      );
    });
    testWidgets('$width x $height as a Mat: a clear error', (_) async {
      final mat = blank(width, height);
      addTearDown(mat.dispose);
      await expectLater(detector.detectFacesFromMat(mat), tooThin);
    });
    testWidgets('$width x $height as a camera frame: a clear error', (_) async {
      await expectLater(
        detector.detectFacesFromCameraFrame(frame(width, height)),
        tooThin,
      );
    });
    testWidgets(
      '$width x $height as a camera frame scaled down: a clear error',
      (_) async {
        await expectLater(
          detector.detectFacesFromCameraFrame(
            frame(width, height),
            maxDim: 640,
          ),
          tooThin,
        );
      },
    );
  }

  testWidgets('an empty Mat: a clear error', (_) async {
    final mat = cv.Mat.empty();
    addTearDown(mat.dispose);
    await expectLater(detector.detectFacesFromMat(mat), tooThin);
  });

  testWidgets('a Mat of 0 bytes: a clear error', (_) async {
    await expectLater(
      detector.detectFacesFromMatBytes(Uint8List(0), width: 0, height: 0),
      tooThin,
    );
  });

  testWidgets('a camera frame of 0 x 0: a clear error', (_) async {
    await expectLater(
      detector.detectFacesFromCameraFrame(frame(0, 0)),
      tooThin,
    );
  });

  for (final (width, height) in const [(1, 1), (1, 500), (500, 1)]) {
    testWidgets('$width x $height: nothing found, no error', (_) async {
      expect(
        await detector.detectFacesFromBytes(encoded('.png', width, height)),
        isEmpty,
      );
      final mat = blank(width, height);
      addTearDown(mat.dispose);
      expect(await detector.detectFacesFromMat(mat), isEmpty);
      expect(
        await detector.detectFacesFromCameraFrame(frame(width, height)),
        isEmpty,
      );
    });
  }

  group('embeddings', () {
    late Face face;
    setUpAll(() async {
      face = (await detector.detectFacesFromBytes(photo)).first;
    });

    testWidgets('of no bytes at all: a clear error', (_) async {
      await expectLater(
        detector.getFaceEmbedding(face, Uint8List(0)),
        throwsA(
          isA<StateError>().having(
            (e) => e.message,
            'message',
            contains('could not be decoded'),
          ),
        ),
      );
    });
    testWidgets('of an empty Mat: a clear error', (_) async {
      final mat = cv.Mat.empty();
      addTearDown(mat.dispose);
      await expectLater(detector.getFaceEmbeddingFromMat(face, mat), tooThin);
    });
    for (final MapEntry(key: name, value: bytes) in undecodable.entries) {
      testWidgets('of $name for a list of faces: a null each', (_) async {
        expect(await detector.getFaceEmbeddings([face, face], bytes()), [
          null,
          null,
        ]);
      });
    }
  });

  group('segmentation', () {
    Matcher fails(SegmentationError code) => throwsA(
      isA<StateError>().having((e) => e.message, 'message', contains('$code')),
    );
    final undecoded = fails(SegmentationError.imageDecodeFailed);
    final tooSmall = fails(SegmentationError.imageTooSmall);

    for (final MapEntry(key: name, value: bytes) in undecodable.entries) {
      testWidgets('of $name: a clear error', (_) async {
        await expectLater(detector.getSegmentationMask(bytes()), undecoded);
      });
    }
    testWidgets('and detection of no bytes at all: a clear error', (_) async {
      await expectLater(
        detector.detectFacesWithSegmentation(Uint8List(0)),
        throwsA(anything),
      );
    });
    testWidgets('of an empty Mat: a clear error', (_) async {
      final mat = cv.Mat.empty();
      addTearDown(mat.dispose);
      await expectLater(
        detector.getSegmentationMaskFromMat(mat),
        throwsStateError,
      );
    });
    testWidgets('of a camera frame of 0 x 0: a clear error', (_) async {
      await expectLater(
        detector.getSegmentationMaskFromCameraFrame(frame(0, 0)),
        throwsStateError,
      );
    });

    // Wide enough for the 16 pixel minimum, but too thin to scale.
    const width = 20, height = 20000;
    testWidgets('of $width x $height as bytes: a clear error', (_) async {
      await expectLater(
        detector.getSegmentationMask(encoded('.png', width, height)),
        tooSmall,
      );
    });
    testWidgets('of $width x $height as a Mat: a clear error', (_) async {
      final mat = blank(width, height);
      addTearDown(mat.dispose);
      await expectLater(detector.getSegmentationMaskFromMat(mat), tooSmall);
    });
    testWidgets('of $width x $height as a camera frame: a clear error', (
      _,
    ) async {
      await expectLater(
        detector.getSegmentationMaskFromCameraFrame(frame(width, height)),
        tooSmall,
      );
    });
    testWidgets('still works after all of these', (_) async {
      final mask = await detector.getSegmentationMask(photo);
      expect(mask.width, greaterThan(0));
    });
  });

  testWidgets('the detector still works after all of these', (_) async {
    expect(await detector.detectFacesFromBytes(photo), isNotEmpty);
  });
}
