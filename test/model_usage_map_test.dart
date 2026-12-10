// The usage map that `download_models --auto` reads must pick exactly the
// files each detector configuration loads (FaceDetector.modelFilesFor).

import 'package:face_detection_tflite/src/model_loading/core/model_usage_scanner.dart';
import 'package:face_detection_tflite/src/model_loading/face_detection_tflite_model_manifest.dart';
import 'package:face_detection_tflite/src/shared/face_model_config.dart';
import 'package:face_detection_tflite/face_detection_tflite.dart';
import 'package:flutter_test/flutter_test.dart';

List<String> _sorted(Iterable<String> files) => files.toSet().toList()..sort();

List<String> _scan(String source) {
  final scan = scanModelUsage(faceDetectionTfliteModelManifest, {
    'lib/main.dart': source,
  });
  expect(scan.used, isTrue, reason: source);
  return _sorted(scan.files);
}

void main() {
  for (final model in FaceDetectionModel.values) {
    for (final call in ['FaceDetector.create', 'detector.initialize']) {
      final source = call == 'FaceDetector.create'
          ? 'final d = await FaceDetector.create('
                'model: FaceDetectionModel.${model.name});'
          : 'final detector = FaceDetector();\n'
                'await detector.initialize('
                'model: FaceDetectionModel.${model.name});';
      test(source, () {
        final expected = _sorted(FaceDetector.modelFilesFor(model: model));
        if (call == 'FaceDetector.create') {
          expect(_scan(source), expected);
        } else {
          // The scanner reads options from trigger calls only, so the bare
          // `FaceDetector()` counts as a call with the default model and the
          // `initialize(model: ...)` constant adds its file through the
          // token map: a safe superset (one extra detection file at most).
          expect(_scan(source), containsAll(expected));
          expect(
            _scan(source),
            _sorted([...expected, ...FaceDetector.modelFilesFor()]),
          );
        }
      });
    }
  }

  test('FaceDetector.create() with the defaults', () {
    expect(
      _scan('final d = await FaceDetector.create();'),
      _sorted(FaceDetector.modelFilesFor()),
    );
  });

  test('the enum shorthand is read as a constant', () {
    expect(
      _scan('final d = await FaceDetector.create(model: .frontCamera);'),
      _sorted(
        FaceDetector.modelFilesFor(model: FaceDetectionModel.frontCamera),
      ),
    );
  });

  for (final seg in SegmentationModel.values) {
    test('segmentation with SegmentationModel.${seg.name}', () {
      final source =
          'final d = await FaceDetector.create(withSegmentation: true, '
          'segmentationConfig: SegmentationConfig(model: '
          'SegmentationModel.${seg.name}));';
      final files = _scan(source);
      expect(
        files,
        containsAll(
          FaceDetector.modelFilesFor(
            withSegmentation: true,
            segmentationModel: seg,
          ),
        ),
      );
    });
  }

  test('withSegmentation with the default model', () {
    expect(
      _scan('final d = await FaceDetector.create(withSegmentation: true);'),
      _sorted(FaceDetector.modelFilesFor(withSegmentation: true)),
    );
  });

  test('an embedding call adds the embedding model', () {
    expect(
      _scan(
        'final d = await FaceDetector.create();\n'
        'final e = await d.getFaceEmbedding(face, bytes);',
      ),
      _sorted(FaceDetector.modelFilesFor(withEmbedding: true)),
    );
  });

  test('a non-constant choice takes every file it could need', () {
    final scan = scanModelUsage(faceDetectionTfliteModelManifest, {
      'lib/main.dart': 'final d = await FaceDetector.create(model: chosen);',
    });
    expect(
      _sorted(scan.files),
      _sorted({
        for (final model in FaceDetectionModel.values)
          ...FaceDetector.modelFilesFor(model: model),
      }),
    );
    expect(scan.reasons.join('\n'), contains('is not a constant'));
  });

  test('every model file of the manifest is reachable from the map', () {
    final all = _sorted({
      for (final model in FaceDetectionModel.values)
        ...FaceDetector.modelFilesFor(model: model, withEmbedding: true),
      for (final seg in SegmentationModel.values)
        ...FaceDetector.modelFilesFor(
          withSegmentation: true,
          segmentationModel: seg,
        ),
    });
    expect(
      _sorted(faceDetectionTfliteModelManifest.files.map((f) => f.name)),
      all,
    );
  });

  test('modelFilesFor follows the detection mode', () {
    expect(FaceDetector.modelFilesFor(mode: FaceDetectionMode.fast), [
      faceDetectionModelFile(FaceDetectionModel.backCamera),
    ]);
    expect(FaceDetector.modelFilesFor(mode: FaceDetectionMode.standard), [
      faceDetectionModelFile(FaceDetectionModel.backCamera),
      kFaceLandmarkModel,
    ]);
    expect(
      _sorted(FaceDetector.modelFilesFor()),
      _sorted([
        faceDetectionModelFile(FaceDetectionModel.backCamera),
        kFaceLandmarkModel,
        kIrisLandmarkModel,
        kFaceBlendshapesModel,
      ]),
    );
    expect(
      FaceDetector.modelFilesFor(withEmbedding: true),
      contains(kEmbeddingModel),
    );
  });
}
